#include "config.hpp"
#include "control_bus.hpp"
#include "control_protocol.hpp"
#include "device.hpp"
#include "dispatch.hpp"
#include "pc.hpp"
#include "publisher.hpp"
#include "trace.hpp"
#include "timing.hpp"

#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/callback_tracing.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <sstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include <unistd.h>

namespace rocm_ldms {
namespace {

std::string hostname() {
  std::array<char, 256> buffer{};
  if (::gethostname(buffer.data(), buffer.size() - 1) == 0)
    return buffer.data();
  return "unknown";
}

} // namespace

/* Coordinates the independently selectable PC, device, and trace services. */
class RocprofilerTool {
public:
  // tool_init supplies this duration after initialize()+start() return. It does
  // not include SDK work before tool_init, or the later HSA device-start callback.
  void record_startup(double seconds, bool success) {
    startup_s_ = seconds;
    startup_ok_ = success;
  }

  bool initialize(ToolConfig config) {
    config_ = std::move(config);
    const char* id = std::getenv("ROCP_CONTROL_JOB");
    if (id && *id) {
      control_id_ = id;
      if (!control_token(control_id_)) {
        std::cerr << "ROCP_CONTROL_JOB must contain 1-128 letters, digits, _, - or .\n";
        return false;
      }
      if (config_.dispatch.enabled) {
        std::cerr << "live control does not yet support dispatch/replay; unset ROCP_CONTROL_JOB for this configuration\n";
        return false;
      }
      control_prefix_ = "rocprof.control.v2." + control_id_;
      control_interval_ = config_.device.interval_ms;
    }
    if (!config_.pc.enabled && !config_.device.enabled && !config_.dispatch.enabled &&
        !config_.trace.enabled) {
      std::cerr << "rocprof_ldms: enable at least one collection mode\n";
      return false;
    }

    if (config_.dispatch.enabled && config_.dispatch.method == "kernel_replay" &&
        !DispatchSampler::replay_supported()) {
      std::cerr << "rocprof_ldms: kernel replay is unavailable in this SDK build; "
                   "use a matching SDK with experimental/kernel_replay.h (not ROCm 7.2)\n";
      return false;
    }

    producer_ = hostname();
    const char *flux_job = std::getenv("FLUX_JOB_ID");
    const char *slurm_job = std::getenv("SLURM_JOB_ID");
    job_id_ = slurm_job && *slurm_job ? slurm_job :
              (flux_job && *flux_job ? flux_job : "none");
    pid_ = static_cast<uint64_t>(::getpid());

    if (!publisher_.initialize(config_.ldms, config_.tool.max_message_bytes,
                               config_.tool.output_mode))
      return false;
    if (config_.pc.enabled && !pc_.configure(config_.pc))
      return false;
    if (config_.device.enabled && !device_.configure(config_.device))
      return false;
    if (config_.dispatch.enabled && !dispatch_.configure(config_.dispatch, device_))
      return false;
    if (config_.trace.enabled && !trace_.configure(config_.trace))
      return false;
    if (config_.device.enabled) {
      // Device counting needs HSA's profiling queues. During tool_init the
      // runtime is not ready yet; configure now, start on its notification.
      auto status = rocprofiler_create_context(&runtime_context_);
      if (status == ROCPROFILER_STATUS_SUCCESS) {
        const rocprofiler_tracing_operation_t operation =
            ROCPROFILER_RUNTIME_INITIALIZATION_HSA;
        status = rocprofiler_configure_callback_tracing_service(
            runtime_context_, ROCPROFILER_CALLBACK_TRACING_RUNTIME_INITIALIZATION,
            &operation, 1, runtime_initialized, this);
      }
      if (status != ROCPROFILER_STATUS_SUCCESS) {
        std::cerr << "rocprof_ldms: runtime callback configuration failed with "
                  << "ROCProfiler status " << status << '\n';
        return false;
      }
    }
    return true;
  }

  bool start() {
    // Start tracing first so it is active before any other enabled service.
    if (config_.trace.enabled && !trace_.start())
      return false;
    if (config_.pc.enabled && !pc_.start())
      return false;
    if (config_.dispatch.enabled && !dispatch_.start())
      return false;
    trace_active_ = config_.trace.enabled;
    pc_active_ = config_.pc.enabled;
    if (!control_id_.empty()) {
      auto endpoint = config_.ldms;
      if (const char* host = std::getenv("ROCP_CONTROL_HOST")) {
        endpoint.host = host;
      }
      if (const char* port = std::getenv("ROCP_CONTROL_PORT")) {
        endpoint.port = port;
      }
      if (!control_bus_.open(endpoint, control_prefix_ + ".command")) {
        std::cerr << "control subscription failed\n";
        return false;
      }
      std::clog << "CONTROL_READY job=" << control_id_
                << " producer=" << producer_ << " pid=" << pid_
                << " host=" << endpoint.host << " port=" << endpoint.port << '\n';
    }
    timer_stopping_ = false;
    timer_thread_ = std::thread{&RocprofilerTool::timer_loop, this};
    if (config_.device.enabled) {
      const auto status = rocprofiler_start_context(runtime_context_);
      if (status != ROCPROFILER_STATUS_SUCCESS) {
        std::cerr << "rocprof_ldms: runtime callback start failed with "
                  << "ROCProfiler status " << status << '\n';
        return false;
      }
      runtime_started_ = true;
      std::clog << "rocprof_ldms: device collection armed; waiting for HSA initialization\n";
    } else {
      std::clog << "rocprof_ldms: collection started\n";
    }
    return true;
  }

  void shutdown() {
    if (shutdown_complete_)
      return;
    const auto shutdown_begin = TimingClock::now();
    {
      // Serialize against a deferred device start before tearing down buffers.
      std::lock_guard<std::mutex> lock{runtime_mutex_};
      shutting_down_ = true;
    }
    if (runtime_started_) {
      // Finalization may have already unregistered the callback context.
      // As with the PC/trace services, only stop a context that still exists
      // and is active. Report unexpected failures.
      int active = 0;
      auto status = rocprofiler_context_is_active(runtime_context_, &active);
      if (status == ROCPROFILER_STATUS_SUCCESS && active)
        status = rocprofiler_stop_context(runtime_context_);
      if (status != ROCPROFILER_STATUS_SUCCESS &&
          status != ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND)
        std::cerr << "rocprof_ldms: runtime callback stop failed with "
                  << "ROCProfiler status " << status << '\n';
      runtime_started_ = false;
    }
    const auto timer_join_begin = TimingClock::now();
    stop_timer();
    const double timer_join_s = elapsed_seconds(timer_join_begin);
    control_bus_.close();

    // The timer can no longer publish. Switch phase only after joining it so
    // ongoing timer work stays in the "running" counters, without a data race.
    publisher_.begin_shutdown_timing();
    const auto collectors_begin = TimingClock::now();

    if (config_.dispatch.enabled)
      dispatch_.shutdown();

    if (config_.device.enabled)
      device_.shutdown();
    if (config_.pc.enabled)
      pc_.shutdown();
    if (config_.trace.enabled)
      trace_.shutdown();
    const double collectors_shutdown_s = elapsed_seconds(collectors_begin);

    // This inclusive duration contains the final encoding and publishing work.
    const auto final_windows_begin = TimingClock::now();
    const bool published = publish_windows(true);
    const double final_windows_s = elapsed_seconds(final_windows_begin);
    const auto finish_begin = TimingClock::now();
    const bool transport_enabled = config_.tool.output_mode == ToolConfig::OutputMode::Publish;
    const bool delivered = publisher_.finish();
    const double publisher_finish_s = elapsed_seconds(finish_begin);
    const double shutdown_s = elapsed_seconds(shutdown_begin);
    shutdown_complete_ = true;
    if (!published || !delivered)
      std::cerr << "rocprof_ldms: shutdown completed with unconfirmed delivery; "
                   "profiling output may be incomplete\n";

    // These elapsed times are nested, not quantities to add together. In
    // particular final_windows includes encoding/send and finish includes ACK
    // waiting plus transport close. Summaries go to the captured stderr stream.
    std::fprintf(stderr,
        "TIMING tool.startup_s=%.9f\nTIMING tool.startup_ok=%d\n"
        "TIMING tool.shutdown_s=%.9f\nTIMING tool.timer_join_s=%.9f\n"
        "TIMING tool.collectors_shutdown_s=%.9f\nTIMING tool.final_windows_s=%.9f\n"
        "TIMING tool.publisher_finish_s=%.9f\nTIMING tool.final_publish_ok=%d\n"
        "TIMING tool.transport_enabled=%d\nTIMING tool.transport_receipts_ok=%d\n",
        startup_s_, startup_ok_ ? 1 : 0, shutdown_s, timer_join_s,
        collectors_shutdown_s, final_windows_s, publisher_finish_s,
        published ? 1 : 0, transport_enabled ? 1 : 0,
        transport_enabled ? (delivered ? 1 : 0) : -1);
    if (device_start_attempted_)
      std::fprintf(stderr,
          "TIMING tool.deferred_device_start_s=%.9f\n"
          "TIMING tool.deferred_device_start_ok=%d\n",
          deferred_device_start_s_, deferred_device_start_ok_ ? 1 : 0);
    publisher_.report_timings();
  }

private:
  static void runtime_initialized(rocprofiler_callback_tracing_record_t record,
                                  rocprofiler_user_data_t *, void *data) {
    if (!data ||
        record.kind != ROCPROFILER_CALLBACK_TRACING_RUNTIME_INITIALIZATION ||
        record.operation != ROCPROFILER_RUNTIME_INITIALIZATION_HSA)
      return;
    auto *self = static_cast<RocprofilerTool *>(data);
    std::lock_guard<std::mutex> lock{self->runtime_mutex_};
    if (self->shutting_down_ || self->device_start_attempted_)
      return;
    self->device_start_attempted_ = true;
    const auto device_start_begin = TimingClock::now();
    const bool started = self->device_.start();
    self->deferred_device_start_s_ = elapsed_seconds(device_start_begin);
    self->deferred_device_start_ok_ = started;
    self->device_active_ = started;
    if (started)
      std::clog << "rocprof_ldms: collection started\n";
    else
      std::cerr << "rocprof_ldms: device collection failed after HSA initialization\n";
  }

  struct Collectors {
    bool device, pc, trace;
    bool any() const { return device || pc || trace; }
  };

  bool publish_windows(bool final_window = false) {
    return publish_selected({config_.device.enabled || config_.dispatch.enabled,
                             config_.pc.enabled, config_.trace.enabled}, final_window);
  }

  bool publish_selected(Collectors streams, bool final_window = false) {
    bool success = true;
    const size_t limit = config_.tool.max_records_per_message;

    if (streams.pc &&
        !pc_.publish_window(publisher_, kPcMessageTag, producer_, job_id_, pid_,
                            limit)) {
      std::cerr << "rocprof_ldms: failed to publish "
                << (final_window ? "final " : "") << "PC window\n";
      success = false;
    }
    if (streams.device &&
        !device_.publish_window(publisher_, kDeviceMessageTag, producer_,
                                job_id_, pid_, limit)) {
      std::cerr << "rocprof_ldms: failed to publish "
                << (final_window ? "final " : "") << "device window\n";
      success = false;
    }
    if (streams.trace &&
        !trace_.publish_window(publisher_, kTraceMessageTag, producer_, job_id_,
                               pid_, limit)) {
      std::cerr << "rocprof_ldms: failed to publish "
                << (final_window ? "final " : "") << "trace window\n";
      success = false;
    }
    return success;
  }

  // One worker handles both publication and control, so transitions cannot
  // race a periodic flush. LDMS callbacks only enqueue requests.
  void timer_loop() {
    const auto interval = std::chrono::milliseconds{config_.tool.window_ms};
    auto next_publication = std::chrono::steady_clock::now() + interval;
    std::unique_lock<std::mutex> timer_lock{timer_mutex_};

    while (!timer_stopping_) {
      timer_cv_.wait_for(timer_lock, std::chrono::milliseconds(100),
                         [this] { return timer_stopping_; });
      if (timer_stopping_) {
        break;
      }

      timer_lock.unlock();
      {
        // Also serialize with one-time device startup after HSA initialization.
        std::lock_guard<std::mutex> lifecycle_lock{runtime_mutex_};
        if (!shutting_down_) {
          std::string message;
          if (control_bus_.receive(message, std::chrono::milliseconds(0))) {
            handle_control(message);
          }
          if (std::chrono::steady_clock::now() >= next_publication) {
            publish_windows();
            next_publication = std::chrono::steady_clock::now() + interval;
          }
        }
      }
      timer_lock.lock();
    }
  }

  std::string control_reply(const ControlRequest& request,
                            const std::string& code,
                            const std::string& detail,
                            uint64_t dropped = 0) const {
    std::string state = "paused";
    if (control_fault_) {
      state = "error";
    } else if (config_.device.enabled && !device_start_attempted_) {
      state = "waiting_hsa";
    } else if (device_active_ || pc_active_ || trace_active_) {
      state = "running";
    }

    std::ostringstream reply;
    reply << "v2 " << request.sequence << ' ' << code
          << " job=" << control_id_ << " producer=" << producer_ << " pid=" << pid_
          << " last_sequence=" << control_sequence_
          << " revision=" << control_revision_
          << " state=" << state
          << " device=" << device_active_
          << " pc=" << pc_active_
          << " trace=" << trace_active_
          << " group=" << control_group_
          << " interval_ms=" << control_interval_
          << " groups=" << (config_.device.enabled ? device_.profile_count() : 0)
          << " counter_names=" << (config_.device.enabled
                  ? device_.profile_names(control_group_) : "none")
          << " active_state_verified=" << !control_fault_
          << " dropped=" << dropped
          << " detail=" << detail;
    return reply.str();
  }

  // Try every selected collector even when one fails. Only clear an active flag
  // after its stop succeeds; a failed transition reports unverified state.
  bool stop_collectors(Collectors streams) {
    bool stopped = true;
    if (streams.device) {
      if (device_.stop()) {
        device_active_ = false;
      } else {
        stopped = false;
      }
    }
    if (streams.pc) {
      if (pc_.stop()) {
        pc_active_ = false;
      } else {
        stopped = false;
      }
    }
    if (streams.trace) {
      if (trace_.stop()) {
        trace_active_ = false;
      } else {
        stopped = false;
      }
    }
    return stopped;
  }

  bool flush_collectors(Collectors streams) {
    bool flushed = true;
    if (streams.device) {
      flushed = device_.flush() && flushed;
    }
    if (streams.pc) {
      flushed = pc_.flush() && flushed;
    }
    if (streams.trace) {
      flushed = trace_.flush() && flushed;
    }
    return flushed;
  }

  // Called only by the worker, under runtime_mutex_. Contexts belong to this
  // application; the controller on the aggregator only sends a request.
  std::string transition(const ControlRequest& request) {
    // 1. Validate the requested change before disturbing current collection.
    if (control_fault_) {
      return control_reply(request, "REJECTED",
                           "previous_transition_failed_restart_required");
    }
    if (config_.device.enabled &&
        (!device_start_attempted_ || !deferred_device_start_ok_)) {
      return control_reply(request, "REJECTED", "device_not_ready");
    }

    // A pause requests no active collectors. Select/resume chooses a prepared
    // combination; it does not configure new SDK services on the fly.
    const bool new_counters = request.operation == "counters";
    const bool selecting = request.operation == "select" ||
                           request.operation == "resume" || new_counters;
    const bool want_device = selecting &&
        (request.mode == "device" || request.mode == "device_trace");
    const bool want_pc = selecting &&
        (request.mode == "pc" || request.mode == "pc_trace");
    const bool want_trace = selecting &&
        (request.mode == "trace" || request.mode == "device_trace" ||
         request.mode == "pc_trace");

    if ((want_device && (!config_.device.enabled ||
                         (!new_counters && request.group >= device_.profile_count()))) ||
        (want_pc && !config_.pc.enabled) ||
        (want_trace && !config_.trace.enabled)) {
      return control_reply(request, "REJECTED", "unprepared_plan");
    }

    // Build/validate new profiles before stopping anything. Unsupported counters
    // or incompatible combinations leave current collection untouched.
    size_t selected_group = request.group;
    if (new_counters) {
      std::string error;
      if (!device_.prepare_profile(request.counters, selected_group, error))
        return control_reply(request, "REJECTED", error);
    }

    // 2. Compare worker-owned state once per command. A counter change only
    // requires restarting the device service. Its timer can change in place.
    const bool switch_profile = device_active_ && want_device &&
                                selected_group != control_group_;
    const Collectors stopping{device_active_ && (!want_device || switch_profile),
                             pc_active_ && !want_pc, trace_active_ && !want_trace};
    const Collectors starting{want_device && (!device_active_ || switch_profile),
                             want_pc && !pc_active_, want_trace && !trace_active_};
    const bool retime = want_device && !starting.device &&
                        request.interval_ms != control_interval_;
    if (!stopping.any() && !starting.any() && !retime)
      return control_reply(request, "APPLIED", "unchanged");

    const bool discard = request.policy == "discard";
    if (discard) {
      if (stopping.device) device_.begin_discard();
      if (stopping.pc) pc_.begin_discard();
      if (stopping.trace) trace_.begin_discard();
    }

    bool succeeded = stop_collectors(stopping);
    succeeded = flush_collectors(stopping) && succeeded;
    uint64_t dropped = 0;
    if (discard) {
      if (stopping.device) dropped += device_.end_discard();
      if (stopping.pc) dropped += pc_.end_discard();
      if (stopping.trace) dropped += trace_.end_discard();
    } else if (stopping.any()) {
      succeeded = publish_selected(stopping) && succeeded;
    }

    ++control_revision_;
    if (!succeeded) {
      control_fault_ = true;
      return control_reply(request, "FAILED", "stop_or_drain_failed", dropped);
    }

    // 3. Select the already-created device profile while collection is stopped.
    if (starting.device) {
      succeeded = device_.select_profile(selected_group, request.interval_ms);
      if (succeeded) {
        control_group_ = selected_group;
        control_interval_ = request.interval_ms;
      }
    }

    // 4. Start the requested collectors, with tracing active first.
    if (succeeded && starting.trace) {
      trace_active_ = trace_.start();
      succeeded = trace_active_;
    }
    if (succeeded && starting.pc) {
      pc_active_ = pc_.start();
      succeeded = pc_active_;
    }
    if (succeeded && starting.device) {
      device_active_ = device_.start();
      succeeded = device_active_;
    }
    if (!succeeded) {
      // Clean up this attempt only. Leave unrelated active contexts alone.
      stop_collectors(starting);
      control_fault_ = true;
      return control_reply(request, "FAILED", "start_failed_restart_required", dropped);
    }

    if (retime) {
      device_.update_interval(request.interval_ms);
      control_interval_ = request.interval_ms;
    }
    if (!stopping.any())
      return control_reply(request, "APPLIED", starting.any() ? "started" : "interval_updated");
    return control_reply(request, "APPLIED",
                         discard ? "discarded_pending" : "drained_to_transport",
                         dropped);
  }

  void handle_control(const std::string& message) {
    try {
      const auto request = ControlRequest::parse(message);
      std::string reply;
      if (request.operation == "status") {
        reply = control_reply(request, "OK", "sdk_boundary_not_gpu_barrier");
      } else {
        // One job-wide command number, independent of each process's revision.
        // Retry the same command safely; reject delayed or conflicting commands.
        if (request.sequence < control_sequence_) {
          reply = control_reply(request, "REJECTED", "stale_sequence");
        } else if (request.sequence == control_sequence_) {
          reply = request.wire() == control_last_command_
              ? control_last_reply_
              : control_reply(request, "REJECTED", "sequence_reused");
        } else {
          control_sequence_ = request.sequence;
          reply = transition(request);
          control_last_command_ = request.wire();
          control_last_reply_ = reply;
        }
      }
      std::clog << "CONTROL " << reply << '\n';
      if (!control_bus_.send(control_prefix_ + ".reply", reply)) {
        std::cerr << "control result delivery failed; request outcome must be reconciled\n";
      }
    } catch (const std::exception& error) {
      std::cerr << "control request rejected: " << error.what() << '\n';
    }
  }

  void stop_timer() {
    {
      std::lock_guard<std::mutex> lock{timer_mutex_};
      timer_stopping_ = true;
    }
    timer_cv_.notify_all();
    if (timer_thread_.joinable())
      timer_thread_.join();
  }

  ControlBus control_bus_;
  std::string control_id_;
  std::string control_prefix_;
  uint64_t control_revision_ = 0;
  uint64_t control_group_ = 0;
  uint64_t control_interval_ = 100;
  bool device_active_ = false;
  bool pc_active_ = false;
  bool trace_active_ = false;
  bool control_fault_ = false;
  uint64_t control_sequence_ = 0;
  std::string control_last_command_, control_last_reply_;
  ToolConfig config_{};
  Publisher publisher_{};
  PcSampler pc_{};
  DeviceSampler device_{};
  DispatchSampler dispatch_{};
  TraceSampler trace_{};
  rocprofiler_context_id_t runtime_context_{};
  std::mutex runtime_mutex_{};
  bool runtime_started_ = false;
  bool device_start_attempted_ = false;
  bool shutting_down_ = false;
  bool shutdown_complete_ = false;
  bool startup_ok_ = false;
  double startup_s_ = 0;
  double deferred_device_start_s_ = 0;
  bool deferred_device_start_ok_ = false;

  std::string producer_{};
  std::string job_id_{};
  uint64_t pid_ = 0;

  std::thread timer_thread_{};
  std::mutex timer_mutex_{};
  std::condition_variable timer_cv_{};
  bool timer_stopping_ = false;
};

std::unique_ptr<RocprofilerTool> g_tool;

int tool_init(rocprofiler_client_finalize_t, void *) {
  const auto startup_begin = TimingClock::now();
  const char *path = std::getenv("ROCM_LDMS_CONFIG");
  if (!path || !*path) {
    std::cerr << "rocprof_ldms: ROCM_LDMS_CONFIG is not set\n";
    return -1;
  }

  ToolConfig config;
  try {
    config = load_config(path);
  } catch (const std::exception &error) {
    std::cerr << "rocprof_ldms: " << error.what() << '\n';
    return -1;
  }
  if (config.tool.noop) {
    if (config.pc.enabled || config.device.enabled || config.dispatch.enabled ||
        config.trace.enabled) {
      std::cerr << "rocprof_ldms: tool.noop requires all collectors to be disabled\n";
      return -1;
    }
    // Accept SDK registration without constructing collectors or an LDMS publisher.
    return 0;
  }

  g_tool = std::make_unique<RocprofilerTool>();
  const bool started = g_tool->initialize(std::move(config)) && g_tool->start();
  g_tool->record_startup(elapsed_seconds(startup_begin), started);
  if (!started) {
    g_tool->shutdown();
    g_tool.reset();
    return -1;
  }
  return 0;
}

void tool_fini(void *) {
  if (g_tool) {
    g_tool->shutdown();
    g_tool.reset();
  }
}

} // namespace rocm_ldms

extern "C" rocprofiler_tool_configure_result_t *
rocprofiler_configure(uint32_t, const char *, uint32_t,
                      rocprofiler_client_id_t *client_id) {
  client_id->name = "ROCm_LDMS_Tool";
  static rocprofiler_tool_configure_result_t configuration = {
      sizeof(rocprofiler_tool_configure_result_t), rocm_ldms::tool_init,
      rocm_ldms::tool_fini, nullptr};
  return &configuration;
}
