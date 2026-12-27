#pragma once

#include "config.hpp"
#include "publisher.hpp"
#include "window.hpp"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/counter_config.h>
#include <rocprofiler-sdk/counters.h>
#include <rocprofiler-sdk/device_counting_service.h>
#include <rocprofiler-sdk/internal_threading.h>

#include <condition_variable>
#include <deque>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocm_ldms {

/* One long-format row for one device-counter instance. */
struct DeviceRecord {
  uint64_t agent_id = 0;
  uint64_t sample_timestamp = 0;
  uint64_t counter_instance_id = 0;
  uint64_t counter_id = 0;
  uint64_t dispatch_id = 0;
  std::string counter_name{};
  uint64_t value_valid = 1;
  double value = 0.0;
  std::string collection_method = "device";
  uint64_t kernel_id = 0;
  std::string kernel_name{};
  uint64_t counter_group = 0; // stable process-local profile index (INI or runtime)
  uint64_t replay_pass = 0; // zero-based actual SDK pass
  uint64_t replay_pass_count = 1; // one on ordinary/fallback path
  uint64_t requested_pass_count = 1;
  uint64_t dispatch_start_ns = 0, dispatch_end_ns = 0; // SDK clock, not epoch
  uint64_t collection_epoch = 0; // 0 = attribution unavailable / legacy dispatch
};

class DeviceSampler {
public:
  bool configure(const ToolConfig::Device &config);
  bool start();
  bool select_profile(size_t group, size_t interval_ms);
  void update_interval(size_t interval_ms);
  // Worker-only: prepare on every selected agent before disturbing collection.
  // Reuses identical sets; new groups are appended, never overwritten.
  bool prepare_profile(const std::vector<std::string>& names, size_t& group,
                       std::string& error);
  std::string profile_names(size_t group) const;
  size_t profile_count() const { return config_.counter_groups.size()+1; }
  bool stop();
  bool flush();
  void begin_discard() { window_.begin_discard(); }
  uint64_t end_discard() { return window_.end_discard(); }
  void shutdown();
  void add_dispatch_record(DeviceRecord record) { window_.add(std::move(record)); }

  bool publish_window(Publisher &publisher, const std::string &tag,
                      const std::string &producer, const std::string &job_id,
                      uint64_t pid, size_t max_records);

private:
  struct AgentState {
    DeviceSampler *owner = nullptr;
    rocprofiler_agent_id_t id{};
    std::string name{};
    rocprofiler_context_id_t context{};
    rocprofiler_buffer_id_t buffer{};
    rocprofiler_callback_thread_t callback_thread{};
    rocprofiler_counter_config_id_t profile{};
    std::unordered_map<uint64_t, std::string> counter_names{};
    bool context_created = false;
    bool buffer_created = false;
    bool profile_created = false;
    bool profile_ok = false;
    std::vector<rocprofiler_counter_config_id_t> profiles;
    std::mutex sample_metadata_mutex;
    // Key is SDK user_data (original sample Unix ns). Bounded per-agent history
    // prevents late callbacks being attributed to a new profile after restart.
    std::unordered_map<uint64_t, std::pair<uint64_t,uint64_t>> sample_metadata;
    std::deque<uint64_t> sample_order;
    bool running = false;
    size_t ordinal = 0;
  };

  static rocprofiler_status_t
  collect_gpu_agents(rocprofiler_agent_version_t version, const void **agents,
                     size_t count, void *user_data);

  static rocprofiler_status_t
  collect_supported_counters(rocprofiler_agent_id_t agent_id,
                             rocprofiler_counter_id_t *counters, size_t count,
                             void *user_data);

  static void set_profile(rocprofiler_context_id_t context_id,
                          rocprofiler_agent_id_t agent_id,
                          rocprofiler_device_counting_agent_cb_t set_config,
                          void *user_data);

  static void buffer_callback(rocprofiler_context_id_t context_id,
                              rocprofiler_buffer_id_t buffer_id,
                              rocprofiler_record_header_t **headers,
                              size_t count, void *user_data,
                              uint64_t drop_count);

  bool configure_agent(AgentState &agent);
  void sampling_loop();
  void stop_sampling_thread();

  ToolConfig::Device config_{};
  std::vector<std::unique_ptr<AgentState>> agents_{};
  Window<DeviceRecord> window_{};

  std::thread sampling_thread_{};
  std::mutex sampling_mutex_{};
  std::condition_variable sampling_cv_{};
  bool sampling_stopping_ = false;
  uint64_t selected_group_ = 0, collection_epoch_ = 0;
};

} // namespace rocm_ldms
