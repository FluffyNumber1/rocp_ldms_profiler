#include "device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace rocm_ldms {
namespace {

constexpr size_t kBufferSize = 1024 * 1024;
constexpr size_t kWatermark = kBufferSize / 2;

bool check_status(rocprofiler_status_t status, const char *operation) {
  if (status == ROCPROFILER_STATUS_SUCCESS)
    return true;

  std::cerr << "rocprof_ldms: " << operation
            << " failed with ROCProfiler status " << status;
  if (status == ROCPROFILER_STATUS_ERROR_HSA_NOT_LOADED)
    std::cerr << " (ROCPROFILER_STATUS_ERROR_HSA_NOT_LOADED)";
  std::cerr << '\n';
  return false;
}

uint64_t now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

} // namespace

rocprofiler_status_t
DeviceSampler::collect_gpu_agents(rocprofiler_agent_version_t version,
                                  const void **agents, size_t count,
                                  void *user_data) {
  if (version != ROCPROFILER_AGENT_INFO_VERSION_0 || !user_data)
    return ROCPROFILER_STATUS_ERROR;

  auto *self = static_cast<DeviceSampler *>(user_data);
  auto *agent_list = reinterpret_cast<const rocprofiler_agent_t **>(agents);

  for (size_t i = 0; i < count; ++i) {
    if (agent_list[i]->type != ROCPROFILER_AGENT_TYPE_GPU)
      continue;

    auto state = std::make_unique<AgentState>();
    state->owner = self;
    state->id = agent_list[i]->id;
    state->ordinal = self->agents_.size();
    state->name = agent_list[i]->name ? agent_list[i]->name : "unknown";
    self->agents_.emplace_back(std::move(state));
  }
  return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
DeviceSampler::collect_supported_counters(rocprofiler_agent_id_t,
                                          rocprofiler_counter_id_t *counters,
                                          size_t count, void *user_data) {
  if (!user_data)
    return ROCPROFILER_STATUS_ERROR;
  auto *output =
      static_cast<std::vector<rocprofiler_counter_id_t> *>(user_data);
  output->insert(output->end(), counters, counters + count);
  return ROCPROFILER_STATUS_SUCCESS;
}

void DeviceSampler::set_profile(
    rocprofiler_context_id_t context_id, rocprofiler_agent_id_t agent_id,
    rocprofiler_device_counting_agent_cb_t set_config, void *user_data) {
  auto *agent = static_cast<AgentState *>(user_data);
  if (!agent || agent->id.handle != agent_id.handle)
    return;

  const auto status = set_config(context_id, agent->profile);
  agent->profile_ok = status == ROCPROFILER_STATUS_SUCCESS;
  if (status != ROCPROFILER_STATUS_SUCCESS) {
    std::cerr << "rocprof_ldms: setting device profile for GPU '" << agent->name
              << "' failed with ROCProfiler status " << status << '\n';
  }
}

bool DeviceSampler::configure_agent(AgentState &agent) {
  std::vector<rocprofiler_counter_id_t> supported;
  if (!check_status(rocprofiler_iterate_agent_supported_counters(
                        agent.id, collect_supported_counters, &supported),
                    "rocprofiler_iterate_agent_supported_counters (device)"))
    return false;

  std::unordered_map<std::string,rocprofiler_counter_id_t> available;
  for(auto counter : supported) {
    rocprofiler_counter_info_v0_t info{};
    if(rocprofiler_query_counter_info(counter,ROCPROFILER_COUNTER_INFO_VERSION_0,&info)
       == ROCPROFILER_STATUS_SUCCESS && info.name) {
      available.emplace(info.name,counter);
      agent.counter_names.emplace(counter.handle,info.name);
    }
  }
  auto groups=config_.counter_groups;
  groups.insert(groups.begin(),config_.counters);
  for(const auto& names : groups) {
    std::vector<rocprofiler_counter_id_t> ids;
    for(const auto& name : names) {
      auto found=available.find(name);
      if(found==available.end()) { std::cerr << "unsupported counter " << name << '\n'; return false; }
      ids.push_back(found->second);
    }
    rocprofiler_counter_config_id_t profile{};
    if(!check_status(rocprofiler_create_counter_config(agent.id,ids.data(),ids.size(),&profile),
                     "prepare device profile")) return false;
    agent.profiles.push_back(profile);
  }
  agent.profile=agent.profiles.front();

  if (!check_status(rocprofiler_create_context(&agent.context),
                    "rocprofiler_create_context (device)"))
    return false;
  agent.context_created = true;

  if (!check_status(
          rocprofiler_create_buffer(agent.context, kBufferSize, kWatermark,
                                    ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                    buffer_callback, &agent, &agent.buffer),
          "rocprofiler_create_buffer (device)"))
    return false;
  agent.buffer_created = true;

  if (!check_status(rocprofiler_create_callback_thread(&agent.callback_thread),
                    "rocprofiler_create_callback_thread (device)") ||
      !check_status(rocprofiler_assign_callback_thread(agent.buffer,
                                                       agent.callback_thread),
                    "rocprofiler_assign_callback_thread (device)"))
    return false;

  if (!check_status(
          rocprofiler_configure_device_counting_service(
              agent.context, agent.buffer, agent.id, set_profile, &agent),
          "rocprofiler_configure_device_counting_service"))
    return false;

  int valid = 0;
  return check_status(rocprofiler_context_is_valid(agent.context, &valid),
                      "rocprofiler_context_is_valid (device)") &&
         valid != 0;
}

bool DeviceSampler::configure(const ToolConfig::Device &config) {
  config_ = config;
  window_.reset();
  agents_.clear();

  if (!check_status(rocprofiler_query_available_agents(
                        ROCPROFILER_AGENT_INFO_VERSION_0, collect_gpu_agents,
                        sizeof(rocprofiler_agent_t), this),
                    "rocprofiler_query_available_agents (device)"))
    return false;

  if (agents_.empty()) {
    std::cerr << "rocprof_ldms: no GPU agents found for device counters\n";
    return false;
  }

  if (config_.agents != "all") {
    std::unordered_set<size_t> selected;
    std::istringstream input{config_.agents};
    std::string item;
    try {
      while (std::getline(input, item, ',')) {
        if (item.empty() || item.find_first_not_of("0123456789") != std::string::npos)
          throw std::invalid_argument{"ordinal"};
        const auto ordinal = std::stoull(item);
        if (ordinal >= agents_.size() || !selected.insert(ordinal).second)
          throw std::invalid_argument{"ordinal"};
      }
      if (selected.empty()) throw std::invalid_argument{"empty"};
    } catch (const std::exception &) {
      std::cerr << "rocprof_ldms: invalid device.agents selection: " << config_.agents << '\n';
      return false;
    }
    agents_.erase(std::remove_if(agents_.begin(), agents_.end(),
        [&](const auto &agent) { return !selected.count(agent->ordinal); }), agents_.end());
  }

  for (auto &agent : agents_) {
    if (!configure_agent(*agent))
      return false;
  }
  return true;
}

bool DeviceSampler::start() {
  if(sampling_thread_.joinable()) return true;
  ++collection_epoch_;
  for (auto &agent : agents_) {
    agent->profile_ok=false;
    if (!check_status(rocprofiler_start_context(agent->context),
                      "rocprofiler_start_context (device)")) {
      stop();
      return false;
    }
    agent->running = true;
    if(!agent->profile_ok) { stop(); return false; }
    std::clog << "rocprof_ldms: device counters enabled on GPU '" << agent->name
              << "' every " << config_.interval_ms << " ms; SDK ordinal=" << agent->ordinal
              << " agent_id=" << agent->id.handle << '\n';
  }

  sampling_stopping_ = false;
  sampling_thread_ = std::thread{&DeviceSampler::sampling_loop, this};
  return true;
}

void DeviceSampler::update_interval(size_t interval_ms) {
  {
    std::lock_guard<std::mutex> lock{sampling_mutex_};
    config_.interval_ms = interval_ms;
  }
  sampling_cv_.notify_one();
}

void DeviceSampler::sampling_loop() {
  auto next = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock{sampling_mutex_};

  while (!sampling_stopping_) {
    lock.unlock();
    for (auto &agent : agents_) {
      if (!agent->running)
        continue;
      rocprofiler_user_data_t user_data{};
      user_data.value = now_ns();
      {
        std::lock_guard<std::mutex> metadata_lock(agent->sample_metadata_mutex);
        agent->sample_metadata[user_data.value]={selected_group_,collection_epoch_};
        agent->sample_order.push_back(user_data.value);
        if(agent->sample_order.size()>4096) {
          agent->sample_metadata.erase(agent->sample_order.front());
          agent->sample_order.pop_front();
        }
      }
      const auto status = rocprofiler_sample_device_counting_service(
          agent->context, user_data, ROCPROFILER_COUNTER_FLAG_NONE,
          nullptr, nullptr);
      // SDK finalization can begin before tool_fini joins this thread.
      // Once finalized, no subsequent agent reads can succeed. End the loop
      // without treating that terminal lifecycle state as a sampling failure.
      if (status == ROCPROFILER_STATUS_ERROR_FINALIZED) {
        std::clog << "rocprof_ldms: device sampling stopped: SDK finalized\n";
        return;
      }
      check_status(status, "rocprofiler_sample_device_counting_service");
    }
    lock.lock();

    // Keep the normal cadence anchored to the last scheduled sample. An
    // interval change wakes this wait, even during a long sampling period.
    const auto last = next;
    while (!sampling_stopping_) {
      const auto ms = config_.interval_ms;
      const auto interval = std::chrono::milliseconds{ms};
      next = last + interval;
      const auto now = std::chrono::steady_clock::now();
      if (next <= now) next = now + interval;
      if (!sampling_cv_.wait_until(lock, next, [this, ms] {
            return sampling_stopping_ || config_.interval_ms != ms;
          }))
        break;
    }
  }
}

void DeviceSampler::stop_sampling_thread() {
  {
    std::lock_guard<std::mutex> lock{sampling_mutex_};
    sampling_stopping_ = true;
  }
  sampling_cv_.notify_all();
  if (sampling_thread_.joinable())
    sampling_thread_.join();
}

std::string DeviceSampler::profile_names(size_t group) const {
  if (group >= profile_count()) return "unknown";
  const auto& names = group == 0 ? config_.counters : config_.counter_groups.at(group - 1);
  std::string result;
  for (const auto& name : names) {
    if (!result.empty()) result += ',';
    result += name;
  }
  return result.empty() ? "none" : result;
}

bool DeviceSampler::prepare_profile(const std::vector<std::string>& names,
                                    size_t& group, std::string& error) {
  if (agents_.empty() || names.empty() || names.size() > 64) {
    error = "invalid_counter_request";
    return false;
  }
  const std::unordered_set<std::string> unique(names.begin(), names.end());
  if (unique.size() != names.size()) {
    error = "duplicate_counter";
    return false;
  }

  // The worker owns the profile bank. Buffer callbacks read counter_names and
  // sample metadata, never this bank. Keep those callback lookup tables immutable.
  for (size_t i = 0; i < profile_count(); ++i) {
    const auto& existing = i == 0 ? config_.counters : config_.counter_groups[i - 1];
    if (existing.size() == names.size() &&
        std::is_permutation(existing.begin(), existing.end(), names.begin())) {
      group = i;
      return true;
    }
  }
  if (profile_count() >= 64) {
    error = "profile_limit_64";
    return false;
  }

  // Resolve all agents first; do not create half of a multi-agent selection.
  std::vector<std::vector<rocprofiler_counter_id_t>> ids(agents_.size());
  for (size_t i = 0; i < agents_.size(); ++i) {
    const auto& agent = *agents_[i];
    if (agent.profiles.size() != profile_count()) {
      error = "profile_bank_inconsistent";
      return false;
    }
    for (const auto& name : names) {
      const auto found = std::find_if(agent.counter_names.begin(), agent.counter_names.end(),
                                     [&](const auto& entry) { return entry.second == name; });
      if (found == agent.counter_names.end()) {
        error = "unsupported_counter_" + name + "_agent_" + std::to_string(agent.ordinal);
        return false;
      }
      rocprofiler_counter_id_t id{};
      id.handle = found->first;
      ids[i].push_back(id);
    }
  }

  // Allocate all container storage before creating SDK handles. Until commit,
  // this guard owns the new handles and cleans them up on any failure.
  auto stored_names = names;
  config_.counter_groups.reserve(config_.counter_groups.size() + 1);
  for (auto& agent : agents_) agent->profiles.reserve(profile_count() + 1);
  struct PendingProfiles {
    std::vector<rocprofiler_counter_config_id_t> handles;
    size_t created = 0;
    ~PendingProfiles() {
      for (size_t i = 0; i < created; ++i)
        check_status(rocprofiler_destroy_counter_config(handles[i]),
                     "release uncommitted device profile");
    }
  } pending{std::vector<rocprofiler_counter_config_id_t>(agents_.size()), 0};

  for (size_t i = 0; i < agents_.size(); ++i) {
    const auto status = rocprofiler_create_counter_config(
        agents_[i]->id, ids[i].data(), ids[i].size(), &pending.handles[i]);
    if (status != ROCPROFILER_STATUS_SUCCESS) {
      error = "profile_create_failed_agent_" + std::to_string(agents_[i]->ordinal) +
              "_sdk_" + std::to_string(static_cast<int>(status));
      return false;
    }
    ++pending.created;
  }

  group = profile_count();
  for (size_t i = 0; i < agents_.size(); ++i)
    agents_[i]->profiles.push_back(pending.handles[i]);
  config_.counter_groups.push_back(std::move(stored_names));
  pending.created = 0; // Ownership transferred to agents_; shutdown releases them.
  return true;
}

bool DeviceSampler::select_profile(size_t group,size_t interval_ms) {
  if(group>=profile_count() || interval_ms<10 || interval_ms>60000 || sampling_thread_.joinable()) return false;
  for(const auto& agent : agents_) if(agent->running) return false;
  for(auto& agent : agents_) agent->profile=agent->profiles.at(group);
  config_.interval_ms=interval_ms;
  selected_group_=group;
  return true;
}
bool DeviceSampler::stop() {
  stop_sampling_thread();
  bool ok=true;
  for(auto& agent : agents_) if(agent->running) {
    if(check_status(rocprofiler_stop_context(agent->context),"pause device")) agent->running=false;
    else ok=false;
  }
  return ok;
}
bool DeviceSampler::flush() {
  bool ok=true;
  for(auto& agent : agents_) if(agent->buffer_created)
    ok=check_status(rocprofiler_flush_buffer(agent->buffer),"drain device") && ok;
  return ok;
}
void DeviceSampler::shutdown() {
  stop_sampling_thread();

  for (auto &agent : agents_) {
    if (agent->running) {
      int active = 0;
      const auto query = rocprofiler_context_is_active(agent->context, &active);
      if (query == ROCPROFILER_STATUS_SUCCESS && active)
        check_status(rocprofiler_stop_context(agent->context),
                     "rocprofiler_stop_context (device)");
      agent->running = false;
    }
    if (agent->buffer_created) {
      check_status(rocprofiler_flush_buffer(agent->buffer),
                   "rocprofiler_flush_buffer (device)");
      check_status(rocprofiler_destroy_buffer(agent->buffer),
                   "rocprofiler_destroy_buffer (device)");
      agent->buffer_created = false;
    }
    for(auto profile : agent->profiles)
      check_status(rocprofiler_destroy_counter_config(profile), "destroy device profile");
    agent->profiles.clear();
  }
}

void DeviceSampler::buffer_callback(rocprofiler_context_id_t,
                                    rocprofiler_buffer_id_t,
                                    rocprofiler_record_header_t **headers,
                                    size_t count, void *user_data,
                                    uint64_t drop_count) {
  auto *agent = static_cast<AgentState *>(user_data);
  if (!agent || !agent->owner)
    return;

  if (drop_count)
    std::cerr << "rocprof_ldms: ROCProfiler device buffer dropped "
              << drop_count << " records\n";

  for (size_t i = 0; i < count; ++i) {
    const auto *header = headers[i];
    if (!header ||
        header->hash != rocprofiler_record_header_compute_hash(header->category,
                                                               header->kind) ||
        header->category != ROCPROFILER_BUFFER_CATEGORY_COUNTERS ||
        header->kind != ROCPROFILER_COUNTER_RECORD_VALUE)
      continue;

    const auto *source =
        static_cast<const rocprofiler_counter_record_t *>(header->payload);
    if (!source)
      continue;

    rocprofiler_counter_id_t counter_id{};
    if (rocprofiler_query_record_counter_id(source->id, &counter_id) !=
        ROCPROFILER_STATUS_SUCCESS)
      continue;

    DeviceRecord record{};
    record.agent_id = source->agent_id.handle;
    record.sample_timestamp = source->user_data.value;
    record.counter_group=UINT64_MAX; // unknown if the bounded history expired
    {
      std::lock_guard<std::mutex> metadata_lock(agent->sample_metadata_mutex);
      auto found=agent->sample_metadata.find(source->user_data.value);
      if(found!=agent->sample_metadata.end()) {
        record.counter_group=found->second.first;
        record.collection_epoch=found->second.second;
      }
    }
    record.counter_instance_id = source->id;
    record.counter_id = counter_id.handle;
    record.dispatch_id = source->dispatch_id;
    record.value_valid = std::isfinite(source->counter_value) ? 1 : 0;
    record.value = record.value_valid ? source->counter_value : 0.0;

    const auto name = agent->counter_names.find(counter_id.handle);
    record.counter_name =
        name == agent->counter_names.end() ? "unknown" : name->second;
    agent->owner->window_.add(std::move(record));
  }
}

static void write_record(JsonRow& row, const DeviceRecord& record) {
  row.field("agent_id", record.agent_id);
  row.field("sample_timestamp", record.sample_timestamp);
  row.field("counter_instance_id", record.counter_instance_id);
  row.field("counter_id", record.counter_id);
  row.field("dispatch_id", record.dispatch_id);
  row.field("counter_name", record.counter_name);
  row.field("value_valid", record.value_valid);
  row.field("value", record.value);
  row.field("collection_method", record.collection_method);
  row.field("kernel_id", record.kernel_id);
  row.field("kernel_name", record.kernel_name);
  row.field("counter_group", record.counter_group);
  row.field("replay_pass", record.replay_pass);
  row.field("replay_pass_count", record.replay_pass_count);
  row.field("requested_pass_count", record.requested_pass_count);
  row.field("dispatch_start_ns", record.dispatch_start_ns);
  row.field("dispatch_end_ns", record.dispatch_end_ns);
  row.field("collection_epoch", record.collection_epoch);
}

bool DeviceSampler::publish_window(Publisher &publisher, const std::string &tag,
                                   const std::string &producer,
                                   const std::string &job_id, uint64_t pid,
                                   size_t max_records) {
  // The SDK buffer and our publication window are separate queues. Flush
  // buffered SDK records before rotation when periodic delivery is requested.
  if (config_.flush_on_window) {
    for (auto &agent : agents_) {
      if (agent->buffer_created) {
        const auto status = rocprofiler_flush_buffer(agent->buffer);
        if (status == ROCPROFILER_STATUS_ERROR_FINALIZED) break;
        check_status(status, "rocprofiler_flush_buffer (periodic device)");
      }
    }
  }
  return publisher.publish_window(tag, producer, job_id, pid, max_records,
                                  window_.rotate(), write_record);
}

} // namespace rocm_ldms
