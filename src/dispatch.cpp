#include "dispatch.hpp"
#include "device.hpp"

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>

#ifndef ROCM_LDMS_HAS_KERNEL_REPLAY
# if __has_include(<rocprofiler-sdk/experimental/kernel_replay.h>)
#  define ROCM_LDMS_HAS_KERNEL_REPLAY 1
# else
#  define ROCM_LDMS_HAS_KERNEL_REPLAY 0
# endif
#endif
#if ROCM_LDMS_HAS_KERNEL_REPLAY
#include <rocprofiler-sdk/experimental/kernel_replay.h>
#endif

#include <chrono>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace rocm_ldms {
namespace {
void require(rocprofiler_status_t status, const char* operation) {
  if(status != ROCPROFILER_STATUS_SUCCESS)
    throw std::runtime_error{std::string{operation} + ": SDK status " + std::to_string(status)};
}
uint64_t epoch_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}
} // namespace

struct DispatchSampler::Impl {
  struct Agent {
    rocprofiler_agent_id_t id{};
    size_t ordinal=0, matched=0, selected=0;
    std::vector<rocprofiler_counter_config_id_t> profiles;
    std::unordered_map<uint64_t,std::string> counter_names;
  };
  struct Selection {
    bool selected=false, saw_pass=false;
    uint64_t requested=1;
    std::string name;
  };
  struct Result {
    Selection selection;
    uint64_t pass=0, passes=1;
  };
  struct Pass {
    Impl* owner=nullptr;
    uint64_t dispatch=0, index=0, count=1;
  };
  static thread_local Pass current;

  ToolConfig::Dispatch config;
  DeviceSampler* sink=nullptr;
  std::regex include, exclude;
  std::vector<Agent> agents;
  std::unordered_map<uint64_t,std::string> names;
  std::unordered_map<uint64_t,Selection> decisions;
  std::unordered_map<uint64_t,Result> pending;
  uint64_t next_token=0;
  std::vector<uint64_t> pass_counter_callbacks;
  uint64_t counter_records=0, fallback_callbacks=0, incomplete_callbacks=0, callback_errors=0;
  bool counts_reported=false;
  std::mutex mutex;
  std::condition_variable drained;
  rocprofiler_context_id_t counting{}, symbols{}, replay{};
  bool counting_started=false, symbols_started=false, replay_started=false;
  bool stopping=false;

  // Called with mutex held: this is a shutdown snapshot, not a storage receipt.
  void report_counts() {
    if(counts_reported) return;
    counts_reported=true;
    std::fprintf(stderr,"TIMING dispatch_profile_groups=%zu\n",pass_counter_callbacks.size());
    for(size_t pass=0;pass<pass_counter_callbacks.size();++pass)
      std::fprintf(stderr,"TIMING dispatch_pass_%zu_counter_callbacks=%llu\n",pass,
          static_cast<unsigned long long>(pass_counter_callbacks[pass]));
    std::fprintf(stderr,"TIMING dispatch_counter_records=%llu\nTIMING dispatch_fallback_callbacks=%llu\n"
        "TIMING dispatch_incomplete_callbacks=%llu\nTIMING dispatch_callback_errors=%llu\n",
        static_cast<unsigned long long>(counter_records),static_cast<unsigned long long>(fallback_callbacks),
        static_cast<unsigned long long>(incomplete_callbacks+pending.size()),
        static_cast<unsigned long long>(callback_errors));
  }

  Agent* agent(uint64_t id) {
    for(auto& a: agents) if(a.id.handle == id) return &a;
    return nullptr;
  }
  Selection select(rocprofiler_kernel_dispatch_info_t info) {
    Selection s;
    auto found=names.find(info.kernel_id);
    if(found != names.end()) s.name=found->second;
    auto* a=agent(info.agent_id.handle);
    if(!a || !std::regex_search(s.name,include) ||
       (!config.kernel_exclude.empty() && std::regex_search(s.name,exclude))) return s;
    const auto occurrence=++a->matched;
    if(occurrence < config.first_dispatch ||
       (occurrence-config.first_dispatch)%config.every_n != 0 ||
       (config.max_dispatches && a->selected >= config.max_dispatches)) return s;
    ++a->selected;
    s.selected=true;
    s.requested=config.method == "kernel_replay" ? a->profiles.size() : 1;
    return s;
  }

  static rocprofiler_status_t gpu_agents(rocprofiler_agent_version_t version,
      const void** data, size_t count, void* args) {
    if(version != ROCPROFILER_AGENT_INFO_VERSION_0) return ROCPROFILER_STATUS_ERROR;
    auto& self=*static_cast<Impl*>(args);
    for(size_t i=0;i<count;++i) {
      const auto* a=static_cast<const rocprofiler_agent_t*>(data[i]);
      if(a->type != ROCPROFILER_AGENT_TYPE_GPU) continue;
      Agent state; state.id=a->id; state.ordinal=self.agents.size();
      self.agents.push_back(std::move(state));
    }
    return ROCPROFILER_STATUS_SUCCESS;
  }
  static rocprofiler_status_t counters(rocprofiler_agent_id_t,
      rocprofiler_counter_id_t* ids, size_t count, void* args) {
    auto& output=*static_cast<std::vector<rocprofiler_counter_id_t>*>(args);
    if(count) output.insert(output.end(),ids,ids+count);
    return ROCPROFILER_STATUS_SUCCESS;
  }
  static void symbol(rocprofiler_callback_tracing_record_t record,
                     rocprofiler_user_data_t*,void* args) noexcept {
    if(record.operation != ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER ||
       record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD || !record.payload) return;
    try {
      auto& self=*static_cast<Impl*>(args);
      auto* data=static_cast<rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(record.payload);
      std::lock_guard<std::mutex> lock{self.mutex};
      self.names[data->kernel_id]=data->kernel_name ? data->kernel_name : "";
    } catch(const std::exception& e) {
      std::lock_guard<std::mutex> lock{static_cast<Impl*>(args)->mutex};
      ++static_cast<Impl*>(args)->callback_errors;
      std::cerr << "rocprof_ldms: dispatch symbol: " << e.what() << '\n';
    }
  }

#if ROCM_LDMS_HAS_KERNEL_REPLAY
  static uint64_t passes(rocprofiler_kernel_dispatch_info_t,rocprofiler_user_data_t data) {
    return data.value; // never zero: no unbounded replay loop
  }
  static void replay_callback(rocprofiler_callback_tracing_record_t record,
      rocprofiler_user_data_t* user,void* args) noexcept {
    if(!record.payload || !user) return;
    auto& self=*static_cast<Impl*>(args);
    auto* data=static_cast<rocprofiler_callback_tracing_kernel_replay_data_t*>(record.payload);
    try {
      std::lock_guard<std::mutex> lock{self.mutex};
      const auto id=data->dispatch_info.dispatch_id;
      if(record.operation == ROCPROFILER_KERNEL_REPLAY_CONFIG) {
        if(record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER) {
          auto decision=self.select(data->dispatch_info);
          user->value=decision.requested;
          self.decisions[id]=std::move(decision);
          data->replay_pass_count=passes;
        } else if(record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT) {
          const auto found=self.decisions.find(id);
          if(found != self.decisions.end() && found->second.saw_pass) {
            self.decisions.erase(found);
          }
          // No PASS: CONFIG EXIT can precede the ordinary dispatch callback.
          // Keep the decision so exclusions and sampling budgets are applied once.
        }
      } else if(record.operation == ROCPROFILER_KERNEL_REPLAY_PASS) {
        if(record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER) {
          auto found=self.decisions.find(id);
          if(found == self.decisions.end() || data->total_passes == 0 ||
             data->current_pass >= data->total_passes)
            throw std::runtime_error{"invalid replay pass metadata"};
          found->second.saw_pass=true;
          current={&self,id,data->current_pass,data->total_passes};
        } else if(record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT) {
          if(current.owner == &self) {
            current={};
          }
        }
      }
    } catch(const std::exception& e) {
      current={};
      std::lock_guard<std::mutex> lock{self.mutex};
      ++self.callback_errors;
      std::cerr << "rocprof_ldms: replay callback: " << e.what() << '\n';
    }
  }
#endif

  static void dispatch(rocprofiler_dispatch_counting_service_data_t data,
      rocprofiler_counter_config_id_t* profile,rocprofiler_user_data_t* user,void* args) noexcept {
    *profile={}; *user={};
    auto& self=*static_cast<Impl*>(args);
    try {
      std::lock_guard<std::mutex> lock{self.mutex};
      if(self.stopping) return;
      auto* a=self.agent(data.dispatch_info.agent_id.handle);
      if(!a) { self.decisions.erase(data.dispatch_info.dispatch_id); return; }
      Result result;
      const auto id=data.dispatch_info.dispatch_id;
      auto found=self.decisions.find(id);
      const bool in_pass=current.owner == &self && current.dispatch == id;
      if(found != self.decisions.end()) {
        result.selection=found->second;
        if(!in_pass) self.decisions.erase(found);
      } else result.selection=self.select(data.dispatch_info);
      if(!result.selection.selected) return;
      if(in_pass) { result.pass=current.index; result.passes=current.count; }
      if(result.pass >= a->profiles.size()) throw std::runtime_error{"counter group index out of range"};
      const auto token=++self.next_token;
      self.pending.emplace(token,std::move(result));
      user->value=token; // copied by SDK; independent of the submitting thread's TLS
      *profile=a->profiles[in_pass ? current.index : 0];
    } catch(const std::exception& e) {
      std::lock_guard<std::mutex> lock{self.mutex};
      ++self.callback_errors;
      std::cerr << "rocprof_ldms: dispatch selection: " << e.what() << '\n';
    }
  }
  static void records(rocprofiler_dispatch_counting_service_data_t data,
      rocprofiler_counter_record_t* values,size_t count,rocprofiler_user_data_t user,void* args) noexcept {
    auto& self=*static_cast<Impl*>(args);
    std::unique_lock<std::mutex> lock{self.mutex};
    const auto found=self.pending.find(user.value);
    if(found == self.pending.end()) return;
    try {
      const auto& result=found->second;
      auto* a=self.agent(data.dispatch_info.agent_id.handle);
      if(self.sink && a) for(size_t i=0;i<count;++i) {
        rocprofiler_counter_id_t counter{};
        require(rocprofiler_query_record_counter_id(values[i].id,&counter),"dispatch counter ID");
        DeviceRecord row;
        row.agent_id=a->id.handle; row.sample_timestamp=epoch_ns();
        row.counter_instance_id=values[i].id; row.counter_id=counter.handle;
        row.dispatch_id=data.dispatch_info.dispatch_id;
        row.counter_name=a->counter_names.at(counter.handle);
        row.value_valid=std::isfinite(values[i].counter_value) ? 1 : 0;
        row.value=row.value_valid ? values[i].counter_value : 0;
        row.collection_method=self.config.method == "kernel_replay" ? "kernel_replay" : "dispatch";
        row.kernel_id=data.dispatch_info.kernel_id; row.kernel_name=result.selection.name;
        row.counter_group=result.pass; row.replay_pass=result.pass;
        row.replay_pass_count=result.passes; row.requested_pass_count=result.selection.requested;
        row.dispatch_start_ns=data.start_timestamp; row.dispatch_end_ns=data.end_timestamp;
        self.sink->add_dispatch_record(std::move(row));
      }
      // Count a completed pass only after all of its nonempty output was queued.
      if(self.sink && a && count && result.pass < self.pass_counter_callbacks.size()) {
        ++self.pass_counter_callbacks[result.pass];
        self.counter_records+=count;
        if(result.selection.requested > 1 && result.passes == 1) ++self.fallback_callbacks;
      } else ++self.incomplete_callbacks;
    } catch(const std::exception& e) {
      ++self.incomplete_callbacks; ++self.callback_errors;
      std::cerr << "rocprof_ldms: dispatch records: " << e.what() << '\n';
    }
    self.pending.erase(found);
    lock.unlock(); self.drained.notify_all();
  }

  void configure_profiles() {
    require(rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0,
        gpu_agents,sizeof(rocprofiler_agent_t),this),"dispatch GPU agents");
    if(config.agents != "all") {
      std::unordered_set<size_t> selected;
      std::stringstream input{config.agents}; std::string item;
      while(std::getline(input,item,',')) {
        if(item.empty() || item.find_first_not_of("0123456789") != std::string::npos)
          throw std::runtime_error{"invalid dispatch.agents ordinal"};
        const auto ordinal=std::stoull(item);
        if(ordinal >= agents.size() || !selected.insert(ordinal).second)
          throw std::runtime_error{"invalid/duplicate dispatch.agents ordinal"};
      }
      if(selected.empty() || config.agents.back() == ',') throw std::runtime_error{"empty dispatch.agents selection"};
      agents.erase(std::remove_if(agents.begin(),agents.end(),[&](const auto& a) {
        return !selected.count(a.ordinal); }),agents.end());
    }
    if(agents.empty()) throw std::runtime_error{"no GPU agents for dispatch counting"};
    for(auto& a: agents) {
      std::vector<rocprofiler_counter_id_t> supported;
      require(rocprofiler_iterate_agent_supported_counters(a.id,counters,&supported),"dispatch supported counters");
      std::unordered_map<std::string,rocprofiler_counter_id_t> available;
      for(auto id: supported) {
        rocprofiler_counter_info_v0_t info{};
        require(rocprofiler_query_counter_info(id,ROCPROFILER_COUNTER_INFO_VERSION_0,&info),"dispatch counter info");
        if(info.name) { available[info.name]=id; a.counter_names[id.handle]=info.name; }
      }
      for(size_t group=0;group<config.counter_groups.size();++group) {
        std::vector<rocprofiler_counter_id_t> ids;
        for(const auto& name: config.counter_groups[group]) {
          auto found=available.find(name);
          if(found == available.end()) throw std::runtime_error{"GPU ordinal " + std::to_string(a.ordinal) + " lacks counter " + name};
          ids.push_back(found->second);
        }
        rocprofiler_counter_config_id_t profile{};
        require(rocprofiler_create_counter_config(a.id,ids.data(),ids.size(),&profile),
                ("dispatch counter group " + std::to_string(group)).c_str());
        a.profiles.push_back(profile);
      }
      std::clog << "rocprof_ldms: " << config.method << " GPU ordinal=" << a.ordinal
                << " counter groups=" << a.profiles.size() << " every_n=" << config.every_n
                << " max_dispatches=" << config.max_dispatches << '\n';
    }
  }
};
thread_local DispatchSampler::Impl::Pass DispatchSampler::Impl::current{};

DispatchSampler::DispatchSampler(): impl_{std::make_shared<Impl>()} {}
DispatchSampler::~DispatchSampler() = default;
bool DispatchSampler::replay_supported() { return ROCM_LDMS_HAS_KERNEL_REPLAY != 0; }

bool DispatchSampler::configure(const ToolConfig::Dispatch& config,DeviceSampler& sink) {
  auto& s=*impl_; s.config=config; s.sink=&sink;
  s.pass_counter_callbacks.assign(config.counter_groups.size(),0);
  try {
    if(config.method == "kernel_replay" && !replay_supported())
      throw std::runtime_error{"kernel replay requires the experimental SDK kernel_replay.h and matching library; ROCm 7.2 does not provide it"};
    s.include=std::regex{config.kernel_include}; s.exclude=std::regex{config.kernel_exclude};
    s.configure_profiles();
    require(rocprofiler_create_context(&s.symbols),"dispatch symbol context");
    const rocprofiler_tracing_operation_t op=ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER;
    require(rocprofiler_configure_callback_tracing_service(s.symbols,
        ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT,&op,1,Impl::symbol,&s),"dispatch symbol service");
    require(rocprofiler_create_context(&s.counting),"dispatch counter context");
    require(rocprofiler_configure_callback_dispatch_counting_service(s.counting,
        Impl::dispatch,&s,Impl::records,&s),"dispatch counting service");
#if ROCM_LDMS_HAS_KERNEL_REPLAY
    if(config.method == "kernel_replay") {
      require(rocprofiler_create_context(&s.replay),"replay context");
      require(rocprofiler_configure_callback_tracing_service(s.replay,
          ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY,nullptr,0,Impl::replay_callback,&s),"replay service");
    }
#endif
    return true;
  } catch(const std::exception& e) { std::cerr << "rocprof_ldms: " << e.what() << '\n'; return false; }
}
bool DispatchSampler::start() {
  auto& s=*impl_;
  try {
    require(rocprofiler_start_context(s.symbols),"dispatch symbol start"); s.symbols_started=true;
    require(rocprofiler_start_context(s.counting),"dispatch counting start"); s.counting_started=true;
    if(s.config.method == "kernel_replay") {
      require(rocprofiler_start_context(s.replay),"replay start"); s.replay_started=true;
    }
    return true;
  } catch(const std::exception& e) { std::cerr << "rocprof_ldms: " << e.what() << '\n'; return false; }
}
void DispatchSampler::shutdown() {
  auto& s=*impl_;
  { std::lock_guard<std::mutex> lock{s.mutex}; s.stopping=true; }
  for(auto entry: {std::make_pair(s.replay,&s.replay_started),
                  std::make_pair(s.counting,&s.counting_started),
                  std::make_pair(s.symbols,&s.symbols_started)}) {
    if(!*entry.second) continue;
    int active=0;
    if(rocprofiler_context_is_active(entry.first,&active) == ROCPROFILER_STATUS_SUCCESS && active)
      rocprofiler_stop_context(entry.first);
    *entry.second=false;
  }
  std::unique_lock<std::mutex> lock{s.mutex};
  if(!s.drained.wait_for(lock,std::chrono::seconds{30},[&] { return s.pending.empty(); })) {
    std::cerr << "rocprof_ldms: dispatch shutdown has " << s.pending.size() << " unfinished counter callbacks; output incomplete\n";
    s.report_counts();
    s.sink=nullptr; // late SDK callbacks must not touch the destroyed export window
    // Retain callback arguments and profiles until process exit if SDK has not drained.
    static auto* retained=new std::vector<std::shared_ptr<Impl>>;
    retained->push_back(impl_);
    return;
  }
  s.report_counts();
  s.sink=nullptr; s.decisions.clear();
  for(auto& a: s.agents) { for(auto profile: a.profiles) rocprofiler_destroy_counter_config(profile); a.profiles.clear(); }
}
} // namespace rocm_ldms
