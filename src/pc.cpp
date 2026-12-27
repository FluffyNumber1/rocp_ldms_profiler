#include "pc.hpp"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <limits>
#include <sstream>
#include <utility>

namespace rocm_ldms
{
namespace
{

const size_t kBufferSize = 8 * 1024 * 1024;  // 8 MB ROCprofiler delivery buffer
const size_t kWatermark = 4 * 1024 * 1024;   // Threshold for delivery

const char* method_name(ToolConfig::Pc::Method method)
{
    return method == ToolConfig::Pc::Method::HostTrap ? "host_trap" : "stochastic";
}

// Both SDK record types contain these fields; stochastic adds a snapshot.
template <typename Sample>
PcRecord common_pc_record(uint64_t agent_id, const Sample& sample,
                          ToolConfig::Pc::Method method)
{
    PcRecord record{};
    record.sampling_method = method;
    record.agent_id = agent_id;
    record.timestamp = sample.timestamp;
    record.dispatch_id = sample.dispatch_id;
    record.correlation_internal = sample.correlation_id.internal;
    record.correlation_external = sample.correlation_id.external.value;
    record.code_object_id = sample.pc.code_object_id;
    record.code_object_offset = sample.pc.code_object_offset;
    record.exec_mask = sample.exec_mask;
    record.workgroup_x = sample.workgroup_id.x;
    record.workgroup_y = sample.workgroup_id.y;
    record.workgroup_z = sample.workgroup_id.z;
    record.wave_in_group = sample.wave_in_group;
    record.chiplet = sample.hw_id.chiplet;
    record.shader_engine = sample.hw_id.shader_engine_id;
    record.shader_array = sample.hw_id.shader_array_id;
    record.cu_or_wgp_id = sample.hw_id.cu_or_wgp_id;
    record.simd_id = sample.hw_id.simd_id;
    record.wave_slot = sample.hw_id.wave_id;
    record.pipe_id = sample.hw_id.pipe_id;
    record.hardware_workgroup_slot = sample.hw_id.workgroup_id;
    record.vm_id = sample.hw_id.vm_id;
    record.queue_id = sample.hw_id.queue_id;
    record.ace_id = sample.hw_id.microengine_id;
    return record;
}

// Check the status of ROCprofiler calls with this function to reduce
// repeated status checks throughout the code.
bool check_status(rocprofiler_status_t status, const char* operation)
{
    if(status == ROCPROFILER_STATUS_SUCCESS)
        return true;

    std::cerr
        << "rocprof_ldms: "
        << operation
        << " failed with ROCProfiler status "
        << status
        << '\n';

    return false;
}

// Stochastic PC sampling can require a power-of-two cycle interval.
size_t nearest_supported_power_of_two(
    size_t value,
    size_t minimum,
    size_t maximum)
{
    size_t power = 1;

    while(power < value &&
          power <= std::numeric_limits<size_t>::max() / 2)
    {
        power <<= 1;
    }

    if(power > maximum)
    {
        power = 1;

        while(power <= maximum / 2)
            power <<= 1;
    }

    while(power < minimum &&
          power <= std::numeric_limits<size_t>::max() / 2)
    {
        power <<= 1;
    }

    return std::clamp(power, minimum, maximum);
}

}  // namespace


// Callback for rocprofiler_query_pc_sampling_agent_configurations(...).
// Copies the configurations returned by ROCprofiler into our AgentState vector.
rocprofiler_status_t PcSampler::collect_configurations(
    const rocprofiler_pc_sampling_configuration_t* configurations,
    size_t count,
    void* user_data)
{
    auto* output =
        static_cast<
            std::vector<rocprofiler_pc_sampling_configuration_t>*>(
                user_data);

    output->clear();

    if(count != 0)
    {
        output->assign(
            configurations,
            configurations + count);
    }

    return ROCPROFILER_STATUS_SUCCESS;
}


// Lists what PC-sampling configurations a GPU agent currently supports.
bool PcSampler::query_configurations(
    AgentState& agent)
{
    agent.configurations.clear();

    const auto status =
        rocprofiler_query_pc_sampling_agent_configurations(
            agent.id,
            collect_configurations,
            &agent.configurations);

    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        // Preserve the SDK's reason instead of reporting every query failure
        // as unsupported hardware (runtime/driver failures use this path too).
        std::cerr
            << "rocprof_ldms: PC sampling unavailable for GPU '"
            << agent.name
            << "': rocprofiler_query_pc_sampling_agent_configurations returned "
            << "ROCProfiler status " << status << '\n';

        return false;
    }

    return !agent.configurations.empty();
}


// Callback function for rocprofiler_query_available_agents(...).
// Discovers GPU agents, creates an AgentState for each GPU,
// queries its supported PC-sampling configurations,
// and stores only GPUs that support PC sampling.
rocprofiler_status_t PcSampler::collect_gpu_agents(
    rocprofiler_agent_version_t version,
    const void** agents,
    size_t count,
    void* user_data)
{
    if(version != ROCPROFILER_AGENT_INFO_VERSION_0 ||
       user_data == nullptr)
    {
        return ROCPROFILER_STATUS_ERROR;
    }

    // Recover the PcSampler instance passed into
    // rocprofiler_query_available_agents(...).
    auto* self =
        static_cast<PcSampler*>(user_data);

    // We requested AGENT_INFO_VERSION_0, so the returned agents
    // can be interpreted as rocprofiler_agent_t objects.
    auto* agent_list =
        reinterpret_cast<const rocprofiler_agent_t**>(agents);

    for(size_t i = 0; i < count; ++i)
    {
        // PC sampling is only needed for GPU agents.
        if(agent_list[i]->type !=
           ROCPROFILER_AGENT_TYPE_GPU)
        {
            continue;
        }

        // Maintain our own per-GPU state containing the ROCprofiler
        // agent ID, buffer, callback thread, and PC configurations.
        auto agent =
            std::make_unique<AgentState>();

        agent->owner = self;

        agent->id =
            agent_list[i]->id;

        agent->name =
            agent_list[i]->name != nullptr
                ? agent_list[i]->name
                : "unknown";

        // Only store GPU agents for which PC sampling is available.
        if(self->query_configurations(*agent) && self->sampling_configuration(*agent))
        {
            self->agents_.emplace_back(
                std::move(agent));
        }
        else
        {
            std::cerr << "rocprof_ldms: skipping GPU '" << agent->name
                      << "': requested " << method_name(self->method_)
                      << " PC-sampling method/unit is unavailable\n";
        }
    }

    return ROCPROFILER_STATUS_SUCCESS;
}


// Query results, rather than a GPU model name, determine support.
const rocprofiler_pc_sampling_configuration_t*
PcSampler::sampling_configuration(
    const AgentState& agent) const
{
    const auto itr =
        std::find_if(
            agent.configurations.begin(),
            agent.configurations.end(),
            [this](const rocprofiler_pc_sampling_configuration_t& configuration)
            {
                const bool host_trap = method_ == ToolConfig::Pc::Method::HostTrap;
                return
                    configuration.method ==
                        (host_trap ? ROCPROFILER_PC_SAMPLING_METHOD_HOST_TRAP :
                                     ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC)
                    &&
                    configuration.unit ==
                        (host_trap ? ROCPROFILER_PC_SAMPLING_UNIT_TIME :
                                     ROCPROFILER_PC_SAMPLING_UNIT_CYCLES);
            });

    return
        itr == agent.configurations.end()
            ? nullptr
            : &*itr;
}


// Configure the requested method with the interval supported by this GPU.
bool PcSampler::configure_agent(
    AgentState& agent)
{
    // Re-query immediately before configuration because PC-sampling
    // availability can change between discovery and configuration.
    if(!query_configurations(agent))
        return false;

    const auto* configuration =
        sampling_configuration(agent);

    if(configuration == nullptr)
    {
        std::cerr
            << "rocprof_ldms: GPU '"
            << agent.name
            << "' has no " << method_name(method_)
            << " PC-sampling configuration with the requested unit\n";

        return false;
    }

    if(configuration->min_interval == 0 ||
       configuration->min_interval > configuration->max_interval)
    {
        std::cerr << "rocprof_ldms: invalid PC-sampling interval bounds\n";
        return false;
    }
    // Keep the configured interval within the bounds reported
    // by ROCprofiler for this GPU.
    size_t interval =
        std::clamp(
            interval_,
            configuration->min_interval,
            configuration->max_interval);

    // Some stochastic configurations require a power-of-two interval.
    if((configuration->flags &
        ROCPROFILER_PC_SAMPLING_CONFIGURATION_FLAGS_INTERVAL_POW2)
       != 0)
    {
        interval =
            nearest_supported_power_of_two(
                interval,
                configuration->min_interval,
                configuration->max_interval);
    }

    // Associate the selected sampling method on this GPU with this context
    // and this GPU's ROCprofiler buffer.
    const auto status =
        rocprofiler_configure_pc_sampling_service(
            context_,
            agent.id,
            configuration->method,
            configuration->unit,
            interval,
            agent.buffer,
            0);

    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        return check_status(
            status,
            "rocprofiler_configure_pc_sampling_service");
    }

    std::cerr
        << "rocprof_ldms: " << method_name(method_) << " PC sampling GPU '"
        << agent.name
        << "' every "
        << interval
        << (method_ == ToolConfig::Pc::Method::HostTrap ? " us" : " cycles")
        << " (requested " << interval_ << ")\n";

    return true;
}


// Configure the complete ROCprofiler PC-sampling service.
// Creates the context, discovers usable GPUs, creates one buffer
// per GPU, configures PC sampling, and assigns callback threads.
bool PcSampler::configure(
    const ToolConfig::Pc& config)
{
    sdk_callbacks_.store(0, std::memory_order_relaxed);
    sdk_headers_received_.store(0, std::memory_order_relaxed);
    sdk_samples_accepted_.store(0, std::memory_order_relaxed);
    sdk_invalid_samples_.store(0, std::memory_order_relaxed);
    sdk_filtered_headers_.store(0, std::memory_order_relaxed);
    sdk_drops_.store(0, std::memory_order_relaxed);
    sdk_summary_printed_ = false;
    method_ = config.method;
    interval_ = method_ == ToolConfig::Pc::Method::HostTrap ?
        config.interval_us : config.interval_cycles;
    if(interval_ == 0)
    {
        std::cerr << "rocprof_ldms: PC-sampling interval must be positive\n";
        return false;
    }

    window_.reset();  // Clear the LDMS window.

    // Create the ROCprofiler context that owns the PC-sampling services.
    if(!check_status(
           rocprofiler_create_context(
               &context_),
           "rocprofiler_create_context (pc)"))
    {
        return false;
    }

    context_created_ = true;

    // Discover available agents. ROCprofiler invokes collect_gpu_agents(),
    // which filters GPUs and queries their PC-sampling configurations.
    if(!check_status(
           rocprofiler_query_available_agents(
               ROCPROFILER_AGENT_INFO_VERSION_0,
               collect_gpu_agents,
               sizeof(rocprofiler_agent_t),
               this),
           "rocprofiler_query_available_agents (pc)"))
    {
        return false;
    }

    if(agents_.empty())
    {
        std::cerr
            << "rocprof_ldms: no GPU supports the requested "
            << method_name(method_) << " PC-sampling method/unit; "
            << "check GPU, driver, firmware, and ROCm support\n";

        return false;
    }

    for(auto& agent : agents_)
    {
        // Create one ROCprofiler delivery buffer per GPU.
        // PC-sampling records generated for this GPU are delivered
        // through buffer_callback().
        if(!check_status(
               rocprofiler_create_buffer(
                   context_,
                   kBufferSize,
                   kWatermark,
                   ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                   buffer_callback,
                   agent.get(),
                   &agent->buffer),
               "rocprofiler_create_buffer (pc)"))
        {
            return false;
        }

        agent->has_buffer = true;

        // Configure the selected PC-sampling method for this GPU and
        // associate the sampling service with its buffer.
        if(!configure_agent(*agent))
            return false;

        // Create and assign a dedicated ROCprofiler callback thread
        // for this GPU's buffer so buffered PC-sampling records are
        // delivered independently of other buffers.
        if(!check_status(
               rocprofiler_create_callback_thread(
                   &agent->callback_thread),
               "rocprofiler_create_callback_thread (pc)")
           ||
           !check_status(
               rocprofiler_assign_callback_thread(
                   agent->buffer,
                   agent->callback_thread),
               "rocprofiler_assign_callback_thread (pc)"))
        {
            return false;
        }
    }

    // Verify that the completed ROCprofiler context is valid before
    // attempting to start PC sampling.
    int valid = 0;

    return
        check_status(
            rocprofiler_context_is_valid(
                context_,
                &valid),
            "rocprofiler_context_is_valid (pc)")
        &&
        valid != 0;
}


// Activate the configured PC-sampling context.
bool PcSampler::start()
{
    if(!context_created_ || running_)
        return context_created_;

    if(!check_status(
           rocprofiler_start_context(
               context_),
           "rocprofiler_start_context (pc)"))
    {
        return false;
    }

    running_ = true;

    return true;
}


// Stop collection without destroying the configured context/buffers.
bool PcSampler::stop() {
    if(!running_) return true;
    if(!check_status(rocprofiler_stop_context(context_), "pause pc")) return false;
    running_=false; return true;
}

// Force any records still waiting in each ROCprofiler buffer
// through buffer_callback().
bool PcSampler::flush()
{
    bool ok=true;
    for(auto& agent : agents_)
    {
        if(agent->has_buffer)
        {
            ok = check_status(
                rocprofiler_flush_buffer(
                    agent->buffer),
                "rocprofiler_flush_buffer (pc)") && ok;
        }
    }
    return ok;
}


// Stop PC sampling, flush pending samples, destroy ROCprofiler
// buffers, and release our per-GPU AgentState objects.
void PcSampler::shutdown()
{
    stop();

    flush();

    for(auto& agent : agents_)
    {
        if(!agent->has_buffer)
            continue;

        check_status(
            rocprofiler_destroy_buffer(
                agent->buffer),
            "rocprofiler_destroy_buffer (pc)");

        agent->has_buffer = false;
    }

    agents_.clear();
    if(!sdk_summary_printed_)
    {
        std::fprintf(stderr,
            "TIMING pc_sdk_callbacks=%llu\n"
            "TIMING pc_sdk_headers_received=%llu\n"
            "TIMING pc_sdk_samples_accepted=%llu\n"
            "TIMING pc_sdk_invalid_samples=%llu\n"
            "TIMING pc_sdk_filtered_headers=%llu\n"
            "TIMING pc_sdk_drops=%llu\n",
            static_cast<unsigned long long>(sdk_callbacks_.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(sdk_headers_received_.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(sdk_samples_accepted_.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(sdk_invalid_samples_.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(sdk_filtered_headers_.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(sdk_drops_.load(std::memory_order_relaxed)));
        sdk_summary_printed_ = true;
    }
}


// Convert one ROCprofiler stochastic-v0 PC-sampling record into
// our internal PcRecord and add it to the current LDMS window.
void PcSampler::handle_record(
    AgentState& agent,
    const rocprofiler_pc_sampling_record_stochastic_v0_t& sample)
{
    PcRecord record = common_pc_record(agent.id.handle, sample,
                                       ToolConfig::Pc::Method::Stochastic);

    record.wave_count =
        sample.wave_count;

    record.wave_issued =
        sample.wave_issued;

    record.instruction_type =
        sample.inst_type;


    // Scheduler / issue-state snapshot.
    record.reason_not_issued =
        sample.snapshot.reason_not_issued;

    record.issue_valu =
        sample.snapshot.arb_state_issue_valu;

    record.issue_matrix =
        sample.snapshot.arb_state_issue_matrix;

    record.issue_lds =
        sample.snapshot.arb_state_issue_lds;

    record.issue_lds_direct =
        sample.snapshot.arb_state_issue_lds_direct;

    record.issue_scalar =
        sample.snapshot.arb_state_issue_scalar;

    record.issue_vmem_tex =
        sample.snapshot.arb_state_issue_vmem_tex;

    record.issue_flat =
        sample.snapshot.arb_state_issue_flat;

    record.issue_exp =
        sample.snapshot.arb_state_issue_exp;

    record.issue_misc =
        sample.snapshot.arb_state_issue_misc;

    record.issue_brmsg =
        sample.snapshot.arb_state_issue_brmsg;


    // Scheduler stall-state snapshot.
    record.stall_valu =
        sample.snapshot.arb_state_stall_valu;

    record.stall_matrix =
        sample.snapshot.arb_state_stall_matrix;

    record.stall_lds =
        sample.snapshot.arb_state_stall_lds;

    record.stall_lds_direct =
        sample.snapshot.arb_state_stall_lds_direct;

    record.stall_scalar =
        sample.snapshot.arb_state_stall_scalar;

    record.stall_vmem_tex =
        sample.snapshot.arb_state_stall_vmem_tex;

    record.stall_flat =
        sample.snapshot.arb_state_stall_flat;

    record.stall_exp =
        sample.snapshot.arb_state_stall_exp;

    record.stall_misc =
        sample.snapshot.arb_state_stall_misc;

    record.stall_brmsg =
        sample.snapshot.arb_state_stall_brmsg;

    record.dual_issue_valu =
        sample.snapshot.dual_issue_valu;


    // Memory counters are only meaningful when ROCprofiler marks
    // them as present for this stochastic sample.
    record.has_memory_counter =
        sample.flags.has_memory_counter;

    if(sample.flags.has_memory_counter)
    {
        record.memory_load_count =
            sample.memory_counters.load_cnt;

        record.memory_store_count =
            sample.memory_counters.store_cnt;

        record.memory_bvh_count =
            sample.memory_counters.bvh_cnt;

        record.memory_sample_count =
            sample.memory_counters.sample_cnt;

        record.memory_ds_count =
            sample.memory_counters.ds_cnt;

        record.memory_km_count =
            sample.memory_counters.km_cnt;
    }

    // ROCprofiler's job ends here. From this point on the sample is
    // represented by our own PcRecord and managed by our LDMS window.
    window_.add(
        std::move(record));
}


// Host-trap provides PC/location/correlation data but no stochastic snapshot.
void PcSampler::handle_record(
    AgentState& agent,
    const rocprofiler_pc_sampling_record_host_trap_v0_t& sample)
{
    window_.add(common_pc_record(agent.id.handle, sample,
                                  ToolConfig::Pc::Method::HostTrap));
}


// Rotate the current PC-sampling window and publish all collected
// PcRecords as compact LDMS messages.
static void write_record(JsonRow& row, const PcRecord& record) {
    row.field("sampling_method", std::string(method_name(record.sampling_method)));
    row.field("agent_id", record.agent_id);
    row.field("timestamp", record.timestamp);
    row.field("dispatch_id", record.dispatch_id);
    row.field("correlation_internal", record.correlation_internal);
    row.field("correlation_external", record.correlation_external);
    row.field("code_object_id", record.code_object_id);
    row.field("code_object_offset", record.code_object_offset);
    row.field("exec_mask", record.exec_mask);
    row.field("workgroup_x", record.workgroup_x);
    row.field("workgroup_y", record.workgroup_y);
    row.field("workgroup_z", record.workgroup_z);
    row.field("wave_in_group", record.wave_in_group);
    row.field("wave_count", record.wave_count);
    row.field("wave_issued", record.wave_issued);
    row.field("instruction_type", record.instruction_type);
    row.field("reason_not_issued", record.reason_not_issued);
    row.field("issue_valu", record.issue_valu);
    row.field("issue_matrix", record.issue_matrix);
    row.field("issue_lds", record.issue_lds);
    row.field("issue_lds_direct", record.issue_lds_direct);
    row.field("issue_scalar", record.issue_scalar);
    row.field("issue_vmem_tex", record.issue_vmem_tex);
    row.field("issue_flat", record.issue_flat);
    row.field("issue_exp", record.issue_exp);
    row.field("issue_misc", record.issue_misc);
    row.field("issue_brmsg", record.issue_brmsg);
    row.field("stall_valu", record.stall_valu);
    row.field("stall_matrix", record.stall_matrix);
    row.field("stall_lds", record.stall_lds);
    row.field("stall_lds_direct", record.stall_lds_direct);
    row.field("stall_scalar", record.stall_scalar);
    row.field("stall_vmem_tex", record.stall_vmem_tex);
    row.field("stall_flat", record.stall_flat);
    row.field("stall_exp", record.stall_exp);
    row.field("stall_misc", record.stall_misc);
    row.field("stall_brmsg", record.stall_brmsg);
    row.field("dual_issue_valu", record.dual_issue_valu);
    row.field("chiplet", record.chiplet);
    row.field("shader_engine", record.shader_engine);
    row.field("shader_array", record.shader_array);
    row.field("cu_or_wgp_id", record.cu_or_wgp_id);
    row.field("simd_id", record.simd_id);
    row.field("wave_slot", record.wave_slot);
    row.field("pipe_id", record.pipe_id);
    row.field("hardware_workgroup_slot", record.hardware_workgroup_slot);
    row.field("vm_id", record.vm_id);
    row.field("queue_id", record.queue_id);
    row.field("ace_id", record.ace_id);
    row.field("has_memory_counter", record.has_memory_counter);
    row.field("memory_load_count", record.memory_load_count);
    row.field("memory_store_count", record.memory_store_count);
    row.field("memory_bvh_count", record.memory_bvh_count);
    row.field("memory_sample_count", record.memory_sample_count);
    row.field("memory_ds_count", record.memory_ds_count);
    row.field("memory_km_count", record.memory_km_count);
}

bool PcSampler::publish_window(
    Publisher& publisher,
    const std::string& tag,
    const std::string& producer,
    const std::string& job_id,
    uint64_t pid,
    size_t max_records)
{
    // Drain SDK/HSA delivery buffers even when their 4 MiB watermark is unmet.
    // The SDK flush completes callbacks before we rotate our publication window.
    flush();
    return publisher.publish_window(tag, producer, job_id, pid, max_records,
                                    window_.rotate(), write_record);
}


// ROCprofiler buffer callback used at runtime.
// Receives batches of generic ROCprofiler records, filters for valid
// host-trap/stochastic-v0 PC samples, and dispatches by the SDK record kind.
void PcSampler::buffer_callback(
    rocprofiler_context_id_t,
    rocprofiler_buffer_id_t,
    rocprofiler_record_header_t** headers,
    size_t count,
    void* user_data,
    uint64_t drop_count)
{
    // create_buffer() stored this GPU's AgentState as callback user_data.
    auto* agent =
        static_cast<AgentState*>(
            user_data);

    if(agent == nullptr ||
       agent->owner == nullptr)
    {
        return;
    }

    auto& owner = *agent->owner;
    owner.sdk_callbacks_.fetch_add(1, std::memory_order_relaxed);
    owner.sdk_headers_received_.fetch_add(count, std::memory_order_relaxed);
    owner.sdk_drops_.fetch_add(drop_count, std::memory_order_relaxed);
    uint64_t accepted = 0;
    uint64_t invalid = 0;
    uint64_t filtered = 0;

    for(size_t i = 0;
        i < count;
        ++i)
    {
        const auto* header =
            headers ? headers[i] : nullptr;

        // Validate the generic ROCprofiler record header before using it.
        if(header == nullptr ||
           header->hash !=
               rocprofiler_record_header_compute_hash(
                   header->category,
                   header->kind))
        {
            ++filtered;
            continue;
        }

        // Ignore records that are not from the PC-sampling service.
        if(header->category !=
           ROCPROFILER_BUFFER_CATEGORY_PC_SAMPLING)
        {
            ++filtered;
            continue;
        }

        // Ignore explicitly invalid PC-sampling records.
        if(header->kind ==
           ROCPROFILER_PC_SAMPLING_RECORD_INVALID_SAMPLE)
        {
            ++invalid;
            continue;
        }

        if(header->payload == nullptr)
        {
            ++filtered;
            continue;
        }

        switch(header->kind)
        {
        case ROCPROFILER_PC_SAMPLING_RECORD_STOCHASTIC_V0_SAMPLE:
            agent->owner->handle_record(*agent,
                *static_cast<const rocprofiler_pc_sampling_record_stochastic_v0_t*>(header->payload));
            ++accepted;
            break;
        case ROCPROFILER_PC_SAMPLING_RECORD_HOST_TRAP_V0_SAMPLE:
            agent->owner->handle_record(*agent,
                *static_cast<const rocprofiler_pc_sampling_record_host_trap_v0_t*>(header->payload));
            ++accepted;
            break;
        default:
            ++filtered;
            break;
        }
    }
    owner.sdk_samples_accepted_.fetch_add(accepted, std::memory_order_relaxed);
    owner.sdk_invalid_samples_.fetch_add(invalid, std::memory_order_relaxed);
    owner.sdk_filtered_headers_.fetch_add(filtered, std::memory_order_relaxed);
}

}  // namespace rocm_ldms
