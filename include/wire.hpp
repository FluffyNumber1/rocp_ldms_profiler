#pragma once
#include "config.hpp"
#include "timing.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace rocm_ldms::wire {

// RLP1 uses explicit little-endian fields, never native struct layouts.
// Rows of the same shape share a block. The ordinal restores callback order.
struct Bytes {
    std::string data;
    void number(uint64_t n, unsigned width = 8) {
        for (unsigned i = 0; i < width; ++i) {
            data.push_back(static_cast<char>(n & 255));
            n >>= 8;
        }
    }
    template<class... T> void fields(T... values) { (number(values), ...); }
    void real(double v) {
        static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
        uint64_t bits;
        std::memcpy(&bits, &v, 8);
        number(bits);
    }
    void text(const std::string& value) {
        number(value.size());
        data += value;
    }
};

inline std::string wrap(const std::string& bytes) {
    constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out = "RLP1:";
    out.reserve(5 + (bytes.size()+2)/3*4);
    uint32_t bits = 0;
    unsigned left = 0;
    for (unsigned char c : bytes) {
        bits = (bits << 8) | c;
        left += 8;
        while (left >= 6) {
            left -= 6;
            out += alphabet[(bits >> left) & 63];
        }
    }
    if (left) out += alphabet[(bits << (6-left)) & 63];
    while ((out.size()-5) % 4) out += '=';
    return out;
}

struct Block {
    uint64_t type, mask, count;
    Bytes rows;
};

struct Batch {
    std::vector<Block> blocks;
    std::vector<std::string> names;

    uint64_t intern(const std::string& name) {
        auto it = std::find(names.begin(), names.end(), name);
        if (it != names.end()) return it - names.begin();
        names.push_back(name);
        return names.size()-1;
    }
    Bytes& row(uint64_t type, uint64_t mask, uint64_t ordinal) {
        auto it = std::find_if(blocks.begin(), blocks.end(), [&](const Block& b) {
            return b.type == type && b.mask == mask;
        });
        if (it == blocks.end()) {
            blocks.push_back({type, mask, 0, {}});
            it = blocks.end()-1;
        }
        ++it->count;
        it->rows.number(ordinal);
        return it->rows;
    }
    template<class R> void device(const R& r, size_t index) {
        // Preserve even an unexpected dispatch ID returned in device mode.
        const bool periodic = r.collection_method == "device" && !r.dispatch_id &&
            !r.kernel_id && r.kernel_name.empty() && !r.replay_pass &&
            r.replay_pass_count == 1 && r.requested_pass_count == 1 &&
            !r.dispatch_start_ns && !r.dispatch_end_ns;
        auto& out = row(periodic ? 1 : 2, 0, index);
        out.fields(r.agent_id, r.sample_timestamp, r.counter_instance_id,
                   r.counter_id, intern(r.counter_name), r.value_valid,
                   r.counter_group, r.collection_epoch);
        out.real(r.value);
        if (!periodic)
            out.fields(intern(r.collection_method), r.dispatch_id, r.kernel_id,
                       intern(r.kernel_name), r.replay_pass, r.replay_pass_count,
                       r.requested_pass_count, r.dispatch_start_ns, r.dispatch_end_ns);
    }
    template<class R> void trace(const R& r, size_t index) {
        // Bits follow TraceValidField in trace.hpp, frozen for this version.
        const auto mask = r.valid_fields;
        auto& out = row(3, mask, index);
        out.fields(r.kind, r.operation, intern(r.kind_name), intern(r.operation_name));
        auto has = [mask](unsigned bit) { return mask & (1ull << bit); };
        if (has(0)) out.fields(r.start_timestamp, r.end_timestamp);
        if (has(1)) out.fields(r.correlation_internal, r.correlation_external);
        if (has(2)) out.number(r.thread_id);
        if (has(3)) out.number(r.agent_id);
        if (has(4)) out.number(r.queue_id);
        if (has(5)) out.number(r.kernel_id);
        if (has(6)) out.number(r.dispatch_id);
        if (has(7)) out.number(r.src_agent_id);
        if (has(8)) out.number(r.dst_agent_id);
        if (has(9)) out.number(r.bytes);
        if (has(10)) out.number(r.address);
        if (has(11)) out.number(r.src_address);
        if (has(12)) out.number(r.dst_address);
        if (has(13)) out.number(r.flags);
        if (has(14)) out.number(r.version);
        if (has(15)) out.number(r.instance);
        if (has(16)) out.fields(r.private_segment_size, r.group_segment_size,
                                r.workgroup_x, r.workgroup_y, r.workgroup_z,
                                r.grid_x, r.grid_y, r.grid_z);
    }
    template<class R> void pc(const R& r, size_t index) {
        const bool host = r.sampling_method == ToolConfig::Pc::Method::HostTrap;
        auto& out = row(host ? 4 : 5, r.has_memory_counter, index);
        out.fields(r.agent_id, r.timestamp, r.dispatch_id, r.correlation_internal,
                   r.correlation_external, r.code_object_id, r.code_object_offset,
                   r.exec_mask, r.workgroup_x, r.workgroup_y, r.workgroup_z,
                   r.wave_in_group, r.chiplet, r.shader_engine, r.shader_array,
                   r.cu_or_wgp_id, r.simd_id, r.wave_slot, r.pipe_id,
                   r.hardware_workgroup_slot, r.vm_id, r.queue_id, r.ace_id);
        if (!host)
            out.fields(r.wave_count, r.wave_issued, r.instruction_type, r.reason_not_issued,
                       r.issue_valu, r.issue_matrix, r.issue_lds, r.issue_lds_direct,
                       r.issue_scalar, r.issue_vmem_tex, r.issue_flat, r.issue_exp,
                       r.issue_misc, r.issue_brmsg, r.stall_valu, r.stall_matrix,
                       r.stall_lds, r.stall_lds_direct, r.stall_scalar, r.stall_vmem_tex,
                       r.stall_flat, r.stall_exp, r.stall_misc, r.stall_brmsg, r.dual_issue_valu);
        if (r.has_memory_counter)
            out.fields(r.memory_load_count, r.memory_store_count, r.memory_bvh_count,
                       r.memory_sample_count, r.memory_ds_count, r.memory_km_count);
    }
    template<class Snapshot>
    std::string encode(const Snapshot& s, const std::string& producer, const std::string& job,
                       uint64_t pid, size_t chunk, size_t chunks, size_t limit, size_t count) const {
        Bytes out;
        out.fields(pid, s.start_ns, s.end_ns, s.sequence, chunk, chunks, limit, count);
        out.text(producer);
        out.text(job);
        out.fields(names.size(), blocks.size());
        for (const auto& name : names) out.text(name);
        for (const auto& b : blocks) {
            out.fields(b.type, b.mask, b.count, b.rows.data.size()/b.count);
            out.data += b.rows.data;
        }
        return wrap(out.data);
    }
};

template<class Publisher, class Snapshot, class Append>
bool publish(Publisher& publisher, const std::string& tag, const std::string& producer,
             const std::string& job, uint64_t pid, size_t limit, const Snapshot& s, Append append) {
    const auto size = s.records.size();
    if (!size || publisher.discard_records(tag, size)) return true;
    if (!limit) return false;
    const size_t chunks = 1 + (size-1)/limit;
    for (size_t chunk = 0; chunk < chunks; ++chunk) {
        const auto started = TimingClock::now();
        const size_t begin = chunk * limit;
        const size_t count = std::min(limit, size-begin);
        Batch batch;
        for (size_t i = 0; i < count; ++i) append(batch, s.records[begin+i], i);
        auto message = batch.encode(s, producer, job, pid, chunk, chunks, limit, count);
        publisher.record_encoding(tag, elapsed_seconds(started), count);
        if (!publisher.publish(tag, message)) return false;
    }
    return true;
}
} // namespace rocm_ldms::wire
