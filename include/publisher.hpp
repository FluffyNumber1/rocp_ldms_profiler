#pragma once

#include "config.hpp"
#include "window.hpp"

extern "C"{
    #include <ldms/ldms.h>
}

#include <string>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <cstddef>
#include <cstdint>

namespace rocm_ldms {

std::string json_string(const std::string& text);

// The collector lists its fields once. Visit the first record for column
// names, then visit each record for values in exactly the same order.
class JsonRow {
public:
    enum class Part { Columns, Values };

    JsonRow(std::ostream& out, Part part) : out_(out), part_(part) {}

    template<class T>
    void field(const char* name, const T& value) {
        if (!first_) out_ << ',';
        first_ = false;
        if (part_ == Part::Columns) {
            out_ << '"' << name << '"';  // Fixed field names from the collector.
        } else {
            write(value);
        }
    }

private:
    // Preserve full-width IDs and timestamps in clients using JS numbers.
    void write(uint64_t value) { out_ << '"' << value << '"'; }
    void write(int64_t value) { out_ << value; }
    void write(double value) { out_ << value; }
    void write(const std::string& value) { out_ << json_string(value); }

    std::ostream& out_;
    Part part_;
    bool first_ = true;
};

inline constexpr const char* kPcMessageTag = "rocm_pc_raw";
inline constexpr const char* kDeviceMessageTag = "rocm_device_raw";
inline constexpr const char* kTraceMessageTag = "rocm_trace_raw";
class Publisher {
public:
    Publisher() = default;
    ~Publisher();
    Publisher(const Publisher&) = delete;
    Publisher& operator=(const Publisher&) = delete;

    bool initialize(const ToolConfig::Ldms& config,
                    size_t max_message_bytes);

    bool publish(const std::string& tag, const std::string& payload);

    // One JSON object per LDMS message. Each collector supplies its row fields.
    template<class Record>
    bool publish_window(const std::string& tag, const std::string& producer,
                        const std::string& job, uint64_t pid, size_t limit,
                        const WindowSnapshot<Record>& window,
                        void (*write_record)(JsonRow&, const Record&)) {
        const size_t count = window.records.size();
        if (!count) return true;
        if (!limit) return false;
        const size_t chunks = 1 + (count - 1) / limit;
        std::ostringstream names;
        JsonRow columns(names, JsonRow::Part::Columns);
        write_record(columns, window.records.front());
        const std::string column_names = names.str();

        for (size_t chunk = 0; chunk < chunks; ++chunk) {
            std::ostringstream out;
            out.imbue(std::locale::classic());
            out << std::setprecision(std::numeric_limits<double>::max_digits10)
                << "{\"schema\":" << json_string(tag + "_window")
                << ",\"producer\":" << json_string(producer)
                << ",\"job_id\":" << json_string(job)
                << ",\"pid\":" << pid
                << ",\"window_start_ns\":" << window.start_ns
                << ",\"window_end_ns\":" << window.end_ns
                << ",\"window_sequence\":" << window.sequence
                << ",\"chunk_index\":" << chunk
                << ",\"chunk_count\":" << chunks
                << ",\"records_max_len\":" << limit
                << ",\"columns\":[" << column_names << ']'
                << ",\"records\":[";

            const size_t begin = chunk * limit;
            const size_t end = begin + std::min(limit, count - begin);
            for (size_t i = begin; i < end; ++i) {
                if (i != begin) out << ',';
                out << '[';
                JsonRow row(out, JsonRow::Part::Values);
                write_record(row, window.records[i]);
                out << ']';
            }
            out << "]}";
            if (!publish(tag, out.str())) return false;
        }
        return true;
    }

    bool finish(std::chrono::milliseconds timeout = std::chrono::minutes{5});

private:
    struct Connection;
    static void transport_event(ldms_t, ldms_xprt_event_t, void*);
    bool connect();
    bool close(std::chrono::milliseconds timeout = std::chrono::minutes{5});

    ldms_t transport_ = nullptr;
    Connection* connection_ = nullptr; // Owned by the LDMS transport context.
    bool finished_ = false;
    bool finish_ok_ = true;
    bool publish_failed_ = false;

    std::string xprt_{};
    std::string host_{};
    std::string port_{};
    std::string auth_{};
    size_t max_message_bytes_ = 900 * 1024;
    const uint32_t kMessagePermissions = 0444;
};
}//namespace rocm_ldms
