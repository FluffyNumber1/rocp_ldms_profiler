#pragma once

#include "config.hpp"
#include "timing.hpp"

extern "C"{
    #include <ldms/ldms.h>
}

#include <string>
#include <chrono>
#include <array>
#include <cstddef>
#include <cstdint>

/*
 * Shared LDMS Message Service publisher.
 *
 * Owns one LDMS transport connection. Collection services provide a
 * message tag and encoded payload for LDMS.
 */


namespace rocm_ldms{
    inline constexpr const char* kPcMessageTag = "rocm_pc_raw";
    inline constexpr const char* kDeviceMessageTag = "rocm_device_raw";
    inline constexpr const char* kTraceMessageTag = "rocm_trace_raw";
   class Publisher
    {
    public:
        Publisher() = default;
        ~Publisher();
        Publisher(const Publisher&) = delete;
        Publisher& operator=(const Publisher&) = delete;

        bool initialize(const ToolConfig::Ldms& config,
                        size_t max_message_bytes, ToolConfig::OutputMode output_mode);

        bool publish(const std::string& tag, const std::string& payload);
        // Discard a rotated window before building any messages.
        bool discard_records(const std::string& tag, size_t records);

        // Encoding ends after the complete string is materialized, before send.
        void record_encoding(const std::string& tag, double seconds, size_t records);
        // Switch phases only after the periodic publication thread is joined.
        void begin_shutdown_timing() { timing_phase_ = 1; }
        // Call once after final publication/finish; no per-message logging.
        void report_timings() const;

        // Call after the last publication. Wait for peer quota returns before
        // closing. Transport receipts do not guarantee storage by the writer.
        // Public calls are serialized by the tool's timer/shutdown ordering.
        bool finish(std::chrono::milliseconds timeout = std::chrono::minutes{5});

    private:
        struct Connection;
        static void transport_event(ldms_t, ldms_xprt_event_t, void*);
        bool connect();
        bool close(std::chrono::milliseconds timeout = std::chrono::minutes{5});

        struct MessageTimings {
            TimingTotal encoding, publish_call;
            uint64_t encoded_records = 0;
            uint64_t discarded_records = 0;
            uint64_t attempted = 0, accepted = 0, failed = 0;
            uint64_t attempted_bytes = 0, accepted_bytes = 0, failed_bytes = 0;
        };
        struct ConnectionTimings {
            TimingTotal connect, receipt_wait, transport_close, finish;
        };
        MessageTimings& message_timings(const std::string& tag);
        // PC/device/trace/other, each split into running and shutdown phases.
        std::array<std::array<MessageTimings, 2>, 4> message_timings_{};
        std::array<ConnectionTimings, 2> connection_timings_{};
        size_t timing_phase_ = 0;

        ldms_t transport_ = nullptr;
        Connection* connection_ = nullptr; // Owned by the LDMS transport context.
        bool finished_ = false;
        bool finish_ok_ = true;
        bool publish_failed_ = false;

        std::string xprt_{};
        std::string host_{};
        std::string port_{};
        std::string auth_{};
        ToolConfig::OutputMode output_mode_ = ToolConfig::OutputMode::Publish;
        size_t max_message_bytes_ = 900 * 1024;
        const uint32_t kMessagePermissions = 0444; //Means the owner, group, and others can all read the published messgae. Permission bits to decide policy.
    };
}//namespace rocm_ldms
