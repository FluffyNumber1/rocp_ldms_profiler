#pragma once
#include <vector>
#include <string>
#include <cstddef>


namespace rocm_ldms{
    struct ToolConfig{
        enum class OutputMode { Publish, Discard, Encode };

        struct Tool{
            bool noop = false;
            OutputMode output_mode = OutputMode::Publish;
            size_t window_ms = 1000;
            size_t max_records_per_message = 256;
            // Limit includes the encoded payload and terminating NUL.
            size_t max_message_bytes = 900 * 1024;
        } tool;
         struct Ldms
        {
            std::string host = "localhost";
            std::string port = "12411";
            std::string xprt = "sock";
            std::string auth = "none";
        } ldms;

        struct Pc
        {
            enum class Method { Stochastic, HostTrap };
            bool enabled = false;
            Method method = Method::Stochastic;
            size_t interval_cycles = 1u << 20;
            size_t interval_us = 100000; // Host-trap only: 100 ms by default.
        } pc;

        struct Device
        {
            std::string agents = "all"; // GPU ordinals in SDK enumeration, not HIP remapped indices
            bool flush_on_window = false;
            bool enabled = false;
            size_t interval_ms = 50;
            std::vector<std::string> counters{};
            // Additional precreated profiles; group zero is counters above.
            std::vector<std::vector<std::string>> counter_groups{};
        } device;

        struct Dispatch
        {
            bool enabled = false;
            std::string method = "single"; // single, kernel_replay
            std::string agents = "all"; // SDK GPU ordinals
            std::vector<std::vector<std::string>> counter_groups{};
            std::string kernel_include = ".*"; // regex search on SDK symbol name
            std::string kernel_exclude{};
            size_t first_dispatch = 1; // matched occurrences, per GPU, 1-based
            size_t every_n = 1;
            size_t max_dispatches = 100; // per GPU; zero explicitly means unlimited
        } dispatch;

        struct Trace
        {
            bool enabled = false;
            bool flush_on_window = false;
            bool batched_callbacks = false;
            bool hip_runtime = true;
            bool kernel_dispatch = true;
            bool memory_copy = true;
            bool memory_allocation = true;
            bool scratch_memory = true;
            bool runtime_initialization = true;
            bool correlation_retirement = true;
        } trace;
    };
    ToolConfig load_config(const std::string& path);
} //namespace rocm_ldms
