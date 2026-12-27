#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>

namespace rocm_ldms {

// A monotonic clock measures elapsed time without changes to the system clock.
using TimingClock = std::chrono::steady_clock;
inline double elapsed_seconds(TimingClock::time_point begin) {
    return std::chrono::duration<double>(TimingClock::now() - begin).count();
}

// Accumulate in memory; print once at shutdown, never once per record/message.
// The owning component must serialize add()/print() when used by several threads.
struct TimingTotal {
    uint64_t calls = 0;
    double seconds = 0;
    double max_seconds = 0;

    void add(double elapsed) {
        ++calls;
        seconds += elapsed;
        if (elapsed > max_seconds) max_seconds = elapsed;
    }

    void print(const char* name) const {
        // Keep units in the keys. One fprintf keeps each summary block together.
        std::fprintf(stderr,
            "TIMING %s_total_s=%.9f\nTIMING %s_calls=%llu\nTIMING %s_max_s=%.9f\n",
            name, seconds, name, static_cast<unsigned long long>(calls), name, max_seconds);
    }
};

} // namespace rocm_ldms
