#pragma once
#include <algorithm>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rocm_ldms {
// Text commands, independent of both LDMS and ROCprofiler.
// Command tokens never contain whitespace; no remote code or file paths accepted.
inline bool control_token(const std::string& s) {
  if (s.empty() || s.size() > 128) return false;
  return s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.") == std::string::npos;
}
inline uint64_t control_number(const std::string& s) {
  if (s.empty() || s.size() > 20 || s.find_first_not_of("0123456789") != std::string::npos)
    throw std::invalid_argument("invalid_number");
  return std::stoull(s);
}
struct ControlRequest {
  std::string operation, policy, mode;
  std::vector<std::string> counters;
  uint64_t group = 0, interval_ms = 100;
  static ControlRequest parse(const std::string& message) {
    if (message.size() > 1024) throw std::invalid_argument("oversize");

    ControlRequest request;
    std::istringstream in(message);
    std::string selection, interval, extra;
    if (!(in >> request.operation)) throw std::invalid_argument("empty_command");

    if (request.operation == "status") {
      if (in >> extra) throw std::invalid_argument("arguments");
      return request;
    }

    if (request.operation != "pause" && request.operation != "select" &&
        request.operation != "resume" && request.operation != "counters")
      throw std::invalid_argument("operation");
    if (!(in >> request.policy) ||
        (request.policy != "drain" && request.policy != "discard"))
      throw std::invalid_argument("policy");
    if (request.operation == "pause") {
      if (in >> extra) throw std::invalid_argument("arguments");
      return request;
    }

    if (!(in >> request.mode >> selection >> interval) || (in >> extra))
      throw std::invalid_argument("arguments");
    request.interval_ms = control_number(interval);
    if (request.interval_ms < 10 || request.interval_ms > 60000)
      throw std::invalid_argument("range");

    if (request.operation == "counters") {
      if (request.mode != "device" && request.mode != "device_trace")
        throw std::invalid_argument("counter_mode");
      request.counters = parse_counters(selection);
    } else {
      if (request.mode != "device" && request.mode != "device_trace" &&
          request.mode != "trace" && request.mode != "pc" && request.mode != "pc_trace")
        throw std::invalid_argument("mode");
      request.group = control_number(selection);
      if (request.group > 63) throw std::invalid_argument("range");
    }
    return request;
  }

  static std::vector<std::string> parse_counters(const std::string& list) {
    if (list.empty() || list.back() == ',') throw std::invalid_argument("counter_list");
    std::istringstream input(list);
    std::vector<std::string> names;
    for (std::string name; std::getline(input, name, ',');) {
      if (!control_token(name)) throw std::invalid_argument("counter_name");
      if (names.size() == 64) throw std::invalid_argument("counter_count");
      if (std::find(names.begin(), names.end(), name) != names.end())
        throw std::invalid_argument("duplicate_counter");
      names.push_back(name);
    }
    return names;
  }
};
} // namespace rocm_ldms
