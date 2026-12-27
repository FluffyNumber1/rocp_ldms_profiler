#pragma once
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rocm_ldms {
// Small versioned protocol, independent of both LDMS and ROCprofiler.
// Wire tokens never contain whitespace; no remote code or file paths accepted.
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
  uint64_t sequence = 0, group = 0, interval_ms = 100;
  static ControlRequest parse(const std::string& wire) {
    if (wire.size() > 1024) throw std::invalid_argument("oversize");
    std::istringstream in(wire);
    std::vector<std::string> t;
    for (std::string s; in >> s;) t.push_back(s);
    if (t.size() < 3 || t[0] != "v2") throw std::invalid_argument("protocol");
    for (size_t i = 0; i < t.size(); ++i) {
      // The counters command has one comma-separated name list, validated below.
      if (t.size() == 7 && t[2] == "counters" && i == 5) continue;
      if (!control_token(t[i])) throw std::invalid_argument("token");
    }
    ControlRequest r;
    r.sequence = control_number(t[1]);
    r.operation = t[2];
    if (r.operation == "status" && t.size() == 3) return r;
    if (r.sequence == 0) throw std::invalid_argument("sequence_must_be_positive");
    if (r.operation != "pause" && r.operation != "select" &&
        r.operation != "resume" && r.operation != "counters")
      throw std::invalid_argument("operation");
    if (t.size() != (r.operation == "pause" ? 4 : 7))
      throw std::invalid_argument("arguments");
    r.policy = t[3];
    if (r.policy != "drain" && r.policy != "discard") throw std::invalid_argument("policy");
    if (r.operation == "pause") return r;
    r.mode = t[4];
    if (r.operation == "counters") {
      if (r.mode != "device" && r.mode != "device_trace")
        throw std::invalid_argument("counter_mode");
      if (t[5].empty() || t[5].back() == ',')
        throw std::invalid_argument("counter_list");
      std::istringstream names(t[5]);
      for (std::string name; std::getline(names, name, ',');) {
        if (!control_token(name)) throw std::invalid_argument("counter_name");
        for (const auto& previous : r.counters)
          if (previous == name) throw std::invalid_argument("duplicate_counter");
        r.counters.push_back(std::move(name));
      }
      if (r.counters.empty() || r.counters.size() > 64)
        throw std::invalid_argument("counter_count");
    } else {
      r.group = control_number(t[5]);
    }
    r.interval_ms = control_number(t[6]);
    if (r.mode != "device" && r.mode != "trace" && r.mode != "device_trace" &&
        r.mode != "pc" && r.mode != "pc_trace") throw std::invalid_argument("mode");
    if (r.group > 63 || r.interval_ms < 10 || r.interval_ms > 60000)
      throw std::invalid_argument("range");
    return r;
  }
  std::string wire() const {
    auto result = "v2 " + std::to_string(sequence) + " " + operation;
    if (operation == "status") return result;
    result += " " + policy;
    if (operation == "pause") return result;
    std::string selection = std::to_string(group);
    if (operation == "counters") {
      selection.clear();
      for (const auto& name : counters) {
        if (!selection.empty()) selection += ',';
        selection += name;
      }
    }
    return result + " " + mode + " " + selection + " " + std::to_string(interval_ms);
  }
};
} // namespace rocm_ldms
