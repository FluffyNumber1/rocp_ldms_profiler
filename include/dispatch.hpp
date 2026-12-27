#pragma once

#include "config.hpp"
#include <memory>

namespace rocm_ldms {
class DeviceSampler;

// Dispatch results share the existing long-format counter export pipeline.
class DispatchSampler {
public:
  DispatchSampler();
  ~DispatchSampler();
  DispatchSampler(const DispatchSampler&) = delete;
  DispatchSampler& operator=(const DispatchSampler&) = delete;
  static bool replay_supported();
  bool configure(const ToolConfig::Dispatch&, DeviceSampler&);
  bool start();
  void shutdown();
private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};
} // namespace rocm_ldms
