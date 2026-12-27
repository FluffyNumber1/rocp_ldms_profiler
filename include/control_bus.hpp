#pragma once
#include "config.hpp"
extern "C" {
#include <ldms/ldms.h>
}
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>

namespace rocm_ldms {
// One dedicated rail and exact-tag subscription. Callback state outlives the
// owning object until LDMS reports CLIENT_CLOSE / releases its transport context.
class ControlBus {
 public:
  ~ControlBus();
  bool open(const ToolConfig::Ldms&, const std::string& receive_tag);
  bool send(const std::string& tag, const std::string& payload);
  // Returns false on shutdown. An empty message means the deadline expired.
  bool wait_until(std::chrono::steady_clock::time_point deadline, std::string& message);
  void stop_waiting();
  bool healthy() const;
  void close();
 private:
  struct State {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::string> queue;
    bool connected=false, subscribed=false, stopped=false;
    int error=0;
  };
  using Ref = std::shared_ptr<State>;
  static void transport_event(ldms_t, ldms_xprt_event_t, void*);
  static int message_event(ldms_msg_event_t, void*);
  static int subscription_event(ldms_msg_event_t, void*);
  Ref state_=std::make_shared<State>();
  ldms_t rail_=nullptr;
  ldms_msg_client_t subscription_=nullptr;
};
}
