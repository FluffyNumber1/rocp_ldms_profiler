#include "control_bus.hpp"
#include <cerrno>

namespace rocm_ldms {
void ControlBus::transport_event(ldms_t, ldms_xprt_event_t ev, void* arg) {
  auto s=*static_cast<Ref*>(arg);
  std::lock_guard<std::mutex> lock(s->mutex);
  if (ev->type == LDMS_XPRT_EVENT_CONNECTED) s->connected=true;
  if (ev->type == LDMS_XPRT_EVENT_ERROR || ev->type == LDMS_XPRT_EVENT_REJECTED ||
      ev->type == LDMS_XPRT_EVENT_DISCONNECTED) {
    s->connected=false; s->error=ECONNRESET;
  }
  s->cv.notify_all();
}
int ControlBus::subscription_event(ldms_msg_event_t ev, void* arg) {
  std::unique_ptr<Ref> ref(static_cast<Ref*>(arg));
  auto s=*ref;
  std::lock_guard<std::mutex> lock(s->mutex);
  s->error=ev->status.status;
  s->subscribed=!s->error;
  s->cv.notify_all();
  return 0;
}
int ControlBus::message_event(ldms_msg_event_t ev, void* arg) {
  auto* ref=static_cast<Ref*>(arg);
  auto s=*ref;
  if (ev->type == LDMS_MSG_EVENT_CLIENT_CLOSE) { delete ref; return 0; }
  if (ev->type != LDMS_MSG_EVENT_RECV) return 0;
  // Transport authentication and message permissions are handled by LDMS.
  // This receiver does not impose a separate publisher-UID or role policy.
  // Bound memory even for malformed/flooded input. Timeout is not an ACK.
  if (ev->recv.data_len < 2 || ev->recv.data_len > 4096) return EMSGSIZE;
  const auto n=ev->recv.data_len;
  if (ev->recv.data[n-1] != '\0') return EINVAL;
  std::lock_guard<std::mutex> lock(s->mutex);
  if (s->stopped) return ECANCELED;
  if (s->queue.size() >= 64) return EAGAIN;
  s->queue.emplace_back(ev->recv.data, n-1);
  s->cv.notify_all();
  return 0;
}
bool ControlBus::open(const ToolConfig::Ldms& cfg, const std::string& tag) {
  if (rail_ || subscription_) return false;
  auto* local=new Ref(state_);
  subscription_=ldms_msg_subscribe(tag.c_str(),0,message_event,local,"rocprof-control");
  if (!subscription_) { delete local; return false; }
  rail_=ldms_xprt_rail_new(cfg.xprt.c_str(),1,LDMS_UNLIMITED,LDMS_UNLIMITED,cfg.auth.c_str(),nullptr);
  if (!rail_) { close(); return false; }
  auto* transport=new Ref(state_);
  ldms_xprt_ctxt_set(rail_,transport,[](void* p){delete static_cast<Ref*>(p);});
  if (ldms_xprt_connect_by_name(rail_,cfg.host.c_str(),cfg.port.c_str(),transport_event,transport)) {
    close(); return false;
  }
  {
    std::unique_lock<std::mutex> lock(state_->mutex);
    state_->cv.wait_for(lock,std::chrono::seconds(10),[&]{return state_->connected || state_->error;});
    if (!state_->connected || state_->error) { lock.unlock(); close(); return false; }
  }
  auto* remote=new Ref(state_);
  if (ldms_msg_remote_subscribe(rail_,tag.c_str(),0,subscription_event,remote,LDMS_UNLIMITED)) {
    delete remote; close(); return false;
  }
  std::unique_lock<std::mutex> lock(state_->mutex);
  state_->cv.wait_for(lock,std::chrono::seconds(10),[&]{return state_->subscribed || state_->error;});
  const bool ok=state_->subscribed && !state_->error;
  lock.unlock();
  if (!ok) close();
  return ok;
}
bool ControlBus::send(const std::string& tag,const std::string& payload) {
  if (!rail_ || !healthy()) return false;
  return ldms_msg_publish(rail_,tag.c_str(),LDMS_MSG_STRING,nullptr,0600,
                          payload.c_str(),payload.size()+1)==0;
}
bool ControlBus::healthy() const {
  std::lock_guard<std::mutex> lock(state_->mutex);
  return state_->connected && state_->subscribed && !state_->error && !state_->stopped;
}
bool ControlBus::wait_until(std::chrono::steady_clock::time_point deadline,
                            std::string& message) {
  std::unique_lock<std::mutex> lock(state_->mutex);
  state_->cv.wait_until(lock, deadline, [&] {
    return state_->stopped || !state_->queue.empty();
  });
  if (state_->stopped) return false;

  message.clear();
  if (!state_->queue.empty()) {
    message = std::move(state_->queue.front());
    state_->queue.pop_front();
  }
  return true;
}

void ControlBus::stop_waiting() {
  std::lock_guard<std::mutex> lock(state_->mutex);
  state_->stopped = true;
  state_->cv.notify_all();
}

void ControlBus::close() {
  stop_waiting();
  if (subscription_) { ldms_msg_client_close(subscription_); subscription_=nullptr; }
  if (rail_) { ldms_xprt_close(rail_); ldms_xprt_put(rail_,"rocprof-control"); rail_=nullptr; }
}
ControlBus::~ControlBus() { close(); }
}
