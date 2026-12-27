#include "publisher.hpp"

#include <cerrno>
#include <cstring>
#include <condition_variable>
#include <iostream>
#include <memory>
#include <mutex>

namespace rocm_ldms {

struct Publisher::Connection {
    std::mutex mutex;
    std::condition_variable changed;
    bool connected = false;
    int error = 0;
    size_t submitted = 0;
    size_t acknowledged = 0;
};

Publisher::MessageTimings& Publisher::message_timings(const std::string& tag) {
    const size_t stream = tag == kPcMessageTag ? 0 : tag == kDeviceMessageTag ? 1 :
                          tag == kTraceMessageTag ? 2 : 3;
    return message_timings_[stream][timing_phase_];
}

void Publisher::record_encoding(const std::string& tag, double seconds, size_t records) {
    auto& timings = message_timings(tag);
    timings.encoding.add(seconds);
    timings.encoded_records += records;
}

bool Publisher::discard_records(const std::string& tag, size_t records) {
    if (output_mode_ != ToolConfig::OutputMode::Discard) return false;
    message_timings(tag).discarded_records += records;
    return true;
}

void Publisher::report_timings() const {
    const char* streams[] = {"pc", "device", "trace", "other"};
    const char* phases[] = {"running", "shutdown"};
    for (size_t stream = 0; stream < message_timings_.size(); ++stream) {
        for (size_t phase = 0; phase < 2; ++phase) {
            const auto& timings = message_timings_[stream][phase];
            if (!timings.encoding.calls && !timings.attempted && !timings.discarded_records) continue;
            const std::string prefix = std::string(streams[stream]) + '_' + phases[phase];
            if (timings.encoding.calls) timings.encoding.print((prefix + "_encoding").c_str());
            if (timings.publish_call.calls) timings.publish_call.print((prefix + "_publish_call").c_str());
            std::cerr << "TIMING " << prefix << "_encoded_records=" << timings.encoded_records << '\n'
                      << "TIMING " << prefix << "_discarded_records=" << timings.discarded_records << '\n'
                      << "TIMING " << prefix << "_messages_attempted=" << timings.attempted << '\n'
                      << "TIMING " << prefix << "_messages_accepted=" << timings.accepted << '\n'
                      << "TIMING " << prefix << "_messages_failed=" << timings.failed << '\n'
                      << "TIMING " << prefix << "_payload_bytes_attempted=" << timings.attempted_bytes << '\n'
                      << "TIMING " << prefix << "_payload_bytes_accepted=" << timings.accepted_bytes << '\n'
                      << "TIMING " << prefix << "_payload_bytes_failed=" << timings.failed_bytes << '\n';
        }
    }
    for (size_t phase = 0; phase < 2; ++phase) {
        const auto& timings = connection_timings_[phase];
        const std::string prefix = std::string("publisher_") + phases[phase];
        if (timings.connect.calls) timings.connect.print((prefix + "_connect").c_str());
        if (timings.receipt_wait.calls) timings.receipt_wait.print((prefix + "_receipt_wait").c_str());
        if (timings.transport_close.calls) timings.transport_close.print((prefix + "_transport_close").c_str());
        if (timings.finish.calls) timings.finish.print((prefix + "_finish").c_str());
    }
}

void Publisher::transport_event(ldms_t, ldms_xprt_event_t event, void* argument) {
    auto& connection = *static_cast<Connection*>(argument);
    std::lock_guard<std::mutex> lock{connection.mutex};
    switch (event->type) {
    case LDMS_XPRT_EVENT_CONNECTED:
        connection.connected = true;
        break;
    case LDMS_XPRT_EVENT_REJECTED:
    case LDMS_XPRT_EVENT_ERROR:
        connection.error = ECONNREFUSED;
        connection.connected = false;
        break;
    case LDMS_XPRT_EVENT_DISCONNECTED:
        connection.error = ECONNRESET;
        connection.connected = false;
        break;
    case LDMS_XPRT_EVENT_SEND_QUOTA_DEPOSITED:
        // LDMS 4.5.2 returns quota when the peer releases a complete message.
        // This dedicated connection sends only our messages. Quota groups
        // or reconfiguration could combine deposits and change accounting.
        // quota.quota is the CURRENT quota, not bytes in this acknowledgment.
        ++connection.acknowledged;
        if (event->quota.rc)
            connection.error = event->quota.rc;
        break;
    default:
        // SEND_COMPLETE is local send completion, not peer receipt.
        return;
    }
    connection.changed.notify_all();
}

bool Publisher::initialize(const ToolConfig::Ldms& config,
                           size_t max_message_bytes, ToolConfig::OutputMode output_mode) {
    if (transport_ && !finish()) return false;
    finished_ = false;
    finish_ok_ = true;
    publish_failed_ = false;
    output_mode_ = output_mode;
    if (output_mode_ != ToolConfig::OutputMode::Publish) return true;
    max_message_bytes_ = max_message_bytes;
    xprt_ = config.xprt;
    host_ = config.host;
    port_ = config.port;
    auth_ = config.auth;
    return connect();
}

bool Publisher::close(std::chrono::milliseconds timeout) {
    if (!transport_) return true;
    size_t submitted, acknowledged;
    int error;
    bool confirmed;
    {
        std::unique_lock<std::mutex> lock{connection_->mutex};
        // Report a receipt wait only when there really are outstanding messages
        // on a healthy connection; an empty/error predicate returns immediately.
        const bool waiting = connection_->submitted > connection_->acknowledged &&
                             !connection_->error && connection_->connected;
        const auto wait_started = TimingClock::now();
        connection_->changed.wait_for(lock, timeout, [this] {
            return connection_->acknowledged >= connection_->submitted ||
                   connection_->error || !connection_->connected;
        });
        if (waiting) connection_timings_[timing_phase_].receipt_wait.add(elapsed_seconds(wait_started));
        submitted = connection_->submitted;
        acknowledged = connection_->acknowledged;
        error = connection_->error;
        confirmed = submitted == acknowledged && !error;
    }
    if (confirmed) {
        std::clog << "rocprof_ldms: LDMS peer acknowledged " << acknowledged
                  << '/' << submitted << " messages (transport receipt only)\n";
    } else {
        std::cerr << "rocprof_ldms: failed to confirm LDMS delivery: acknowledged "
                  << acknowledged << '/' << submitted << " messages; "
                  << (error ? "transport/peer error=" : "acknowledgment timeout or count mismatch; error=")
                  << error << '\n';
    }
    // Do not hold the callback mutex across LDMS calls. The transport owns
    // Connection until its final reference is released, including late events.
    auto transport = transport_;
    transport_ = nullptr;
    connection_ = nullptr;
    const auto close_started = TimingClock::now();
    ldms_xprt_close(transport);
    ldms_xprt_put(transport, "rocprof_ldms_tool");
    connection_timings_[timing_phase_].transport_close.add(elapsed_seconds(close_started));
    return confirmed;
}

bool Publisher::finish(std::chrono::milliseconds timeout) {
    if (finished_) return finish_ok_;
    const auto finish_started = TimingClock::now();
    finished_ = true;
    const bool drained = close(timeout);
    finish_ok_ = drained && !publish_failed_;
    // Inclusive total: it overlaps receipt_wait and transport_close above.
    connection_timings_[timing_phase_].finish.add(elapsed_seconds(finish_started));
    return finish_ok_;
}

bool Publisher::publish(const std::string& tag, const std::string& payload) {
    if (output_mode_ != ToolConfig::OutputMode::Publish) return true;
    auto& timings = message_timings(tag);
    const size_t payload_bytes = payload.size() + 1; // Include the transmitted NUL.
    ++timings.attempted;
    timings.attempted_bytes += payload_bytes;
    const auto failed = [&]() {
        ++timings.failed;
        timings.failed_bytes += payload_bytes;
        return false;
    };
    if (finished_) return failed();
    if (payload_bytes > max_message_bytes_) {
        publish_failed_ = true;
        std::cerr << "rocprof_ldms: encoded message has " << payload_bytes
                  << " bytes, exceeding configured max_message_bytes=" << max_message_bytes_
                  << "; reduce max_records_per_message\n";
        return failed();
    }
    if (!transport_ && !connect()) return failed();

    const auto publish_started = TimingClock::now();
    const int rc = ldms_msg_publish(transport_, tag.c_str(),
                                   LDMS_MSG_STRING,
                                   nullptr, kMessagePermissions,
                                   payload.c_str(), payload_bytes);
    timings.publish_call.add(elapsed_seconds(publish_started));
    if (rc) {
        publish_failed_ = true;
        std::cerr << "rocprof_ldms: failed to publish ROCProfiler message to tag: "
                  << tag << " (" << rc << ": " << std::strerror(rc) << ")\n";
        // Preserve acknowledgment waiting for earlier successful submissions.
        // A reconnect cannot establish receipt of messages on this connection.
        close();
        return failed();
    }
    // API acceptance is not peer receipt or downstream storage completion.
    ++timings.accepted;
    timings.accepted_bytes += payload_bytes;
    // A very fast peer may acknowledge before publish returns. Both counts
    // are checked only after publications stop, so that ordering is harmless.
    std::lock_guard<std::mutex> lock{connection_->mutex};
    ++connection_->submitted;
    return true;
}

bool Publisher::connect() {
    const auto connect_started = TimingClock::now();
    auto connection = std::make_unique<Connection>();
    // ldms_msg_publish requires a rail, even when using a single sock endpoint.
    // A legacy transport connects successfully but publication returns ENOTSUP.
    transport_ = ldms_xprt_rail_new(xprt_.c_str(), 1, LDMS_UNLIMITED,
                                  LDMS_UNLIMITED, auth_.c_str(), nullptr);
    if (!transport_) {
        publish_failed_ = true;
        std::cerr << "rocprof_ldms: could not create LDMS transport\n";
        connection_timings_[timing_phase_].connect.add(elapsed_seconds(connect_started));
        return false;
    }
    connection_ = connection.release();
    ldms_xprt_ctxt_set(transport_, connection_, [](void* value) {
        delete static_cast<Connection*>(value);
    });
    int rc = ldms_xprt_connect_by_name(transport_, host_.c_str(), port_.c_str(),
                                       transport_event, connection_);
    if (!rc) {
        std::unique_lock<std::mutex> lock{connection_->mutex};
        const bool ready = connection_->changed.wait_for(lock, std::chrono::seconds{10}, [this] {
            return connection_->connected || connection_->error;
        });
        rc = ready ? connection_->error : ETIMEDOUT;
    }
    if (rc) {
        publish_failed_ = true;
        std::cerr << "rocprof_ldms: could not connect to LDMS at " << host_ << ':'
                  << port_ << " (" << rc << ")\n";
        connection_timings_[timing_phase_].connect.add(elapsed_seconds(connect_started));
        close(std::chrono::milliseconds{0});
        return false;
    }
    connection_timings_[timing_phase_].connect.add(elapsed_seconds(connect_started));
    return true;
}

Publisher::~Publisher() {
    finish();
}

} // namespace rocm_ldms
