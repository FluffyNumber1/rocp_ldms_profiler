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

std::string json_string(const std::string& text) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result = "\"";
    for (unsigned char ch : text) {
        if (ch < 0x20) {
            result += "\\u00";
            result += hex[ch >> 4];
            result += hex[ch & 15];
        } else {
            if (ch == '"' || ch == '\\') result += '\\';
            result += static_cast<char>(ch);
        }
    }
    result += '"';
    return result;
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
                           size_t max_message_bytes) {
    if (transport_ && !finish()) return false;
    finished_ = false;
    finish_ok_ = true;
    publish_failed_ = false;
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
        connection_->changed.wait_for(lock, timeout, [this] {
            return connection_->acknowledged >= connection_->submitted ||
                   connection_->error || !connection_->connected;
        });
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
    ldms_xprt_close(transport);
    ldms_xprt_put(transport, "rocprof_ldms_tool");
    return confirmed;
}

bool Publisher::finish(std::chrono::milliseconds timeout) {
    if (finished_) return finish_ok_;
    finished_ = true;
    const bool drained = close(timeout);
    finish_ok_ = drained && !publish_failed_;
    return finish_ok_;
}

bool Publisher::publish(const std::string& tag, const std::string& payload) {
    const size_t payload_bytes = payload.size() + 1; // Include the transmitted NUL.
    if (finished_) return false;
    if (payload_bytes > max_message_bytes_) {
        publish_failed_ = true;
        std::cerr << "rocprof_ldms: encoded message has " << payload_bytes
                  << " bytes, exceeding configured max_message_bytes=" << max_message_bytes_
                  << "; reduce max_records_per_message\n";
        return false;
    }
    if (!transport_ && !connect()) return false;

    const int rc = ldms_msg_publish(transport_, tag.c_str(),
                                   LDMS_MSG_STRING,
                                   nullptr, kMessagePermissions,
                                   payload.c_str(), payload_bytes);
    if (rc) {
        publish_failed_ = true;
        std::cerr << "rocprof_ldms: failed to publish ROCProfiler message to tag: "
                  << tag << " (" << rc << ": " << std::strerror(rc) << ")\n";
        // Preserve acknowledgment waiting for earlier successful submissions.
        // A reconnect cannot establish receipt of messages on this connection.
        close();
        return false;
    }
    // API acceptance is not peer receipt or downstream storage completion.
    // A very fast peer may acknowledge before publish returns. Both counts
    // are checked only after publications stop, so that ordering is harmless.
    std::lock_guard<std::mutex> lock{connection_->mutex};
    ++connection_->submitted;
    return true;
}

bool Publisher::connect() {
    auto connection = std::make_unique<Connection>();
    // ldms_msg_publish requires a rail, even when using a single sock endpoint.
    // A legacy transport connects successfully but publication returns ENOTSUP.
    transport_ = ldms_xprt_rail_new(xprt_.c_str(), 1, LDMS_UNLIMITED,
                                  LDMS_UNLIMITED, auth_.c_str(), nullptr);
    if (!transport_) {
        publish_failed_ = true;
        std::cerr << "rocprof_ldms: could not create LDMS transport\n";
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
        close(std::chrono::milliseconds{0});
        return false;
    }
    return true;
}

Publisher::~Publisher() {
    finish();
}

} // namespace rocm_ldms
