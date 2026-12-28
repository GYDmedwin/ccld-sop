#pragma once

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <poll.h>
#include <pthread.h>
#include <unistd.h>

// Only for the plugin's private contexts. Never consume events from a context
// that already has an async listener. No CQ polling or changes to QP state here.
class RdmaObserver {
  int out = -1, stop[2] = {-1, -1}, rank = -1, peer = -1, count = 0;
  unsigned long long connection = 0;
  char instance[33]{};
  pthread_t worker{};
  bool started = false;
  ibv_context *contexts[4]{};
  const char *nics[4]{};

  void record(const char *event, int path, int code, unsigned qp = 0, unsigned vendor = 0,
              int port = 1) const {
    if (out < 0) return;
    using namespace std::chrono;
    auto stamp = duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
    char text[512];
    int n = snprintf(text, sizeof(text),
        "{\"event\":\"%s\",\"id\":%llu,\"rank\":%d,\"peer\":%d,\"pid\":%d,"
        "\"nic\":\"%s\",\"port\":%d,\"qp\":%u,\"code\":%d,\"vendor_err\":%u,"
        "\"instance\":\"%s\",\"observed_ns\":%lld}\n",
        event, connection, rank, peer, getpid(), path >= 0 ? nics[path] : "",
        port, qp, code, vendor, instance, (long long)stamp);
    if (n > 0 && n < int(sizeof(text))) (void)write(out, text, n);
  }

  void listen() const {
    pollfd fds[5]{};
    fds[0] = {stop[0], POLLIN, 0};
    for (int i = 0; i < count; ++i) fds[i+1] = {contexts[i]->async_fd, POLLIN, 0};
    while (true) {
      if (poll(fds, count + 1, -1) < 0) {
        if (errno == EINTR) continue;
        record("observer_gap", -1, errno);
        return;
      }
      if (fds[0].revents) return;
      for (int i = 0; i < count; ++i) {
        auto &fd = fds[i+1];
        if (!fd.revents) continue;
        ibv_async_event e{};
        if (!(fd.revents & POLLIN) || ibv_get_async_event(contexts[i], &e)) {
          if ((fd.revents & POLLIN) && (errno == EINTR || errno == EAGAIN)) continue;
          record("observer_gap", i, (fd.revents & POLLIN) ? errno : EIO);
          fd.fd = -1;
          continue;
        }
        const char *kind = nullptr;
        unsigned qp = 0;
        int port = 1;
        int code = e.event_type;
        switch (e.event_type) {
          case IBV_EVENT_DEVICE_FATAL: kind = "device_fatal"; break;
          case IBV_EVENT_CQ_ERR: kind = "cq_error"; break;
          case IBV_EVENT_QP_FATAL:
          case IBV_EVENT_QP_REQ_ERR:
          case IBV_EVENT_QP_ACCESS_ERR:
            kind = "qp_error";
            qp = e.element.qp->qp_num;
            break;
          case IBV_EVENT_PORT_ERR:
          case IBV_EVENT_PORT_ACTIVE:
            port = e.element.port_num;
            if (port == 1) kind = e.event_type == IBV_EVENT_PORT_ERR ? "port_error" : "port_active";
            break;
          default: break;
        }
        // Release the reference even for an uninteresting event, before any I/O.
        ibv_ack_async_event(&e);
        if (kind) record(kind, i, code, qp, 0, port);
      }
    }
  }

public:
  void path(int i, ibv_context *context, const char *nic) {
    contexts[i] = context;
    nics[i] = nic;
    count = i + 1;
  }

  void start(const char *root, int local, int remote, unsigned long long id) {
    const char *token = getenv("CCLD_SOP_INSTANCE");
    if (!root || !count || out >= 0 || !token || strlen(token) != 32 ||
        strspn(token, "0123456789abcdef") != 32) return;
    memcpy(instance, token, 32);
    rank = local;
    peer = remote;
    connection = id;
    char file[1024];
    int n = snprintf(file, sizeof(file), "%s/rdma-%d.jsonl", root, rank);
    if (n < 0 || n >= int(sizeof(file))) return;
    out = open(file, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (out < 0) return;
    if (pipe(stop)) { record("observer_gap", -1, errno); return; }
    for (int fd : stop) fcntl(fd, F_SETFD, FD_CLOEXEC);
    for (int i = 0; i < count; ++i) {
      int fd = contexts[i]->async_fd;
      int flags = fcntl(fd, F_GETFL);
      if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK)) {
        record("observer_gap", i, errno);
        return;
      }
    }
    int error = pthread_create(&worker, nullptr, [](void *self) -> void * {
      static_cast<RdmaObserver *>(self)->listen();
      return nullptr;
    }, this);
    if (error) record("observer_gap", -1, error);
    else started = true;
  }

  void completion(int path, const ibv_wc &wc) const {
    record("wc_error", path, wc.status, wc.qp_num, wc.vendor_err);
  }

  ~RdmaObserver() {
    if (stop[1] >= 0) close(stop[1]);
    if (started) pthread_join(worker, nullptr);
    if (stop[0] >= 0) close(stop[0]);
    if (out >= 0) close(out);
  }
};
