// RCCL Net v8 specialized for a cross-host DP pair per rank. Each card has an active primary.
#include "nccl_net.h"
#include "rdma_observer.h"
#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <memory>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <poll.h>
#include <pthread.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {
using u64 = uint64_t;
using Clock = std::chrono::steady_clock;
static u64 now() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
      .count();
}
static int setting(const char *key, int def = -1) {
  auto value = std::getenv(key);
  return value ? std::atoi(value) : def;
}
static int rank = -1;
static std::atomic<int> arm{0};
static int local_rank = -1, primary = -1, alternate = -1;
static char card_names[4][16] = {"shca_0", "shca_1", "shca_2", "shca_3"};
#ifdef TEST_PRIVATE_QP
static u64 gap_ns = 0;
#endif
// The two policies share the same failover boundary and the same completion order.
// Entry zero is the original QP. Entry one is always used for the first replay.
static int path_count = 2;
static bool distribute = false;
// The old automatic failover is an explicit control arm of the private test.
// A normal plugin never initiates a replay or follows an unsolicited peer CTS.
static bool legacy_reroute = false;
// Boundary tests keep the first HCA. In-flight replay rotates both endpoints.
#ifdef JOB_INFLIGHT
static constexpr bool flight = true;
#else
static constexpr bool flight = false;
#endif
static int hca(int path) { return !flight && rank < 8 ? primary : (primary + path) % 4; }
static bool hot = true;
static std::atomic<unsigned> serial{0};
static int logfile = -1;
constexpr int LIMIT = 4 << 20;
struct Handle {
  uint16_t port[1];
  uint32_t ip;
  int dest;
  u64 id;
};
static_assert(sizeof(Handle) <= NCCL_NET_HANDLE_MAXSIZE);
#ifdef htobe17
static auto to_lid(uint32_t x) { return u32_to_17(x); }
static uint32_t from_lid(u17 x) { return u17_to_32(x); }
#else
static uint16_t to_lid(uint32_t x) { return uint16_t(x); }
static uint32_t from_lid(uint16_t x) { return x; }
#endif
struct Endpoint {
  u64 addr;
  uint32_t key, qpn;
  uint32_t lid;
  uint16_t mtu;
  u64 marker;
  uint32_t markKey;
};
struct Hello {
  u64 id;
  int from, to;
  int paths, fanout, legacy, inflight;
  Endpoint ep[4];
};

#include "native_abi.h"
struct Path {
  ibv_context *ctx = nullptr;
  ibv_pd *pd = nullptr;
  ibv_cq *cq = nullptr;
  ibv_qp *qp = nullptr;
  ibv_mr *mr = nullptr;
  std::unique_ptr<ncclIbSendComm> tx;
  std::unique_ptr<ncclIbRecvComm> rx;
  struct Mark {
    u64 seq;
  } marker{};
  ibv_mr *markMr = nullptr;
  ~Path() {
    if (qp)
      ibv_destroy_qp(qp);
    if (mr)
      ibv_dereg_mr(mr);
    if (markMr)
      ibv_dereg_mr(markMr);
    if (cq)
      ibv_destroy_cq(cq);
    if (pd)
      ibv_dealloc_pd(pd);
    if (ctx)
      ibv_close_device(ctx);
  }
  bool open_device(int i, Endpoint &ep, bool sender) {
    int count = 0;
    auto devs = ibv_get_device_list(&count);
    if (!devs)
      return false;
    for (int k = 0; k < count; k++)
      if (!strcmp(ibv_get_device_name(devs[k]), card_names[hca(i)])) {
        ctx = ibv_open_device(devs[k]);
        break;
      }
    ibv_free_device_list(devs);
    ibv_port_attr port{};
    if (!ctx || ibv_query_port(ctx, 1, &port) || port.state != IBV_PORT_ACTIVE ||
        !from_lid(port.lid) || port.link_layer != IBV_LINK_LAYER_INFINIBAND)
      return false;
    pd = ibv_alloc_pd(ctx);

    cq = ibv_create_cq(ctx, 2 * MAX_REQUESTS + 64, nullptr, nullptr, 0);
    if (!pd || !cq)
      return false;
    if (sender) {
      tx = std::make_unique<ncclIbSendComm>();
      mr = ibv_reg_mr(pd, tx->fifo, sizeof(tx->fifo),
                      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    } else {
      rx = std::make_unique<ncclIbRecvComm>();
      mr = ibv_reg_mr(pd, rx->remFifo.elems, sizeof(rx->remFifo.elems), 0);
    }
    if (!mr)
      return false;
#ifdef TEST_PRIVATE_QP
    markMr =
        ibv_reg_mr(pd, &marker, sizeof marker, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!markMr)
      return false;
#endif
    ibv_qp_init_attr init{};
    init.send_cq = cq;
    init.recv_cq = cq;
    init.qp_type = IBV_QPT_RC;
    init.cap.max_send_wr = init.cap.max_recv_wr = MAX_REQUESTS + 16;
    init.cap.max_send_sge = 2;
    init.cap.max_recv_sge = 1;
    qp = ibv_create_qp(pd, &init);
    if (!qp)
      return false;
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_INIT;
    a.port_num = 1;
    a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
      return false;

    ep = {sender ? (u64)tx->fifo : 0, sender ? mr->rkey : 0,     qp->qp_num,
          from_lid(port.lid),         (uint16_t)port.active_mtu, (u64)&marker,
          markMr ? markMr->rkey : 0};
    auto &base = sender ? tx->base : rx->base;
    base.isSend = sender;
    base.ndevs = base.nqps = base.nRemDevs = 1;
    base.qps[0].qp = qp;
    auto &dev = sender ? tx->devs[0].base : rx->devs[0].base;
    dev.pd = pd;
    dev.cq = cq;
    dev.ibDevN = hca(i);
    dev.gidInfo.link_layer = IBV_LINK_LAYER_INFINIBAND;
    if (sender)
      tx->ar = 1;
    else
      rx->devs[0].fifoSge.lkey = mr->lkey;
    return true;
  }
  bool ready(const Endpoint &local, const Endpoint &remote) {
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = (ibv_mtu)std::min(local.mtu, remote.mtu);
    a.dest_qp_num = remote.qpn;
    a.ah_attr.dlid = to_lid(remote.lid);
    a.ah_attr.port_num = 1;
    a.min_rnr_timer = 12;
    if (ibv_modify_qp(qp, &a,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
      return false;
    a = {};
    a.qp_state = IBV_QPS_RTS;
    a.timeout = 16;
    a.retry_cnt = 6;
    a.rnr_retry = 7;
    return !ibv_modify_qp(qp, &a,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                              IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
  }
  bool stop() {
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_ERR;
    if (ibv_modify_qp(qp, &a, IBV_QP_STATE))
      return false;
    ibv_qp_init_attr init{};
    return !ibv_query_qp(qp, &a, IBV_QP_STATE, &init) && a.qp_state == IBV_QPS_ERR;
  }
};
struct Source {
  uintptr_t base = 0;
  size_t len = 0;
  ncclIbMrHandle mr[4]{};
  ~Source() {
    for (auto &h : mr)
      if (h.mrs[0])
        ibv_dereg_mr(h.mrs[0]);
  }
};
struct Channel;
struct Work {
  Channel *c = nullptr;
  Source *src = nullptr;
  void *data = nullptr, *req = nullptr;
  int cap = 0, tag = 0;
  u64 seq = 0;
  int path = 0;
};
#ifdef JOB_INFLIGHT
#include "receiver.h"
#endif
struct Channel {
#ifdef JOB_INFLIGHT
  std::unique_ptr<ReceiverTrace> receiver;
#endif
  int fd[1] = {-1}, peer = -1, lane = 0, peak = 0, status = 0;
  Handle handle{};
  char request[33]{};
  Hello mine{}, other{};
  size_t sent = 0, got = 0;
  Path path[4];
  RdmaObserver observer;  // Joined before Path releases its verbs objects.
  bool sender = false, online = false, stalled = false;
  Work ring[NCCL_NET_MAX_REQUESTS]{};
#ifdef TEST_PRIVATE_QP
  u64 eligible = 0;
#endif
  u64 posted = 0, done = 0, switched = 0, restart = 0, cq_time = 0, received[2] = {};
  u64 hca_bytes[4] = {};
  // A single logical sequence drives both endpoints, independently of the
  // receive capacity and local clock. Do not share FIFO indices across QPs.
  int route(u64 seq) const {
    if (!switched) return 0;
    if (!distribute || seq == switched) return 1;
    return 1 + int((seq - switched + local_rank/4) % (path_count - 1));
  }
  Work *at(u64 index) { return ring + index % NCCL_NET_MAX_REQUESTS; }
  ~Channel() {
    if (fd[0] >= 0)
      close(fd[0]);
  }
};
// This workload has exactly one transport channel per direction and process.
static std::atomic<Channel*> active[2]{};
struct Listener {
  int fd[1] = {-1};
  Channel *pending = new Channel;
  ~Listener() {
    delete pending;
    if (fd[0] >= 0)
      close(fd[0]);
  }
};
static int accept_private(int fd) {
  sockaddr_in a{};
  socklen_t len = sizeof(a);
  int s = ::accept(fd, (sockaddr *)&a, &len);
  if (s >= 0 &&
      (!getenv("RDMA_PEER_IP") || inet_addr(getenv("RDMA_PEER_IP")) != a.sin_addr.s_addr)) {
    close(s);
    errno = EAGAIN;
    return -1;
  }
  return s;
}
void note(Channel *c, const char *name, Work *w, int bytes = -1, int lane = -1, u64 timestamp = 0) {
  if (logfile < 0)
    return;
  char s[1400];
  if (lane < 0)
    lane = c->lane;
  char endpoint[128]{};
  if (!strcmp(name, "rx_cq_error") || !strcmp(name, "failed") ||
      !strcmp(name, "qp_readback") || !strcmp(name, "boundary_switch")) {
    const int path = lane && w ? w->path : 0;
    snprintf(endpoint, sizeof(endpoint), ",\"nic\":\"%s\",\"port\":1", card_names[hca(path)]);
  }
  if (c->request[0]) {
    auto offset = strlen(endpoint);
    snprintf(endpoint+offset, sizeof(endpoint)-offset, ",\"request\":\"%s\"", c->request);
  }
  int n = snprintf(
      s, sizeof s,
      R"({"mono":%llu,"event":"%s","id":%llu,"seq":%llu,"rank":%d,"peer":%d,"pid":%d,"tx":%d,"lane":%d,"part":%d,"bytes":%d,"tag":%d,"status":%d,"primary_bytes":%llu,"backup_bytes":%llu,"primary_lid":%u,"backup_lid":%u,"posted":%llu,"completed":%llu,"peak":%d,"primary":%d,"alternate":%d,"paths":%d,"lids":[%u,%u,%u,%u],"hca_bytes":[%llu,%llu,%llu,%llu],"hca":%d%s})"
      "\n",
      (unsigned long long)(timestamp ? timestamp : now()), name, (unsigned long long)c->handle.id,
      (unsigned long long)(w ? w->seq : c->done), rank, c->peer, getpid(), c->sender, lane,
      c->cq_time ? 1 : 0, bytes, w ? w->tag : 0, c->status, (unsigned long long)c->received[0],
      (unsigned long long)c->received[1], c->mine.ep[0].lid, c->mine.ep[1].lid,
      (unsigned long long)c->posted, (unsigned long long)c->done, c->peak, primary, alternate, path_count,
      c->mine.ep[0].lid, c->mine.ep[1].lid, c->mine.ep[2].lid, c->mine.ep[3].lid,
      (unsigned long long)c->hca_bytes[0], (unsigned long long)c->hca_bytes[1],
      (unsigned long long)c->hca_bytes[2], (unsigned long long)c->hca_bytes[3],
      w ? hca(lane == 0 ? 0 : c->route(w->seq)) : -1, endpoint);
  if (n > 0 && n < int(sizeof s))
    (void)write(logfile, s, n);
}
ncclResult_t init(ncclDebugLogger_t) {
  rank = setting("RANK");
  local_rank = setting("LOCAL_RANK");
  if (rank < 0 || rank >= 16 || setting("WORLD_SIZE") != 16 || local_rank != rank%8)
    return ncclInvalidUsage;
  primary = local_rank % 4;
  alternate = (primary+1)%4;
#ifdef TEST_PRIVATE_QP
  gap_ns = u64(std::clamp(setting("TEST_BACKUP_GAP_US",0),0,4000))*1000;
#ifdef TEST_LEGACY_CONTROL
  const char *legacy = getenv("CCLD_SOP_LEGACY_REROUTE");
  legacy_reroute = legacy && !strcmp(legacy, "1");
#endif
#endif
  path_count = setting("RDMA_PATHS",2);
  distribute = setting("RDMA_BALANCE",0) != 0;
  if ((path_count != 2 && path_count != 4) || (distribute && path_count != 4))
    return ncclInvalidUsage;
  hot = true;
  if (rank < 0 || !getenv("NCCL_PROTO") || strcmp(getenv("NCCL_PROTO"), "Simple") != 0)
    return ncclInvalidUsage;
  if (const char *root = getenv("DEST")) {
    char file[1024];
    snprintf(file, sizeof(file), "%s/transport-%d.jsonl", root, rank);
    if (logfile < 0)
      logfile = open(file, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (logfile < 0)
      return ncclSystemError;
  }
  return ncclSuccess;
}
ncclResult_t devices(int *n) {
  *n = 1;
  return ncclSuccess;
}
ncclResult_t props(int, ncclNetProperties_v8_t *p) {
  char *name = card_names[primary];
  char path[128];
  snprintf(path,sizeof(path),"/sys/class/infiniband/%s/device",name);
  static char *pci = realpath(path, nullptr);
  *p = {};
  p->name = name;
  p->pciPath = pci;
  p->port = 1;
  p->ptrSupport = NCCL_PTR_HOST;
  p->speed = 400000;
  p->maxComms = 65536;
  p->maxRecvs = 1;
  p->netDeviceType = NCCL_NET_DEVICE_HOST;
  return ncclSuccess;
}
static sockaddr_in addr(uint16_t port) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  if (!getenv("RDMA_LOCAL_IP") || !inet_aton(getenv("RDMA_LOCAL_IP"), &a.sin_addr))
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  a.sin_port = port;
  return a;
}
static int tune(int s) {
  if (s < 0)
    return -1;
  int on = 1;
  if (setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on)) || fcntl(s, F_SETFL, O_NONBLOCK)) {
    close(s);
    return -1;
  }
  return s;
}
ncclResult_t listen_pair(int, void *raw, void **out) {
  auto l = new Listener;
  Handle h{};
  h.dest = rank;
  h.ip = addr(0).sin_addr.s_addr;
  if (h.ip == htonl(INADDR_LOOPBACK)) {
    delete l;
    return ncclInvalidUsage;
  }
  h.id = (u64(rank) << 60) | (u64(getpid()) << 32) | ++serial;
  for (int i = 0; i < 1; ++i) {
    auto a = addr(0);
    socklen_t len = sizeof(a);
    int s = l->fd[i] = tune(socket(AF_INET, SOCK_STREAM, 0));
    if (s < 0 || bind(s, (sockaddr *)&a, len) || getsockname(s, (sockaddr *)&a, &len) ||
        listen(s, 1)) {
      delete l;
      return ncclSystemError;
    }
    h.port[i] = a.sin_port;
  }
  l->pending->handle = h;
  memcpy(raw, &h, sizeof(h));
  *out = l;
  return ncclSuccess;
}
// Bootstrap exchanges endpoint descriptors. In-flight grants reuse this stream.
// EINPROGRESS is handled by the nonblocking transfer pump.
ncclResult_t connect_pair(int, void *raw, void **out, ncclNetDeviceHandle_v8_t **) {
  auto c = new Channel;
  memcpy(&c->handle, raw, sizeof(Handle));
  c->sender = true;
  c->peer = c->handle.dest;
  if (c->peer != (rank ^ 8)) { delete c; return ncclInvalidUsage; }
  for (int i = 0; i < 1; ++i) {
    int s = c->fd[i] = tune(socket(AF_INET, SOCK_STREAM, 0));
    auto a = addr(c->handle.port[i]);
    a.sin_addr.s_addr = c->handle.ip;
    if (s < 0 || (::connect(s, (sockaddr *)&a, sizeof(a)) && errno != EINPROGRESS)) {
      delete c;
      return ncclSystemError;
    }
  }
  *out = c;
  return ncclSuccess;
}
ncclResult_t accept_pair(void *ptr, void **out, ncclNetDeviceHandle_v8_t **) {
  auto l = static_cast<Listener *>(ptr);
  auto c = l->pending;
  *out = nullptr;
  for (int i = 0; i < 1; i++)
    if (c->fd[i] < 0) {
      int s = accept_private(l->fd[i]);
      if (s < 0 && (errno == EAGAIN || errno == EINTR))
        return ncclSuccess;
      if ((c->fd[i] = tune(s)) < 0)
        return ncclSystemError;
    }
  *out = c;
  l->pending = nullptr;
  return ncclSuccess;
}

ncclResult_t flush(void *, int, void **, int *, void **, void **req) {
  *req = nullptr;
  return ncclSuccess;
}
// 1 means complete, 0 means pending, -1 means EOF or fatal error on this lane.
int io(int fd, bool send_dir, void *p, size_t end, size_t &pos) {
  if (pos == end)
    return 1;
  char *cursor = (char *)p + pos;
  ssize_t n = send_dir ? send(fd, cursor, end - pos, MSG_NOSIGNAL) : recv(fd, cursor, end - pos, 0);
  if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
    return 0;
  if (n <= 0)
    return -1;
  pos += n;
  return pos == end;
}
// Bootstrap and registration are off the steady-state data path.
bool open_paths(Channel *c) {
  if (c->mine.id)
    return true;
  c->mine.id = c->handle.id;
  c->mine.from = rank;
  c->mine.to = rank ^ 8;
  c->mine.paths = path_count;
  c->mine.fanout = distribute;
  c->mine.legacy = legacy_reroute;
  c->mine.inflight = flight;
  for (int i = 0; i < path_count; i++)
    if (!c->path[i].open_device(i, c->mine.ep[i], c->sender)) {
      perror("open devices");
      return false;
    }
  return true;
}
int prepare(Channel *c) {
  if (c->online)
    return 1;
  if (!open_paths(c))
    return -1;
  int f = io(c->fd[0], true, &c->mine, sizeof(Hello), c->sent);
  if (f <= 0)
    return f;
  f = io(c->fd[0], false, &c->other, sizeof(Hello), c->got);
  if (f <= 0)
    return f;
  if (c->other.id != c->mine.id || c->other.to != rank || c->other.from != (rank ^ 8) ||
      c->other.paths != path_count || c->other.fanout != int(distribute) ||
      c->other.legacy != c->mine.legacy || c->other.inflight != c->mine.inflight)
    return -1;
  c->peer = c->other.from;
  for (int i = 0; i < path_count; i++) {
    auto &p = c->path[i];
    if (!p.ready(c->mine.ep[i], c->other.ep[i])) {
      perror("RTS");
      return -1;
    }
    if (c->sender)
      p.tx->base.ready = 1;
    else {
      p.rx->remFifo.addr = c->other.ep[i].addr;
      p.rx->base.remDevs[0].fifoRkey = c->other.ep[i].key;
      p.rx->base.ready = 1;
    }
  }
  if (!flight || legacy_reroute) {
    close(c->fd[0]);
    c->fd[0] = -1;
  }
  c->online = true;
  for (int i = 0; i < path_count; ++i)
    c->observer.path(i, c->path[i].ctx, card_names[hca(i)]);
  c->observer.start(getenv("DEST"), rank, c->peer, c->handle.id);
  active[c->sender].store(c);
  note(c, hot ? "both_rts" : "primary_rts", nullptr);
  return 1;
}
ncclResult_t reg(void *ptr, void *data, size_t len, int type, void **out) {
  auto c = (Channel *)ptr;
  if (type != NCCL_PTR_HOST || !len || !data || !open_paths(c))
    return ncclInvalidUsage;
  auto src = std::make_unique<Source>();
  src->base = (uintptr_t)data;
  src->len = len;
  for (int i = 0; i < path_count; i++) {
    src->mr[i].mrs[0] =
        ibv_reg_mr(c->path[i].pd, data, len,
                   c->sender ? 0 : (IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE));
    if (!src->mr[i].mrs[0]) {
      perror("register RCCL slot");
      return ncclSystemError;
    }
  }
  *out = src.release();
  return ncclSuccess;
}
ncclResult_t dereg(void *, void *ptr) {
  delete (Source *)ptr;
  return ncclSuccess;
}

#ifdef TEST_PRIVATE_QP
// The paired fault trials compile the same private injector in both arms.
// On a selected request replace only its WR chain. Write half the bytes,
// followed on the same RC QP by a marker to the peer's private test word.
// Never send the immediate completion. Recovery cannot see the marker.
static thread_local Work *target = nullptr;
static bool partial_write(ibv_qp *qp, ibv_send_wr *wr) {
  if (!target)
    return false;
  auto w = target;
  auto c = w->c;
  auto &p = c->path[0];
  auto &ep = c->other.ep[0];
  if (!wr->sg_list || wr->sg_list->length != uint32_t(w->cap) || qp != p.qp || !ep.markKey)
    return false;
  ibv_send_wr first = *wr, second{}, *bad = nullptr;
  ibv_sge payload = *wr->sg_list;
  payload.length /= 2;
  first.sg_list = &payload;
  first.opcode = IBV_WR_RDMA_WRITE;
  first.send_flags = 0;
  first.next = &second;
  p.marker.seq = w->seq;
  ibv_sge sg{(u64)&p.marker.seq, sizeof(u64), p.markMr->lkey};
  second.opcode = IBV_WR_RDMA_WRITE;
  second.sg_list = &sg;
  second.num_sge = 1;
  second.wr.rdma.remote_addr = ep.marker;
  second.wr.rdma.rkey = ep.markKey;
  if (ibv_post_send(qp, &first, &bad))
    return false;
  c->stalled = true;
  arm.fetch_and(~1);
  note(c, "partial_write", w, payload.length);
  return true;
}
static bool maybe_cut(Work *w) {
  auto c = w->c;
  if (c->sender || c->lane || !(arm.load() & 2))
    return true;
  auto &p = c->path[0];
  auto seq = __atomic_load_n(&p.marker.seq, __ATOMIC_ACQUIRE);
  if (seq != w->seq)
    return true;
  arm.fetch_and(~2);
  note(c, "inject", w);
  return p.stop();
}
#endif

ncclResult_t submit(Work *w) {
  auto c = w->c;
  w->path = c->route(w->seq);
  auto &p = c->path[w->path];
  void *mr = &w->src->mr[w->path];
  w->req = nullptr;
  if (!c->sender)
    return ncclIbIrecv(p.rx.get(), 1, &w->data, &w->cap, &w->tag, &mr, &w->req);
#ifdef TEST_PRIVATE_QP
  if (!c->lane && hot && (arm.load() & 1) && w->cap >= 4096 && c->posted == c->done)
    target = w;
#endif
  auto ret = ncclIbIsend(p.tx.get(), w->data, w->cap, w->tag, mr, &w->req);
#ifdef TEST_PRIVATE_QP
  target = nullptr;
#endif
  return ret;
}

#ifdef JOB_INFLIGHT
#include "flight.h"
#endif

// Each direction retires in order. Only the receiver can publish a new
// breakpoint, by posting an ordinary CTS at the *same* FIFO index on rail 1.
ncclResult_t resume_rx(Channel *c, Work *first) {
  if ((!legacy_reroute && !flight) || !hot || c->lane || c->sender ||
      failure_wc.status != IBV_WC_WR_FLUSH_ERR ||
      failure_wc.qp_num != c->path[0].qp->qp_num || failure_wc.wr_id >= MAX_REQUESTS ||
      &c->path[0].rx->base.reqs[failure_wc.wr_id] != first->req || !c->path[0].stop())
    return ncclRemoteError;
  c->cq_time = now();
  c->status = failure_wc.status;
  note(c, "flush_seen", first);
#ifdef JOB_INFLIGHT
  if (!legacy_reroute && !receiver_grant(c, first)) return ncclRemoteError;
  note(c, "repost", first);
#endif
  c->switched = c->done + 1;
  c->lane = 1;
  c->path[1].rx->remFifo.fifoTail = c->done;
  for (u64 i = c->done + 1; i <= c->posted; i++) {
    auto w = c->at(i);
    if (w->seq != i)
      return ncclInternalError;
    NCCLCHECK(submit(w));
    if (!w->req)
      return ncclInternalError;
  }
  return ncclSuccess;
}
ncclResult_t resume_tx(Channel *c) {
  if (!legacy_reroute && !flight)
    return ncclRemoteError;
  if (!hot || !c->sender)
    return ncclSuccess;
  if (!c->lane) {
    auto tx = c->path[1].tx.get();
    volatile auto &slot = tx->fifo[c->done % MAX_REQUESTS][0];
    if (slot.idx != c->done + 1)
      return ncclSuccess;
    __sync_synchronize();
    if (c->done == c->posted)
      return ncclRemoteError;
    Work *first = c->at(c->done + 1);
    if (first->seq != c->done + 1 || slot.tag != uint32_t(first->tag) || slot.size < first->cap)
      return ncclRemoteError;
#ifdef JOB_INFLIGHT
    if (!legacy_reroute && !sender_grant(c, first)) return ncclRemoteError;
#endif
    if (!c->path[0].stop()) return ncclRemoteError;
    tx->fifoHead = c->done;
    c->switched = c->restart = c->done + 1;
    c->lane = 1;
    c->stalled = false;
    note(c, "replay", first, first->cap);
    for (u64 i = c->restart; i <= c->posted; i++)
      c->at(i)->req = nullptr;
  }
  while (c->restart && c->restart <= c->posted) {
    auto w = c->at(c->restart);
    NCCLCHECK(submit(w));
    if (!w->req)
      return ncclSuccess;
    ++c->restart;
  }
  c->restart = 0;
  return ncclSuccess;
}
ncclResult_t enqueue(Channel *c, void *d, int bytes, int tag, void *mr, void **out) {
  *out = nullptr;
  if (!c->online) {
    int rc = prepare(c);
    if (rc <= 0)
      return rc ? ncclSystemError : ncclSuccess;
  }
  if (c->posted - c->done >= NCCL_NET_MAX_REQUESTS || c->stalled || c->restart)
    return ncclSuccess;
#ifdef TEST_PRIVATE_QP
  // Optional per-connection pacing, never sleeps or modifies the physical HCA.
  if (gap_ns && c->sender && c->lane && now() < c->eligible) return ncclSuccess;
#endif
  auto src = (Source *)mr;
  uintptr_t off = (uintptr_t)d;
  if (!src || bytes < 0 || off < src->base || off - src->base > src->len ||
      size_t(bytes) > src->len - (off - src->base))
    return ncclInvalidArgument;
  auto w = c->at(c->posted + 1);
  *w = Work{c, src, d, nullptr, bytes, tag, c->posted + 1};
  NCCLCHECK(submit(w));
  if (w->req) {
#ifdef TEST_PRIVATE_QP
    if (gap_ns && c->sender && c->lane) c->eligible = now()+gap_ns;
#endif
    ++c->posted;
    c->peak = std::max(c->peak, int(c->posted - c->done));
    *out = w;
  }
  return ncclSuccess;
}
ncclResult_t tx(void *p, void *d, int n, int tag, void *mr, void **req) {
  return enqueue((Channel *)p, d, n, tag, mr, req);
}
ncclResult_t rx(void *p, int n, void **d, int *sz, int *tag, void **mr, void **req) {
  return n == 1 ? enqueue((Channel *)p, *d, *sz, *tag, *mr, req) : ncclInvalidArgument;
}
ncclResult_t test(void *request, int *done, int *size) {
  auto w = (Work *)request;
  auto c = w->c;
  *done = 0;
  if (w->seq != c->done + 1)
    return ncclSuccess;
#ifdef TEST_PRIVATE_QP
  if (!maybe_cut(w))
    return ncclSystemError;
#endif
  if (c->restart)
    NCCLCHECK(resume_tx(c));
  if (!w->req)
    return ncclSuccess;
  int bytes = 0;
  ncclResult_t rc = ncclIbTest(w->req, done, &bytes);
  if (rc != ncclSuccess) {
    if (rc == ncclRemoteError && c->path[w->path].qp->qp_num == failure_wc.qp_num) {
      c->status = failure_wc.status;
      c->observer.completion(w->path, failure_wc);
    }
    if (!c->sender && rc == ncclRemoteError && resume_rx(c, w) == ncclSuccess)
      return ncclSuccess;
    note(c, "failed", w);
    return rc;
  }
  if (!*done) {
    if (c->sender && (legacy_reroute || flight) && hot && !c->lane)
      NCCLCHECK(resume_tx(c));
    return ncclSuccess;
  }
  if (bytes < 0 || bytes > w->cap || (c->sender && bytes != w->cap))
    return ncclRemoteError;
  if (c->cq_time && c->switched == w->seq && !c->sender) {
    // Length is valid only on completion. Backfill the local CQ timestamp.
    note(c, "rx_cq_error", w, bytes, 0, c->cq_time);
  }
  ++c->done;
  c->received[c->lane] += bytes;
  c->hca_bytes[hca(w->path)] += bytes;
  if (c->done == 1 || (c->done % 256) == 0)
    note(c, "progress", w, bytes);
  if (c->switched && w->seq <= c->switched + 1)
    note(c, c->sender ? "acked" : "delivered", w, bytes);
  if (size)
    *size = bytes;
  return ncclSuccess;
}
ncclResult_t end(void *p) {
  auto c = (Channel *)p;
  active[c->sender].store(nullptr);
  note(c, "close", nullptr);
#ifdef JOB_INFLIGHT
  if (c->receiver) c->receiver->save();
#endif
  delete (Channel *)p;
  return ncclSuccess;
}
ncclResult_t finish(void *p) {
  delete (Listener *)p;
  return ncclSuccess;
}
#ifdef TEST_PRIVATE_QP
// Only the synchronized training thread invokes these boundary operations.
// Keep the connection identity and sequence local to the transport. The job
// command is checked against the event and membership by the worker.
struct Boundary {
  Channel *side[2]{};
  u64 id[2]{}, completed[2]{};
  int errors = 0;
  bool ready = false;
};
static thread_local Boundary observed;

static int qp_state(Path &p) {
  ibv_qp_attr a{};
  ibv_qp_init_attr init{};
  if (!p.qp || ibv_query_qp(p.qp, &a, IBV_QP_STATE, &init)) return -1;
  return int(a.qp_state);
}

static int read_boundary(Boundary &b, bool inject, bool log) {
  if (rank < 0 || rank >= 16 || !distribute || path_count != 4) return -1;
  for (int i = 0; i < 2; ++i) {
    auto c = active[i].load();
    if (!c || !c->online || c->peer != (rank ^ 8) || !c->done ||
        c->posted != c->done || c->restart || c->stalled) return -2;
    // An already rerouted pair participates in the vote without proposing
    // the failed primary again. Never switch the same channel twice.
    if (c->lane && (inject || !log)) return -2;
    b.side[i] = c;
    b.id[i] = c->handle.id;
    b.completed[i] = c->done;
  }
  if (b.side[0]->lane || b.side[1]->lane)
    return b.side[0]->lane && b.side[1]->lane ? 0 : -2;
  bool backups = !inject;
  for (auto c : b.side) {
    if (inject && (rank < 8 || primary != setting("TEST_RAIL") || !c->path[0].stop()))
      return -3;
    const int state = qp_state(c->path[0]);
    if (state < 0) return -4;
    if (state != IBV_QPS_ERR && state != IBV_QPS_RTS) return -5;
    b.errors += state == IBV_QPS_ERR;
    c->status = state;
    if (log) note(c, "qp_readback", nullptr);
    for (int path = 1; backups && path < path_count; ++path)
      backups = qp_state(c->path[path]) == IBV_QPS_RTS;
  }
  // This executor only handles a drained pair, with both directions on the
  // same side healthy or both failed. No in-flight replay in managed mode.
  // On this asymmetric executor the first host keeps its original HCA.
  b.ready = backups && (b.errors == 0 || (rank >= 8 && b.errors == 2));
  return b.errors;
}

static int switch_boundary(int expected, int peer) {
  const auto prior = observed;
  observed = {};  // Consume once, even if the boundary is stale.
  if (!prior.ready || peer != (rank ^ 8) || expected != prior.errors) return -6;
  Boundary current{};
  if (read_boundary(current, false, false) != expected || !current.ready) return -7;
  for (int i = 0; i < 2; ++i)
    if (current.id[i] != prior.id[i] || current.completed[i] != prior.completed[i])
      return -8;
  // Validate both directions before modifying either one.
  for (auto c : current.side) {
    c->switched = c->done + 1;
    c->lane = 1;
    note(c, "boundary_switch", nullptr);
  }
  return current.errors;
}
#endif
} // namespace
extern "C" {
#ifdef TEST_PRIVATE_QP
// Only called between synchronized updates. Never change a device, link or port.
// Read back both real QP states independently of the injector.
int private_boundary(int operation) {
  if (operation == 2)
    return legacy_reroute ? switch_boundary(observed.errors, rank ^ 8) : -6;
  observed = {};
  if (operation != 0 && operation != 1) return -1;
  return read_boundary(observed, operation == 1, true);
}
int private_job_ready() {
  return observed.ready;
}
int private_job_reroute(int expected_errors, int peer_rank) {
  return legacy_reroute ? -6 : switch_boundary(expected_errors, peer_rank);
}
void arm_private_qp() {
#ifdef JOB_INFLIGHT
  // Stop only the private receive QP after the peer has written half a frame.
  if (rank == 8) arm.store(1);
  if (rank == 0) arm.store(2);
#endif
}
#endif
ncclNet_v8_t ncclNetPlugin_v8 = {"NativeIB",   init,        devices, props,   listen_pair,
                                 connect_pair, accept_pair, reg,     nullptr, dereg,
                                 tx,           rx,          flush,   test,    end,
                                 end,          finish,      nullptr, nullptr};
}
