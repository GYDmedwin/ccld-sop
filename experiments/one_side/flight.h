// Included by the native plugin. Only the exceptional path enters this code.
// The receiver asks its local supervisor and forwards the exact same ticket
// over the per-connection bootstrap socket. No training-thread collective.
struct Permit {
  uint64_t id, seq;
  int32_t tag, dst;
  char request[32];
};
static_assert(sizeof(Permit) == 56 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

static bool flight_io(int fd, bool writing, void *data, size_t len, u64 until, ReceiverTrace *rx = nullptr) {
  size_t pos = 0;
  while (pos < len && fd >= 0) {
    u64 start = now();
    if (start >= until) return false;
    pollfd p{fd, short(writing ? POLLOUT : POLLIN), 0};
    if (rx) ++rx->polls;
    int ready = poll(&p, 1, int((until - start + 999999) / 1000000));
    if (ready < 0 && errno == EINTR) continue;
    if (ready <= 0 || !(p.revents & p.events)) return false;
    if (rx) {
      if (rx->reads == 0) rx->woke.stamp();
      ++rx->reads;
    }
    if (io(fd, writing, data, len, pos) < 0) return false;
  }
  return pos == len && now() < until;
}

static bool rail_ready(Channel *c, int k) {
  ibv_qp_attr a{};
  ibv_qp_init_attr init{};
  return !ibv_query_qp(c->path[k].qp, &a, IBV_QP_STATE, &init) && a.qp_state == IBV_QPS_RTS;
}

static bool standby_ready(Channel *c, ReceiverTrace *rx = nullptr) {
  if (!rx) {
    for (int k = 1; k < path_count; ++k)
      if (!rail_ready(c, k)) return false;
    return true;
  }
  // Each path owns a separate verbs context. Helpers only inspect their QP.
  // The receiver joins every helper before touching the command or data path.
  struct Check {
    Channel *c;
    int lane;
    ReceiverTrace::Query *q;
    pthread_t thread{};
    bool launched = false;
  } checks[3]{};
  auto query = [](void *arg) -> void * {
    auto &check = *static_cast<Check *>(arg);
    check.q->begin.stamp();
    check.q->ok = rail_ready(check.c, check.lane);
    check.q->end.stamp();
    return nullptr;
  };
  rx->count = path_count - 1;
  if (rx->count <= 0 || rx->count > 3) return false;
  rx->verified.stamp();
  for (int i = 0; i < rx->count; ++i) {
    auto &t = checks[i];
    t = {c, i + 1, &rx->paths[i]};
    if (rx->fan && i && !pthread_create(&t.thread, nullptr, query, &t)) {
      t.launched = true;
      ++rx->helpers;
    }
  }
  for (int i = 0; i < rx->count; ++i)
    if (!checks[i].launched) query(&checks[i]);
  bool ok = true;
  for (int i = 0; i < rx->count; ++i) {
    auto &t = checks[i];
    if (t.launched) pthread_join(t.thread, nullptr);
    ok &= t.q->ok;
  }
  rx->checked.stamp();
  return ok;
}

static bool matches(Channel *c, Work *w, const Permit &grant, ReceiverTrace *rx = nullptr) {
  if (grant.id != c->handle.id || grant.seq != w->seq || w->seq != c->done + 1 ||
      grant.tag != w->tag || grant.dst != (c->sender ? c->peer : rank) ||
      w->path != 0 || c->lane || c->switched || c->request[0])
    return false;
  for (char ch : grant.request)
    if (!(ch >= '0' && ch <= '9') && !(ch >= 'a' && ch <= 'f')) return false;
  if (!standby_ready(c, rx)) return false;
  memcpy(c->request, grant.request, sizeof grant.request);
  if (rx) memcpy(rx->request, grant.request, sizeof grant.request);
  return true;
}

static bool receiver_grant(Channel *c, Work *w) {
  const char *root = getenv("DEST"), *instance = getenv("CCLD_SOP_INSTANCE");
  const char *attempt = getenv("CCLD_SOP_ATTEMPT");
  if (!root || !instance || !attempt || !*attempt || strlen(instance) != 32 ||
      strspn(instance, "abcdef0123456789") != 32 ||
      strspn(attempt, "0123456789.") != strlen(attempt)) return false;
  sockaddr_un path{};
  path.sun_family = AF_UNIX;
  int len = snprintf(path.sun_path, sizeof path.sun_path, "%s/route.sock", root);
  if (len <= 0 || len >= int(sizeof path.sun_path)) return false;
  char msg[640];
  len = snprintf(msg, sizeof msg,
      "{\"kind\":\"inflight\",\"job\":\"mixed\",\"attempt\":\"%s\",\"epoch\":%d,"
      "\"instance\":\"%s\",\"pid\":%d,\"src\":%d,\"dst\":%d,\"cid\":%llu,\"seq\":%llu,"
      "\"posted\":%llu,\"completed\":%llu,\"tag\":%d,\"status\":%d,\"ready\":%s}\n",
      attempt, setting("CCLD_SOP_EPOCH"), instance, getpid(), c->peer, rank,
      (unsigned long long)c->handle.id, (unsigned long long)w->seq,
      (unsigned long long)c->posted, (unsigned long long)c->done,
      w->tag, c->status, standby_ready(c) ? "true" : "false");
  if (len <= 0 || len >= int(sizeof msg)) return false;
  if (setting("CCLD_RX_TRACE") == 1) {
    c->receiver = std::make_unique<ReceiverTrace>();
    c->receiver->rank = rank;
    c->receiver->cid = c->handle.id;
    c->receiver->seq = w->seq;
    c->receiver->fan = setting("CCLD_RX_FAN") == 1;
  }
  auto rx = c->receiver.get();
  note(c, "job_request", w);
  const auto until = now() + 3000000000ULL;
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  if (fd < 0) return false;
  Permit grant{};
  bool ok = !connect(fd, (sockaddr *)&path, sizeof path) &&
      flight_io(fd, true, msg, size_t(len), until);
  if (rx) rx->submitted.stamp();
  ok = ok && flight_io(fd, false, &grant, sizeof grant, until, rx);
  if (rx) rx->received.stamp();
  close(fd);
  if (rx) rx->closed.stamp();
  if (!ok || !matches(c, w, grant, rx)) return false;
  note(c, "job_approved", w);
  return flight_io(c->fd[0], true, &grant, sizeof grant, until);
}

static bool sender_grant(Channel *c, Work *w) {
  Permit grant{};
  if (!flight_io(c->fd[0], false, &grant, sizeof grant, now() + 3000000000ULL) ||
      !matches(c, w, grant)) return false;
  note(c, "job_permit", w);
  return true;
}
