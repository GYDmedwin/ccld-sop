// Exceptional path only. Never use timing evidence to authorize a transfer.
// Each sampling thread reads its own counters. A missing counter is unknown.
struct ReceiverMark {
  long long mono = 0, cpu = -1, wait = -1, nvcsw = -1, nivcsw = -1;

  void stamp() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    mono = ts.tv_sec * 1000000000LL + ts.tv_nsec;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0)
      cpu = ts.tv_sec * 1000000000LL + ts.tv_nsec;
#ifdef __linux__
    rusage usage{};
    if (!getrusage(RUSAGE_THREAD, &usage)) {
      nvcsw = usage.ru_nvcsw;
      nivcsw = usage.ru_nivcsw;
    }
    struct Stats {
      int fd = open("/proc/thread-self/schedstat", O_RDONLY | O_CLOEXEC);
      ~Stats() { if (fd >= 0) close(fd); }
    };
    static thread_local Stats stats;
    char text[128]{};
    long long runtime;
    if (stats.fd >= 0 && pread(stats.fd, text, sizeof(text) - 1, 0) > 0)
      if (sscanf(text, "%lld %lld", &runtime, &wait) != 2) wait = -1;
#endif
  }

  void write(FILE *out) const {
    fprintf(out, R"({"mono":%lld,"cpu":%lld,"wait":%lld,"nvcsw":%lld,"nivcsw":%lld})",
            mono, cpu, wait, nvcsw, nivcsw);
  }
};

struct ReceiverTrace {
  struct Query {
    ReceiverMark begin, end;
    bool ok = false;
  } paths[3];
  ReceiverMark submitted, woke, received, closed, verified, checked;
  int rank = -1, count = 0, polls = 0, reads = 0, helpers = 0;
  u64 cid = 0, seq = 0;
  char request[33]{};
  bool fan = false;

  // The owning channel flushes only on teardown. No file writes in the exchange.
  void save() const {
    const char *root = getenv("DEST");
    if (!root || !request[0]) return;
    char file[1024];
    int len = snprintf(file, sizeof file, "%s/receiver-%d.jsonl", root, rank);
    if (len <= 0 || len >= int(sizeof file)) return;
    FILE *out = fopen(file, "wx");
    if (!out) return;
    fprintf(out, R"({"cid":%llu,"seq":%llu,"rank":%d,"pid":%d,"request":"%s","fan":%s,)"
                 R"("bytes":56,"helpers":%d,"polls":%d,"reads":%d,"points":{)",
            (unsigned long long)cid, (unsigned long long)seq, rank, getpid(), request,
            fan ? "true" : "false", helpers, polls, reads);
    const char *names[] = {"submitted","woke","received","closed","verified","checked"};
    const ReceiverMark *pts[] = {&submitted,&woke,&received,&closed,&verified,&checked};
    for (int i = 0; i < 6; ++i) {
      fprintf(out, "%s\"%s\":", i ? "," : "", names[i]);
      pts[i]->write(out);
    }
    fputs("},\"paths\":[", out);
    for (int i = 0; i < count; ++i) {
      fprintf(out, "%s{\"lane\":%d,\"ok\":%s,\"begin\":", i ? "," : "", i + 1,
              paths[i].ok ? "true" : "false");
      paths[i].begin.write(out);
      fputs(",\"end\":", out);
      paths[i].end.write(out);
      fputc('}', out);
    }
    fputs("]}\n", out);
    fclose(out);
  }
};
