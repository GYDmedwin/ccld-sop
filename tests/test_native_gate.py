"""Compile the native cutover and completion paths with in-memory QPs."""

from pathlib import Path
import shutil
import subprocess

import pytest


STUBS = r"""
#include <atomic>
#ifdef JOB_INFLIGHT
constexpr bool flight = true;
#else
constexpr bool flight = false;
#endif
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
using u64 = uint64_t;
static int rank=8, primary=0, path_count=4;
int setting(const char *key, int def=0) {
    const char *value=getenv(key);
    return value ? atoi(value) : def;
}
u64 now() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
int hca(int path) { return path; }
constexpr int IBV_QPS_RTS=3, IBV_QPS_ERR=6, IBV_QP_STATE=1, IBV_WC_WR_FLUSH_ERR=5;
struct QP {
    int state = IBV_QPS_RTS;
    unsigned qp_num = 42;
    std::atomic<int> queries{0};
    bool fail_recheck=false;
};
struct ibv_qp_attr { int qp_state; };
struct ibv_qp_init_attr {};
int ibv_query_qp(QP *p, ibv_qp_attr *a, int, ibv_qp_init_attr *) {
    int count=++p->queries;
    a->qp_state = (count > 1 && p->fail_recheck) ? IBV_QPS_ERR : p->state;
    return 0;
}
constexpr int MAX_REQUESTS = 2;
struct CQ { int status = IBV_WC_WR_FLUSH_ERR; unsigned qp_num = 42, wr_id=0; } failure_wc;
struct Observer { int errors=0; void completion(int, CQ) { ++errors; } };
struct Slot { u64 idx=1; uint32_t tag=7; int size=64; };
struct Tx { Slot fifo[MAX_REQUESTS][1]; u64 fifoHead=0; };
struct Rx {
    struct { u64 fifoTail=0; } remFifo;
    struct { int reqs[MAX_REQUESTS]; } base;
};
struct Path {
    QP local, *qp=&local;
    std::unique_ptr<Tx> tx{new Tx};
    std::unique_ptr<Rx> rx{new Rx};
    bool stop() { qp->state=IBV_QPS_ERR; return true; }
};
struct Channel;
struct Work {
    Channel *c=nullptr;
    int path=0, cap=64, tag=7, submissions=0;
    u64 seq=1;
    void *req=nullptr;
};
struct Channel {
#ifdef JOB_INFLIGHT
    std::unique_ptr<ReceiverTrace> receiver;
#endif
    bool online=true, stalled=false, sender=false;
    int fd[1]={-1};
    char request[33]{};
    int peer=0, lane=0, status=0;
    u64 done=5, posted=5, restart=0, switched=0, cq_time=0;
    u64 hca_bytes[4]{}, received[2]{};
    struct { u64 id=100; } handle;
    Path path[4];
    Work w;
    Work *at(u64) { return &w; }
    Observer observer;
};
static std::atomic<Channel*> active[2]{};
static bool hot=true, distribute=true, legacy_reroute=false;
int failures=0, switches=0;
void note(Channel *,const char *e,Work *,int=0,int=0,u64=0) {
    failures += !strcmp(e, "failed");
    switches += !strcmp(e, "boundary_switch");
}
enum ncclResult_t { ncclSuccess, ncclRemoteError, ncclInternalError };
#define NCCLCHECK(expr) do { auto r=(expr); if (r!=ncclSuccess) return r; } while (0)
ncclResult_t submit(Work *w) { ++w->submissions; w->req=w; return ncclSuccess; }
ncclResult_t ncclIbTest(void *, int *, int *) { return ncclRemoteError; }
"""


DRIVER = r"""
int main() {
    Channel rx, tx;
    active[0]=&rx;
    active[1]=&tx;
    tx.sender=true;
    tx.handle.id++;
    // A CQ error still emits observations and reaches the caller. Neither
    // end can initiate a replay, even with a ready CTS on the alternate QP.
    rx.done=tx.done=0;
    rx.posted=tx.posted=1;
    rx.w.c=&rx;
    rx.w.req=&rx.path[0].rx->base.reqs[0];
    int done;
    assert(test(&rx.w,&done,nullptr)==ncclRemoteError && !done);
    assert(rx.observer.errors==1 && failures==1 && rx.status==IBV_WC_WR_FLUSH_ERR);
    assert(resume_tx(&tx)==ncclRemoteError);
    assert(!rx.lane && !tx.lane && !rx.switched && !tx.switched);
    assert(rx.path[0].qp->state==IBV_QPS_RTS && tx.path[0].qp->state==IBV_QPS_RTS);
    assert(private_boundary(0)<0 && !private_job_ready());
    rx.done=tx.done=1;
    assert(private_boundary(1)==2 && !private_job_ready());
    assert(private_job_reroute(2,0)<0);
    auto read=[] { assert(private_boundary(0)==2 && private_job_ready()==1); };
    read();
    assert(private_boundary(2)<0 && switches==0);
    assert(private_job_reroute(2,1)<0);
    read();
    assert(private_job_reroute(0,0)<0);
    read();
    ++tx.handle.id;
    assert(private_job_reroute(2,0)<0);
    read();
    ++tx.done; ++tx.posted;
    assert(private_job_reroute(2,0)<0);
    read();
    tx.path[0].qp->state=IBV_QPS_RTS;
    assert(private_job_reroute(2,0)<0);
    assert(private_boundary(0)==1 && !private_job_ready());
    tx.path[0].qp->state=IBV_QPS_ERR;
    read();
    tx.path[3].qp->state=IBV_QPS_ERR;
    assert(private_job_reroute(2,0)<0);
    assert(private_boundary(0)==2 && !private_job_ready());
    assert(!rx.lane && !tx.lane && switches==0);
    tx.path[3].qp->state=IBV_QPS_RTS;
    read();
    assert(private_job_reroute(2,0)==2 && switches==2);
    assert(rx.switched==rx.done+1 && tx.switched==tx.done+1);
    assert(private_job_reroute(2,0)<0 && switches==2);
    // Participate in an unrelated later vote without reusing the failed QPs.
    assert(private_boundary(0)==0 && !private_job_ready());
    assert(private_job_reroute(0,0)<0 && switches==2);
    assert(private_boundary(1)<0 && switches==2);
    tx.lane=0;
    assert(private_boundary(0)<0 && !private_job_ready());
    tx.lane=1;
    // A healthy peer can follow the same command. The old interface remains
    // restricted to the explicit control arm.
    rank=0;
    for (bool legacy : {false,true}) {
        Channel a, b;
        a.peer=b.peer=8;
        active[0]=&a; active[1]=&b;
        legacy_reroute=legacy;
        assert(private_boundary(0)==0 && private_job_ready());
        if (legacy) {
            assert(private_job_reroute(0,8)<0);
            assert(private_boundary(2)==0);
        } else assert(private_job_reroute(0,8)==0);
        assert(a.lane==1 && b.lane==1);
    }
}
"""


def test_job_controlled_native_switch(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler")
    src = (Path(__file__).resolve().parents[1] / "experiments/one_side/net.cpp").read_text()

    def piece(start, end):
        first = src.index(start)
        return src[first : src.index(end, first)]

    # Compile the actual plugin routines. The RCCL and verbs headers are only
    # available on the target cluster, so substitute their device interfaces.
    code = "".join(
        (
            STUBS,
            piece("ncclResult_t resume_rx(", "ncclResult_t enqueue("),
            piece("ncclResult_t test(", "ncclResult_t end("),
            piece("struct Boundary {", "#endif"),
            piece("int private_boundary(", "void arm_private_qp("),
            DRIVER,
        )
    )
    exe = tmp_path / "gate"
    subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-", "-o", exe],
        input=code,
        text=True,
        check=True,
        timeout=30,
    )
    subprocess.run([exe], check=True, timeout=10)


FLIGHT_HEADERS = r"""
#define JOB_INFLIGHT
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#define SOCK_CLOEXEC 0
#define SOCK_NONBLOCK 0
#endif
"""

SHORT_READ = r"""
// Bound each real socket read so kernel write coalescing cannot mask a short read.
ssize_t limited_recv(int fd, void *buf, size_t n, int flags) {
    return recv(fd, buf, setting("TEST_SPLIT") && n>17 ? 17 : n, flags);
}
#define recv limited_recv
"""

FLIGHT_DRIVER = r"""
int main(int argc, char **) {
    Channel rx, tx;
    int stream[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, stream) == 0);
    rx.fd[0] = stream[0];
    tx.fd[0] = stream[1];
    rank=0;
    rx.peer=8;
    tx.peer=0;
    tx.sender=true;
    rx.done=tx.done=0;
    rx.posted=tx.posted=1;
    rx.w.c=&rx;
    tx.w.c=&tx;
    rx.w.req=&rx.path[0].rx->base.reqs[0];
    const int lost=setting("TEST_LOST_LANE");
    if (lost) rx.path[lost].qp->fail_recheck=true;
    bool allow=argc==2;
    auto status=resume_rx(&rx, &rx.w);
    assert((status==ncclSuccess)==allow);
    assert(rx.lane==int(allow) && rx.switched==int(allow));
    assert(rx.w.submissions==int(allow));
    assert(bool(rx.receiver)==bool(setting("CCLD_RX_TRACE")));
    if (lost) assert(rx.path[lost].qp->queries==2);
    if (allow) {
        for (int k=1; k<path_count; ++k) assert(rx.path[k].qp->queries==2);
    }
    if (rx.receiver) rx.receiver->save();
    // The sender can already see an alternate CTS. Without a complete
    // matching grant it may neither stop its primary nor resubmit a frame.
    shutdown(stream[0],SHUT_WR);
    rank=8;
    status=resume_tx(&tx);
    assert((status==ncclSuccess)==allow);
    assert(tx.lane==int(allow) && tx.switched==int(allow));
    assert(tx.w.submissions==int(allow));
    assert(tx.path[0].qp->state==(allow ? IBV_QPS_ERR : IBV_QPS_RTS));
    if (allow) assert(!strcmp(tx.request, rx.request) && strlen(tx.request)==32);
    close(stream[0]); close(stream[1]);
}
"""


@pytest.fixture(scope="module")
def flight_exe(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler")
    root = Path(__file__).resolve().parents[1] / "experiments/one_side"
    cpp = (root / "net.cpp").read_text()
    code = "".join(
        (
            FLIGHT_HEADERS,
            STUBS.replace("struct Channel;", (root / "receiver.h").read_text() + "\nstruct Channel;"),
            SHORT_READ,
            cpp[cpp.index("int io(int fd,") : cpp.index("// Bootstrap and registration")],
            "#undef recv\n",
            (root / "flight.h").read_text(),
            cpp[cpp.index("ncclResult_t resume_rx(") : cpp.index("ncclResult_t enqueue(")],
            FLIGHT_DRIVER,
        )
    )
    exe = tmp_path_factory.mktemp("flight") / "plugin"
    subprocess.run(
        [compiler, "-std=c++17", "-pthread", "-x", "c++", "-", "-o", exe],
        input=code,
        text=True,
        check=True,
        timeout=30,
    )
    return exe


@pytest.mark.parametrize("fan", [None, False, True], ids=["baseline", "serial", "parallel"])
@pytest.mark.parametrize(
    "fault",
    [
        "none", "split", "wait", "short", "connection", "sequence", "tag", "receiver", "id",
        "lost1", "lost2", "lost3",
    ],
)
def test_both_native_endpoints_require_the_same_grant(flight_exe, fault, fan):
    import json
    import os
    import socket
    import struct
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir="/tmp") as td, socket.socket(socket.AF_UNIX) as listener:
        listener.bind(td + "/route.sock")
        listener.listen(1)
        listener.settimeout(4)
        allow = fault in ("none", "split")
        args = [flight_exe, "allow"] if allow else [flight_exe]
        env = dict(
            os.environ, DEST=td, CCLD_SOP_INSTANCE="a" * 32, CCLD_SOP_ATTEMPT="1.2.3",
            CCLD_RX_TRACE=str(int(fan is not None)), CCLD_RX_FAN=str(int(bool(fan))),
            TEST_SPLIT=str(int(fault == "split")),
            TEST_LOST_LANE=fault[-1] if fault.startswith("lost") else "0",
        )
        with subprocess.Popen(args, env=env) as proc:
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(3)
                msg = json.loads(conn.makefile("rb").readline())
                assert msg["ready"] is True
                assert (msg["src"], msg["dst"], msg["cid"], msg["seq"], msg["tag"]) == (
                    8,
                    0,
                    100,
                    1,
                    7,
                )
                reply = struct.pack(
                    "<QQii32s",
                    100 + (fault == "connection"),
                    1 + (fault == "sequence"),
                    7 + (fault == "tag"),
                    int(fault == "receiver"),
                    (b"z" if fault == "id" else b"c") * 32,
                )
                if fault != "wait":
                    conn.sendall(reply[:17] if fault == "short" else reply)
            assert proc.wait(6) == 0
        log = Path(td) / "receiver-0.jsonl"
        if not allow or fan is None:
            assert not log.exists()
            return
        trace = json.loads(log.read_text())
        assert trace["fan"] is fan
        assert trace["request"] == "c" * 32
        assert trace["bytes"] == 56
        assert trace["helpers"] == (2 if fan else 0)
        assert trace["polls"] >= trace["reads"] >= (4 if fault == "split" else 1)
        stages = ("submitted", "woke", "received", "closed", "verified", "checked")
        times = [trace["points"][name]["mono"] for name in stages]
        assert times[0] > 0 and times == sorted(times)
        assert [p["lane"] for p in trace["paths"]] == [1, 2, 3]
        for path in trace["paths"]:
            assert path["ok"]
            assert times[-2] <= path["begin"]["mono"] <= path["end"]["mono"] <= times[-1]
