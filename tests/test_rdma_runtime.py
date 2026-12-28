"""Exercise the actual plugin listener on a pipe. No RDMA devices or root access."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.replay_cm import ROOT, RUNTIME, lines

# Only the two verbs calls and their event source are substitutes.
VERBS = r"""
#pragma once
#include <atomic>
#include <unistd.h>
struct ibv_context { int async_fd; };
struct ibv_qp { unsigned qp_num; };
struct ibv_wc { unsigned qp_num, vendor_err; int status; };
enum Kind { IBV_EVENT_CQ_ERR, IBV_EVENT_QP_FATAL, IBV_EVENT_QP_REQ_ERR,
            IBV_EVENT_QP_ACCESS_ERR, IBV_EVENT_DEVICE_FATAL, IBV_EVENT_PORT_ERR,
            IBV_EVENT_PORT_ACTIVE, IBV_EVENT_COMM_EST };
struct ibv_async_event {
    Kind event_type;
    union { int port_num; ibv_qp *qp; } element;
};
static std::atomic<int> acks{0};
int ibv_get_async_event(ibv_context *ctx, ibv_async_event *e) {
    return read(ctx->async_fd,e,sizeof(*e))==sizeof(*e) ? 0 : -1;
}
void ibv_ack_async_event(ibv_async_event *) { ++acks; }
"""

DRIVER = r"""
#include "rdma_observer.h"
#include <cassert>
int main() {
    int f[2];
    assert(pipe(f)==0);
    ibv_context ctx{f[0]};
    ibv_qp qp{51};
    {
        RdmaObserver observer;
        observer.path(0,&ctx,"shca_1");
        observer.start(getenv("DEST"),0,1,37);
        for(auto type : { IBV_EVENT_COMM_EST, IBV_EVENT_PORT_ERR, IBV_EVENT_PORT_ACTIVE,
                          IBV_EVENT_QP_FATAL, IBV_EVENT_DEVICE_FATAL, IBV_EVENT_CQ_ERR }) {
            ibv_async_event event{};
            event.event_type = type;
            if(type == IBV_EVENT_QP_FATAL) event.element.qp = &qp;
            else event.element.port_num = 1;
            assert(write(f[1],&event,sizeof(event))==sizeof(event));
        }
        for (int i=0; i<2000 && acks!=6; ++i) usleep(1000);
        assert(acks==6);
        observer.completion(0,ibv_wc{51,107,5});
    }
    close(f[1]);
    close(f[0]);
    return 0;
}
"""


def test_supervised_native_observer_and_runtime_reader(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler")
    (tmp_path / "infiniband").mkdir()
    (tmp_path / "infiniband/verbs.h").write_text(VERBS)
    (tmp_path / "driver.cpp").write_text(DRIVER)
    exe = tmp_path / "endpoint"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            tmp_path,
            "-I",
            ROOT / "experiments/one_side",
            tmp_path / "driver.cpp",
            "-o",
            exe,
        ],
        check=True,
        timeout=30,
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, [ROOT, ROOT / ".build", RUNTIME / "cc-runtime"])),
        RANK="0",
        WORLD_SIZE="2",
        DEST=str(tmp_path / "run"),
    )
    cli = [sys.executable, "-B", "-m", "cluster_manager.runtime.sop_cli"]

    def run(*args):
        return subprocess.run(
            [*cli, *args],
            env=env,
            cwd=tmp_path,
            check=True,
            text=True,
            capture_output=True,
            timeout=10,
        ).stdout

    root = tmp_path / "run"
    run("init", root, "--job", "native", "--world", "2")
    run("supervise", root, "--", exe)
    first, last = lines(next((root / "events").glob("*.jsonl")))
    assert first["kind"] == "process_start" and last["planned"]
    events = lines(root / "rdma-0.jsonl")
    assert len(events) == 6 and all(
        x["instance"] == first["instance"] and x["pid"] == first["pid"] for x in events
    )
    assert {x["event"] for x in events} == {
        "port_error",
        "port_active",
        "qp_error",
        "device_fatal",
        "cq_error",
        "wc_error",
    }
    assert next(e for e in events if e["event"] == "wc_error")["vendor_err"] == 107
    events = [json.loads(s) for s in run("observe", root, "--anomalies", "--once").splitlines()]
    assert len(events) == 5
    assert any(e["symptom"] == "port_active" for e in events)
    assert all(e["domain"] == "DP" and e["ranks"] == [0] for e in events)
    assert not any("vendor_err" in str(e) for e in events)
    assert not (root / "cm-plan.json").exists() and not (root / "cm-status.json").exists()
