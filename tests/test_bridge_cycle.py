"""Run the private file bridge and both host-name adapters against the C handlers."""

from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import Thread
from unittest.mock import Mock

import pytest
from tools import replay_cm as r
from cluster_manager.node_management import slurm_manager
from ccld_sop.capacity import Request
from experiments.hybrid_grant import controller as bridge
from experiments.job_cycle.controller import controller


@pytest.fixture
def connected(tmp_path, monkeypatch):
    init = dict(job="1", hosts=list(bridge.ACTIVE), attempt="run", epoch=0)
    site = r.Site(bridge.ACTIVE, bridge.ACTIVE)
    with controller(tmp_path, site, init) as (api, _):
        expand = Mock()
        expand.reserve.side_effect = lambda name, *args: (
            "1" if name == "hybrid" else api.reserve(name, *args)
        )

        def inspect(job):
            state, nodes = api.inspect(job)
            return dict(state, JobName="hybrid"), nodes

        expand.inspect.side_effect = inspect
        expand.run.side_effect = api.run
        expand.fields.side_effect = api.fields
        inventory = Mock()
        inventory.state.return_value = dict(State="ALLOCATED", GresUsed="gpu:8")
        nodes = Mock(HOSTS=["a", "b", "c"], ATTEMPT="run", SHARED=tmp_path)
        monkeypatch.setattr(slurm_manager, "SlurmMgr", Mock(return_value=site))
        for name, module in (
            ("inventory", inventory),
            ("expand", expand),
            ("nodes", nodes),
            ("controller", bridge),
        ):
            monkeypatch.setitem(sys.modules, name, module)
        spec = spec_from_file_location(
            "mapped", Path(bridge.__file__).with_name("decision.py")
        )
        mapped = module_from_spec(spec)
        spec.loader.exec_module(mapped)
        mapped.LOG = tmp_path / "result"
        for key, value in dict(
            SOP_POLICY="unified",
            SOP_RESERVED="1",
            SOP_PROTECT="0",
            CLUSTER_SCHEDULE="SLURM",
        ).items():
            monkeypatch.setenv(key, value)
        for directory in ("result", "bridge"):
            (tmp_path / directory).mkdir()
        monkeypatch.setattr(
            bridge,
            "Path",
            Mock(
                side_effect=lambda p: tmp_path / str(p).lstrip("/"),
                cwd=lambda: tmp_path,
            ),
        )
        client = bridge.Client("/bridge")
        worker = Thread(target=bridge._serve, daemon=True)
        worker.start()
        client.ready(3)
        try:
            client.bind("run")
            yield api, mapped.HostPort(client)
        finally:
            client.close()
            worker.join(timeout=3)
        assert not worker.is_alive()


def test_local_reconciliation_cannot_expand_the_allocation(connected):
    api, port = connected
    req = Request("1", "run", 0, "b" * 16, 24, 0, 1, ("a", "b"))
    assert port.reconcile(req, ["a", "b"])["NodeList"] == "v[0001-0002]"
    with pytest.raises(RuntimeError):
        port.reconcile(req, ["a", "c"])
    assert not api.events


@pytest.mark.parametrize("end", ["cancel", "return", "verified", "expired"])
def test_minimum_request_through_file_bridge(connected, end):
    api, port = connected
    req = Request("1", "run", 0, "a" * 16, 24, 1, 1, ("a",))
    with pytest.raises(RuntimeError, match="CM and controller differ"):
        port.submit(req, 30000)
    api.exchange("lost")
    with pytest.raises(RuntimeError, match="stale scope"):
        port.submit(replace(req, epoch=1), 30000)
    port.submit(req, 30000)
    assert port.readback() is None
    if end == "cancel":
        port.withdraw_need(req, None)
        assert api.exchange("read")["mailbox"].endswith(":why-cancelled")
    else:
        api.exchange("inspect")
        if end == "expired":
            api.exchange("expire")
        receipt = port.readback()
        assert receipt["request"] == req.request_id
        if end == "expired":
            assert receipt["status"] == "NO_CAPACITY"
            assert receipt["site_reason"] == "lease_expired"
            assert receipt["allocation"] == ["a"]
        else:
            assert receipt["allocation"] == ["a", "c"] and receipt["new_host"] == "c"
            if end == "return":
                port.withdraw_need(req, receipt)
                assert api.exchange("read")["notes"][2].startswith("SOP2/SUSPECT/")
                assert api.exchange("reinspect3")["notes"][2].startswith("SOP2/READY/")
            else:
                ack = port.acknowledge(
                    dict(
                        request=req.request_id,
                        mode="replace",
                        failed=1,
                        rank_to_host={"0": "a", "1": "c"},
                    )
                )
                assert ack == "VERIFIED:" + req.request_id + ":v0003"
    result = api.exchange("read")
    assert result["allocation"] == (
        ["v0001", "v0003"] if end == "verified" else ["v0001"]
    )
    assert not result["notifications"]
