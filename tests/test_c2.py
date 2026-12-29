"""C2 uses the real NHC parser, controller and site resolver. Only the sensors are fake."""

from types import SimpleNamespace
from unittest.mock import patch
import pytest
from tools import replay_cm
from cluster_manager.launcher.fault_detection import CmdExecutor, FaultDetection
from adapters.metastack.health import _verdict, refer, review_return
from adapters.resources import inspect_hosts
from tests.test_operations import native, Nodes
import subprocess
from unittest.mock import Mock

HOST = "v0002"
TICKET = "9" * 16
NIC = dict(kind="port_error", device="ib0:1", observed_ns=123)
GPU = dict(kind="device_missing", device="gpu3", observed_ns=124)
HEADER = "---------------\nv0002\n---------------\n"
GOOD = HEADER + "[CHECK RESULT]: PASSED\n"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        HEADER,
        "unreadable",
        HEADER + "[CHECK RESULT]: timeout",
        GOOD + GOOD,
        GOOD + "[CHECK RESULT]: FAILED",
        GOOD.replace("v0002", "v0001"),
    ],
)
def test_ambiguous_success_is_not_failure(raw):
    probe = FaultDetection()
    with patch.object(probe, "_run_nhc_command", return_value="mock"), patch.object(
        CmdExecutor, "execute_command", return_value=(0, raw)
    ):
        assert inspect_hosts(probe, [HOST]) is None


@pytest.mark.parametrize(
    "status,expected",
    [
        ("PASSED", "COVERED"),
        ("FAILED", "FAIL"),
        ("ib_pcs_link_down[HCA0]\nCounter: 1", "COVERED"),
    ],
)
def test_explicit_site_results(status, expected):
    probe = FaultDetection()
    raw = HEADER + "[CHECK RESULT]: " + status
    with patch.object(probe, "_run_nhc_command", return_value="mock"), patch.object(
        probe, "write_run_nhc_error"
    ), patch.object(CmdExecutor, "execute_command", return_value=(0, raw)):
        if expected == "COVERED":
            assert _verdict(probe, HOST, [NIC]) == "unknown"
        probe.check_device = lambda name, kind, device: True
        assert _verdict(probe, HOST, [NIC]) == expected
        probe.check_device = lambda name, kind, device: False
        assert _verdict(probe, HOST, [NIC]) == "FAIL"


def test_second_target_requires_coverage_and_fresh_round(native):
    with subprocess.Popen(
        [native, "review"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        site = Nodes(child)
        site.isolate = lambda: None
        channel = Mock(job="1", s=site)
        channel.verify.return_value = dict(NodeList="v[0001-0002]")

        def report(item):
            assert refer(channel, HOST, ["v0001", HOST], TICKET, item) == "CHECKING"
            return site.send("read")["Comment"].split("/")[2]

        old = report(NIC)
        assert report(dict(NIC, observed_ns=999)) == old
        generation = report(GPU)
        assert generation != old
        site.send("release")
        for val in (old + ":COVERED", generation + ":PASS"):
            with pytest.raises(ValueError):
                site.send("SOP2:RESULT:" + val)
        probe = replay_cm.Site([], [], passed=[HOST])
        notify = Mock()
        assert review_return(site, probe, HOST, notify, expected="e" * 16) is None
        assert not probe.probes
        probe.check_device = lambda n, k, d: True if d == NIC["device"] else None
        assert review_return(site, probe, HOST, notify) == "unknown"
        assert notify.call_args.args[0]["targets"] == [NIC, GPU]
        probe.check_device = lambda n, k, d: True
        assert review_return(site, probe, HOST, notify) == "NORMAL"
        child.stdin.close()
    assert child.returncode == 0
