"""No network or Slurm installation. Native extension with a synthetic site.
The actual job manager, recovery channel and controller handlers stay in path.
"""

from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from unittest.mock import patch

from tools import replay_cm as r
from tools.controller_fixture import compile_controller
from adapters.metastack.shared import Shared
from cluster_manager.node_management.recovery_channel import RecoveryChannel


@contextmanager
def controller(folder, site, init, *, protect=None):
    with TemporaryDirectory() as root:
        exe = compile_controller(Path(root), "../tests/operations", site_events=True)
        with (folder / "ctld.log").open("a") as log, subprocess.Popen(
            [exe, "cycle"],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        ) as process:
            try:
                api = FrontEnd(folder, process, site)
                site.current_job_id = init["job"]
                site.recovery_channel = lambda hosts: RecoveryChannel(site, hosts)
                port = api.port_for(init["attempt"], init["epoch"], init["hosts"])
                if protect is not None:
                    registration = api.exchange(
                        f"peer SOP3:RISK:2222222222222222:{int(protect)}:0:none:v0004"
                    )
                    assert registration["guard"] == int(protect)
                yield api, port
            finally:
                process.stdin.close()
            assert process.wait(timeout=5) == 0


class FrontEnd:
    def __init__(self, folder, child, site):
        self.log = folder / "site.jsonl"
        self.child = child
        self.lock = Lock()
        self.site = site
        self.events = []
        self.drop_ack = False
        self.ack_attempts = 0

    def isolate(self):
        assert self.child.poll() is None

    def port_for(self, attempt, epoch, hosts):
        """Bind each training generation to the same private controller."""
        with patch.dict(sys.modules, expand=self):
            return Shared(self.site, hosts, attempt, epoch)

    def exchange(self, command):
        with self.lock:
            self.child.stdin.write(command + "\n")
            self.child.stdin.flush()
            line = self.child.stdout.readline().rstrip("\n")
            if not line:
                raise RuntimeError("controller fixture exited")
            (
                rc,
                bitmap,
                nodes,
                mailbox,
                advisory,
                count,
                recipient,
                notice,
                guard,
                *notes,
            ) = line.split("|")
            self.site.assigned[:] = [
                f"v{i+1:04d}" for i in range(3) if int(bitmap) & 1 << i
            ]
            record = dict(
                command=command,
                rc=int(rc),
                nodes=nodes,
                allocation=list(self.site.assigned),
                mailbox=mailbox,
                advisory=advisory,
                notifications=int(count),
                recipient=int(recipient),
                notice=notice,
                guard=int(guard),
                notes=notes,
            )
            if command != "read":
                self.events.append(record)
                r.append(self.log, record)
            if int(rc):
                raise RuntimeError(f"controller refused {command!r}")
            return record

    @staticmethod
    def fields(text):
        return dict(x.split("=", 1) for x in text.split() if "=" in x)

    def inspect(self, job):
        assert job in ("1", "2")
        state = self.exchange("read")
        nodes, hosts = (
            (state["nodes"], state["allocation"])
            if job == "1"
            else ("v0003", ["v0003"])
        )
        return (
            dict(
                JobId=job,
                JobState="RUNNING",
                StartTime="local",
                Restarts="0",
                NodeList=nodes,
            ),
            hosts,
        )

    def reserve(self, name, node, count, job):
        assert job == "1" and node == "v0003" and count == 1
        self.exchange("admit " + name)
        return "2"

    def run(self, *args):
        if len(args) == 4 and args[:3] == ("scontrol", "notify", "1"):
            self.isolate()
            with self.lock:
                r.append(
                    self.log.parent / "user-inbox.jsonl", dict(job=args[2], text=args[3])
                )
            return ""
        if args[:3] == ("scontrol", "update", "JobId=1") and args[3] in (
            "NodeList=v0001,v0002",
            "NodeList=v0001",
        ):
            assert ("v0002" in self.site.assigned) == args[3].endswith("0002")
            self.exchange("return3")
            return ""
        if args == ("scontrol", "update", "JobId=1", "NodeList=v0001,v0003"):
            self.exchange("return2")
            return ""
        if args[:3] == ("scontrol", "update", "JobId=1"):
            assert args[3].startswith("Comment=")
            if args[3].startswith("Comment=ACK2:"):
                self.ack_attempts += 1
                if self.drop_ack == "before":
                    self.drop_ack = False
                    raise TimeoutError("injected before site received confirmation")
            self.exchange(args[3].removeprefix("Comment="))
            if self.drop_ack and args[3].startswith("Comment=ACK2:"):
                self.drop_ack = False
                raise TimeoutError("injected lost completion reply")
            return ""
        if args[:3] == ("scontrol", "update", "NodeName=v0002"):
            assert args[3].startswith("Comment=SOP2:")
            self.exchange("node2 " + args[3].removeprefix("Comment="))
            return ""
        if args == ("scontrol", "update", "JobId=2", "NumNodes=0"):
            self.exchange("merge")
            return ""
        row = self.exchange("read")
        if args == ("squeue", "-h", "-j", "1", "-o", "%k"):
            return row["mailbox"]
        if args == ("scontrol", "-o", "show", "job", "1"):
            return (
                "JobId=1 JobState=RUNNING StartTime=local Restarts=0 NodeList="
                + row["nodes"]
                + " Comment="
                + row["mailbox"]
                + " SystemComment="
                + row["advisory"]
            )
        assert args[0] == "scontrol" and args[-3:-1] == ("show", "node"), args
        result = []
        for name in args[-1].split(","):
            note = row["notes"][int(name[1:]) - 1]
            fields = (
                "State=ALLOCATED GresUsed=gpu:8"
                if name in row["allocation"]
                else "State=IDLE GresUsed=gpu:0"
            )
            result.append(f"NodeName={name} {fields} Comment={note}")
        return "\n".join(result)
