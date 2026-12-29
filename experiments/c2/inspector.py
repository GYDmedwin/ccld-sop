"""Independent site process for the private FrontEnd. Only probe I/O is simulated."""

from functools import partial
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import expand as site
from adapters.metastack.health import ReleaseInspector, notify_inbox, vacant
from cluster_manager.launcher.fault_detection import CmdExecutor, FaultDetection

out = Path(os.environ["OUT"])


class VirtualProbe(FaultDetection):
    """Feed raw clush stdout to the pinned parser. Never launch a remote command."""

    def run_nhc(self, path):
        (name,) = Path(path).read_text().splitlines()
        row = site.fields(site.run("scontrol", "-d", "-o", "show", "node", name))
        assert vacant(row) and row["Comment"].startswith("SOP2/CHECKING/")
        self.sample = json.loads(Path("sensors.json").read_text())[name]
        raw = self.sample["host"]
        output = (
            f"---------------\n{name}\n---------------\n[CHECK RESULT]: {raw}\n"
            if raw
            else ""
        )
        with patch.object(
            self, "_run_nhc_command", return_value="virtual"
        ), patch.object(self, "write_run_nhc_error"), patch.object(
            CmdExecutor, "execute_command", return_value=(0, output)
        ):
            result = super().run_nhc(path)
        self.log = dict(
            node=name,
            host=raw,
            valid=result[2],
            probes=[],
            used=row["GresUsed"],
            state=row["State"],
            generation=int(row["Comment"].split("/")[2]),
        )
        self.logs[name] = self.log
        return result

    def check_device(self, name, kind, device):
        assert name == self.log["node"]
        value = self.sample["devices"].get(kind + "/" + device)
        self.log["probes"].append(dict(kind=kind, device=device, value=value))
        return value


if __name__ == "__main__":
    site.isolate()
    probe = VirtualProbe()
    probe.logs = {}
    worker = ReleaseInspector(site, probe, partial(notify_inbox, out / "operator"))
    consumed = set()
    with (out / "reviews.jsonl").open("x", buffering=1) as stream:
        Path("watching").touch()
        while not Path("stop-site").exists():
            # Explicit requests to repeat a check, never an injected decision.
            actions = set(Path.cwd().glob("repair-*.json")) - consumed
            repairs = {tuple(json.loads(p.read_text())) for p in actions}
            for record in worker.poll(repairs):
                print(
                    json.dumps(
                        dict(
                            record,
                            sample=probe.logs.pop(record["node"], None),
                            when=time.monotonic_ns(),
                            operator=(record["node"], record["ticket"]) in repairs,
                        )
                    ),
                    file=stream,
                )
                if (record["node"], record["ticket"]) in repairs:
                    consumed.update(
                        p
                        for p in actions
                        if json.loads(p.read_text())
                        == [record["node"], record["ticket"]]
                    )
            time.sleep(0.10)
