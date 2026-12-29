"""Health reporter for the isolated Slurm controller. Keep the check with its work."""

import os
from dataclasses import dataclass

import expand as e


def state(name):
    return e.fields(e.run("scontrol", "-d", "-o", "show", "node", name))


def report(name, signal):
    e.run("scontrol", "update", "NodeName=" + name, "Comment=SOP2:" + signal)
    return state(name).get("Comment")


@dataclass(frozen=True)
class Inspection:
    name: str
    generation: int
    ticket: str | None = None

    def report(self, result):
        # Never fetch the current generation when an old callback fires.
        return report(self.name, f"RESULT:{self.generation}:{result}")


def check(name):
    status = report(name, "CHECK") or ""
    fields = status.split("/")
    if (len(fields) not in (3, 4, 7) or fields[:2] != ["SOP2", "CHECKING"]
            or not fields[2].isdecimal() or int(fields[2]) <= 0):
        raise RuntimeError(f"missing inspection round for {name}")
    return Inspection(name, int(fields[2]), fields[3] if len(fields) > 3 else None)


def inspect(name, *, review=False):
    node = state(name)
    if review:
        from adapters.metastack.health import vacant
        return vacant(node) and "gpu:8" in node["Gres"]
    return (
        node["State"] == "IDLE"
        and node["GresUsed"].split("(")[0] == "gpu:0"
        and "gpu:8" in node["Gres"]
    )


def enroll():
    nodes = sorted(
        e.fields(row)["NodeName"]
        for row in e.run("scontrol", "-o", "-d", "show", "nodes").splitlines()
        if e.fields(row)["State"] == "IDLE"
    )
    budget = int(os.environ["SOP_RESERVED"])
    result = []
    for name in nodes:
        if len(result) >= budget:
            break
        inspection = check(name)
        if not inspect(name):
            inspection.report("FAIL")
            continue
        if inspection.report("PASS") != "SOP2/READY/0":
            raise RuntimeError(f"cannot enroll {name}")
        result.append(name)
    if len(result) != budget:
        raise RuntimeError("incomplete standby pool")
    return result
