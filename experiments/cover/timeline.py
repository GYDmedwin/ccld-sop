"""Audit the active review generation and quantify how the forecast differs from PASS."""

from collections import defaultdict
import sys

from experiments.cover.config import POLICIES
from experiments.cover.score import ARCHIVE, get, table


def events(path):
    for line in path.read_text().splitlines():
        tag, *rest = line.split("SOP_ASYNC ", 1)
        if not rest:
            continue
        name, *fields = rest[0].split()
        yield name, dict(x.split("=", 1) for x in fields if "=" in x)


def trace(root, policy, measure):
    begin = get(root / "window.json")["start_ns"] / 1e6
    states = defaultdict(lambda: "NORMAL")
    hints = {}
    outstanding = set()
    seen = set()
    quota = None
    revision = 0
    verified = 0
    found = []
    for name, r in events(root / "controller.log"):
        n = r.get("node")
        if name == "state":
            assert r["before"] == states[n], (root, n, r)
            states[n] = r["after"]
            hints.pop(n, None)
        elif name == "review":
            assert states[n] == "CHECKING"
            hints[n] = int(r["due_ms"])
        elif name == "demand":
            assert r["request"] not in seen
            seen.add(r["request"])
            outstanding.add(r["request"])
            assert int(r["depth"]) == int(r["active"]) == len(outstanding)
        elif name == "refill":
            assert states[n] == "READY" or states[n] == "CHECKING"
            outstanding.remove(r["request"])
            assert int(r["active"]) == len(outstanding)
        elif name == "pressure":
            assert int(r["rev"]) == revision + 1
            revision += 1
            quota = int(r["target"])
        elif name == "decision" and r["status"] == "VERIFIED":
            assert states[n] == "VERIFIED"
            verified += 1
        elif name == "cover":
            assert quota >= int(r["guard"]) == 1 and states[n] == "READY"
            if not found:
                assert revision == 1 and quota == 1
            assert r["limit"] == POLICIES[policy]
            assert list(states.values()).count("READY") == 1 and len(outstanding) == 1
            ms = int(r["ms"])
            future = [(due, h) for h, due in hints.items() if h != n and due > ms]
            eta, host = min(future) if future else (ms, "none")
            assert r["next"] == host and int(r["eta"]) == eta - ms
            found.append(
                dict(
                    at_s=(ms - begin) / 1000,
                    limit=r["limit"],
                    pressure=quota,
                    guard=int(r["guard"]),
                    ready=int(r["ready"]),
                    next_node=host,
                    eta_ms=int(r["eta"]),
                    allowed=int(r["allow"]),
                )
            )
    assert not outstanding and len(seen) == 3
    assert verified == 3 + int(measure["a_move"])
    return found


def analyze(folder, write=False):
    raw = get(folder / "evidence.json")
    prices = []
    timings = []
    for name, m in sorted(raw.items()):
        block, arm = name.split("/")
        scene, policy = arm.split("-")
        root = folder / block / "run/result" / arm / "w0"
        base = dict(block=block, scene=scene, policy=policy)
        snapshots = trace(root, policy, m)
        assert len(snapshots) == m["cover"]["probes"]
        prices.extend(dict(**base, **x) for x in snapshots)
        x = next((q for q in snapshots if q["allowed"]), snapshots[0] if snapshots else None)
        h = m["rigid"]["h"]
        c = m["rigid"]["c"]
        case = m["cover"]
        elapsed = case["pass_after_s"] - x["at_s"] if x else None
        expected = x["eta_ms"] / 1000 if x and x["next_node"] == h["node"] else None
        retained = {k: v["retained"]["80"] for k, v in m["per_job"].items()}
        timings.append(
            dict(
                **base,
                decision_s=x["at_s"] if x else None,
                release_last=x["allowed"] if x else None,
                predicted_wait_s=expected,
                h_pass_after_s=elapsed,
                hint_error_s=elapsed - expected if expected is not None else None,
                next_used_by_c=c["node"],
                c_request_s=c["request_s"],
                c_readback_s=c["readback_s"],
                c_wait_s=c["wait_s"],
                c_to_progress_s=c["first_s"] - c["request_s"],
                a_steps=retained["a"],
                c_steps=retained["c"],
                h_steps=retained["h"],
                z_steps=retained["z"],
                ordinary_steps=sum(retained[k] for k in m["normal"])
            )
        )
    points = [p for p in prices if p["policy"] == "E" and p["eta_ms"]]
    low = max(q["eta_ms"] for q in points if q["allowed"])
    high = min(q["eta_ms"] for q in points if not q["allowed"])
    assert low <= int(POLICIES["E"]) < high
    for name, items in (("probes.csv", prices), ("timing.csv", timings)):
        path = folder / name
        data = table(items)
        if write:
            path.write_text(data)
        else:
            assert path.read_text() == data
    print(
        "Verified",
        len(prices),
        "last-unit checks. Same recorded decisions for limits in ms:",
        low,
        "<= limit <",
        high,
    )


if __name__ == "__main__":
    analyze(ARCHIVE, "--write" in sys.argv)
