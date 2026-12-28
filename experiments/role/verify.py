"""Audit each trial independently of the value reported by its launcher."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import tarfile

ROOT = Path(__file__).resolve().parents[3] / "outputs/CCLD-Role"


def dump(dest, rows):
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify_run(folder):
    record = folder / "result"
    assert (folder / "outer.exit").read_text().strip() == "0"
    assert (folder / "accounting.txt").read_text().startswith("COMPLETED|")
    control = (folder / "control.log").read_text()
    assert all(
        k in control
        for k in (
            "CHECKED_IDLE_TWICE",
            "PROBE_ACCOUNTED",
            "PARENT_STILL_RUNNING",
            "RESERVE_OK",
        )
    )
    with tarfile.open(folder / "source.tgz") as archive:
        manifest = archive.extractfile("kit.sha256").read().decode()
        verified = (record / "source-check.txt").read_text().splitlines()
        paths = {}
        for row in manifest.splitlines():
            d, name = row.split("  ", 1)
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == d
            paths[name] = d
        assert verified == [name + ": OK" for name in paths]
    return paths


def verify(p):
    def read(name):
        return json.loads((p / (name + ".json")).read_text())

    r, x, z = map(read, ("result", "plan", "receipt"))
    ctl = (p / "controller.log").read_text()
    events = list(map(json.loads, (p / "events.jsonl").read_text().splitlines()))
    incident = events[0]
    arm, health, rep = p.name.split("-")
    assert r["case"] == p.name and incident["health"] == health
    assert incident["rank"] == 3 and incident["code"] == -9
    assert x["from_step"] == incident["checkpoint"] == 8
    assert x["target"] == [r["target"]] == [read("done-x")["host"]]
    if arm == "B":
        assert x["launches"] == [["v0001"], x["target"]]
        assert x["events"][1]["data"] == dict(
            type="root_cause", host="v0001", rank=3, exit_code=-9
        )
    if arm in "CD":
        assert x["scope"] == "whole_job" and x["rank_target"] == x["target"] * 8
        assert x["common_update"] == 10 and x["minimum"] == 0
    assert health == "pass" or r["target"] == "v0002"
    assert z["review"] == "NORMAL" and z["new_host"] == "v0003"
    assert z["allocation"] == ["v0003", "v0004"]
    assert z["ack"] == "VERIFIED:" + z["request"] + ":v0003"
    assert "request=" + z["request"] + " status=VERIFIED" in ctl
    assert z["submit_ns"] < z["delivery_ns"] < z["resumed_ns"] < z["verified_ns"]
    assert z["verified_ns"] < read("done-z")["first_ns"]
    wait = (z["delivery_ns"] - z["submit_ns"]) / 1e9
    assert wait == r["hard_wait_s"]
    start, end = r["start_ns"], r["end_ns"]
    assert end - start == 14 * 10**9
    assert 0.5 <= (r["arrival_ns"] - start) / 1e9 < 0.75
    assert 6 <= (z["fault_ns"] - start) / 1e9 < 7
    for k, old in zip("xyz", [10, 0, 1]):
        ready, done = read("ready-" + k), read("done-" + k)
        assert done["end_ns"] == end and done["previous"] == old
        assert done["replayed"] == ready["expected"]
        assert done["samples"] == 6 * done["updates"] == 6 * r["counts"][k]
        if done["updates"]:
            assert start <= done["first_ns"] <= done["last_ns"] <= end
    assert sum(r["counts"].values()) == r["updates"]
    ev = [row["event"] for row in events]
    consent, release, check = (
        name in ev for name in ("consent", "released", "inspection")
    )
    assert consent == release
    if release:
        assert arm in "DE" and ev.index("consent") < ev.index("released")
        assert "node=v0002 before=IN_USE after=SUSPECT" in ctl
    y = read("done-y")
    if y["updates"]:
        assert (
            release
            and check
            and y["host"] == "v0002"
            and "NodeList=v0002 " in r["jobs"]["y"]
        )
        assert (
            "JobState=RUNNING" in r["jobs"]["y"] and "NodeList=v0001 " in r["jobs"]["x"]
        )
        assert "node=v0002 before=CHECKING after=READY" in ctl
        assert "SOP_ASYNC loan owner=" in ctl and "SOP_ASYNC lend job=" in ctl
        assert ev.index("released") < ev.index("inspection")
        assert r["arrival_ns"] < r["y_start_ns"] <= y["first_ns"]
    else:
        assert (
            y["host"] is None
            and not r["y_start_ns"]
            and "JobState=PENDING" in r["jobs"]["y"]
        )
    return dict(
        arm=arm,
        health=health,
        rep=rep,
        action=x["action"],
        target=r["target"],
        consumed=int(r["target"] != "v0001"),
        released=int(release),
        inspected=int(check),
        admitted=int(bool(y["updates"])),
        censored=int(r["censored"]),
        admission_or_cut_s=round(r["ordinary_wait_s"], 6),
        first_y_s=(
            round((y["first_ns"] - r["arrival_ns"]) / 1e9, 6) if y["updates"] else ""
        ),
        hard_s=round(wait, 9),
        x=r["counts"]["x"],
        y=y["updates"],
        z=r["counts"]["z"],
        sps=round(6 * r["updates"] / 14, 6),
    )


def summary(rows):
    for check in ["pass", "fail"]:
        for a in "ABCDE":
            case = [r for r in rows if r["arm"] == a and r["health"] == check]
            assert sorted(r["rep"] for r in case) == ["1", "2"]
            yield dict(
                arm=a,
                health=check,
                n=len(case),
                **{
                    k: sum(r[k] for r in case)
                    for k in ("consumed", "released", "inspected", "admitted")
                },
                **{
                    k: round(mean(r[k] for r in case), 6)
                    for k in ("hard_s", "x", "y", "z", "sps")
                },
                first_y_s=(
                    round(mean(r["first_y_s"] for r in case), 6)
                    if all(r["admitted"] for r in case)
                    else ""
                )
            )


def main():
    kits = []
    for mode in ("no-inspector", "run"):
        folder = ROOT / mode
        kits.append(verify_run(folder))
        rows = [
            verify(p.parent) for p in sorted((folder / "result").glob("*/result.json"))
        ]
        assert len(rows) == 20
        totals = list(summary(rows))
        dest = ROOT if mode == "run" else folder
        dump(dest / "trials.csv", rows)
        dump(dest / "summary.csv", totals)
        print(mode, len(rows), "cases. Admissions", sum(r["admitted"] for r in rows))
    assert {
        p for p in kits[0].keys() | kits[1].keys() if kits[0].get(p) != kits[1].get(p)
    } == {"role_trial.py"}


if __name__ == "__main__":
    main()
