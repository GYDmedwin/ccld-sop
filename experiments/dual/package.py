"""Stage only the 448-step decision prefix. Timed callbacks replay the paired restart."""

import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.q31.package import package, change

HERE = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "outputs/CCLD-MoveValue"
CASES = (
    "dual-5",
    "legacy-5",
    "guard-5",
    "legacy-35",
    "dual-35",
    "dual-45",
    "legacy-45",
    "legacy-0",
    "dual-0",
)


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value) + "\n")


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def one(path, event):
    (item,) = (row for row in rows(path) if row["event"] == event)
    return item


def evidence(kit):
    # Same prefix in all treatments. The truncated run's 800-step plan and
    # subsequent progress never enter the planner or controller.
    stay = ARCHIVE / "runs/a448/result/node-0/auto1"
    moved = ARCHIVE / "runs/m448/result/node-0"
    resume = moved / "resume1"
    manifest = load(stay / "manifest.json")
    write(kit / "history.json", load(stay / "sealed.json")["profile"]["history"])
    for source, name, epoch in [(stay, "before", 0), (resume, "after", 1)]:
        out = kit / name
        for sub in ("steps", "watch", "events"):
            (out / sub).mkdir(parents=True)
        meta = load(source / "manifest.json")
        assert meta["epoch"] == epoch and meta["job"] == "mixed"
        write(
            out / "manifest.json",
            dict(meta, attempt=manifest["attempt"], checkpoint="ckpt"),
        )
        shutil.copyfile(source / "domain.json", out / "domain.json")
        for path in (source / "events").glob("*.jsonl"):
            row = rows(path)[0]
            assert row["kind"] == "process_start"
            # Resolve post-move rank placement only after the native grant.
            host = ("v0001", "v0002")[row["rank"] // 8] if not epoch else "unassigned"
            write(
                out / "events" / path.name,
                dict(row, host=host, attempt=manifest["attempt"]),
            )
        for path in (source / "steps").glob("*.jsonl"):
            records = [
                dict(x, attempt=manifest["attempt"])
                for x in rows(path)
                if x["iteration"] <= 89 + epoch
            ]
            assert len(records) == (1 if epoch else 89)
            (out / "steps" / path.name).write_text(
                "".join(json.dumps(x) + "\n" for x in records)
            )
    # Same sequence-to-step mapping as tools/replay_benefit.ingest.
    for kind in ("worker", "transport", "collective"):
        for path in stay.glob(kind + "-*.jsonl"):
            with (kit / "before" / path.name).open("w") as f:
                for row in rows(path):
                    if row.get("event") in (
                        "inject",
                        "partial_write",
                        "flush_seen",
                        "branch",
                        "finish",
                        "complete",
                        "close",
                    ):
                        continue
                    step = row.get("step", 0) if kind == "worker" else row["seq"]
                    if step <= 89 * (32 if kind == "transport" else 1):
                        print(json.dumps(row), file=f)
    proof = load(resume / "restart-evidence.json")
    assert proof["checkpoint"] == 89 and proof["first"] == 90
    for row in proof["ranks"]:
        saved = one(stay / f'worker-{row["rank"]}.jsonl', "saved")
        assert all(saved[k] == row[k] for k in ("model", "adamw"))
    write(
        kit / "digests.json",
        {str(r["rank"]): [r["model"], r["adamw"]] for r in proof["ranks"]},
    )
    chain = moved / "chain.jsonl"
    branch = one(moved / "auto1/worker-0.jsonl", "branch")["mono"]
    review = [r for r in rows(chain) if r["event"] in ("inspection", "ready")]
    assert [r["event"] for r in review] == ["inspection", "ready"] * 2
    clock = dict(
        common_ns=one(chain, "common")["mono"] - branch,
        check_ns=review[-1]["mono"] - review[-2]["mono"],
    )
    with (ARCHIVE / "pairs.csv").open() as stream:
        (row,) = (
            r for r in csv.DictReader(stream) if r["remaining_after_decision"] == "448"
        )
    assert clock["common_ns"] == round(float(row["branch_to_common_s"]) * 1e9)
    write(kit / "timing.json", clock)


PROBES = ("alone", "ordinary", "need", "legacy-5", "guard-5", "dual-5")


def customize(kit, *, probe=False):
    evidence(kit)
    for path in [
        HERE / "trial.py",
        HERE / "rigid.py",
        HERE.parent / "one_side/live.py",
        HERE.parent / "one_side/boundary.py",
    ]:
        shutil.copyfile(path, kit / path.name)
    cluster = kit / "cluster"
    change(cluster / "reuse.sh", " --overlap --exact", " --exact")
    change(
        cluster / "isolated.sh",
        "trials=(fast-fixed0 slow-fixed0)",
        "trials=(" + " ".join(PROBES if probe else CASES) + ")",
    )
    inside = cluster / "inside.sh"
    text = inside.read_text()
    inside.write_text(
        text[: text.index("    (cd /ft/cpu/host")]
        + '    sha256sum "$D/usr/sbin/slurmctld" /ft/metastack/* > /result/versions.txt\n'
        + text[text.index("    echo BUILD_OK") :]
    )
    inner = cluster / "inner.sh"
    change(inner, "v[0001-0013]", "v[0001-0005]")
    change(inner, "num_virtual=13", "num_virtual=5")
    change(
        inner,
        'python3 -B /ft/cluster/config.py "$3" "$OUT/provision.json" >"$OUT/limits"',
        'guard=0\nif [[ "$3" == guard-* ]];then guard=1;fi\necho "1 $guard unified" >"$OUT/limits"',
    )
    inner.write_text(
        inner.read_text().split("\nrc=0\n")[0]
        + """
cp slurm.conf "$OUT/"
WORK=448 python3 -B -u /ft/trial.py "$3"
if grep -q 'error: select_g_job_fini' ctld.log;then exit 38;fi
"""
    )

    if probe:
        shutil.copyfile(HERE / "queue_probe.py", kit / "queue_probe.py")
        change(
            inner,
            'WORK=448 python3 -B -u /ft/trial.py "$3"',
            'driver=trial\ncase "$3" in alone|ordinary|need) driver=queue_probe ;; esac\nWORK=448 python3 -B -u "/ft/$driver.py" "$3"',
        )


if __name__ == "__main__":
    package(
        Path(sys.argv[1]),
        customize=lambda kit: customize(kit, probe="--probe" in sys.argv[2:]),
        next_ready=True,
        priority=True,
        dual=True,
    )
