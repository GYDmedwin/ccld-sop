"""Use the same pinned controller, existing step checks and GPT workload."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import tarfile

from experiments.q31.package import ROOT, copy, change
from tools import prepare_cm


def observed_return(run):
    from experiments.elastic_mega.return_history import profile
    from experiments.elastic_mega.verify import lines
    from experiments.elastic_mega.verify_online import one, verify

    report = verify(run)
    (move,) = [x for x in report["decisions"] if x["action"] == "restore"]
    init = one(lines(run / "result/node-0/chain.jsonl"), "initial")
    return dict(
        profile=profile(init["config"], init["map"]),
        attempt=report["attempt"],
        kind="replacement",
        pause_s=move["pause_s"],
    )


def build(target, *, online=False, history=()):
    prepare_cm.main()
    archive = ROOT.parent / "outputs"
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        copy(prepare_cm.TARGET, d / "hcu-training-reliability/cluster_manager")
        copy(archive / "CCLD-Runtime/cc-runtime", d / "cc-runtime")
        for src in ("adapters", "ccld_sop"):
            copy(ROOT / src, d / src)
        shutil.copyfile(
            archive / "CCLD-RDMA-Balance/experiment/checkpoint.py", d / "checkpoint.py"
        )
        for name in ("live.py", "env.sh", "train.py"):
            shutil.copyfile(ROOT / "experiments/one_side" / name, d / name)
        for name in ("driver.py", "worker.py", "step.sh"):
            shutil.copyfile(Path(__file__).parent / name, d / name)
        reuse = d / "reuse.sh"
        if online:
            from experiments.q31.package import package

            package(
                d / "control.tgz", priority=True, next_ready=True, dual=True, cover=True
            )
            for name in (
                "decision.py",
                "nodes.py",
                "controller.py",
                "control.sh",
                "reuse.sh",
            ):
                shutil.copyfile(ROOT / "experiments/hybrid_grant" / name, d / name)
            if history:
                (d / "return-history.json").write_text(
                    json.dumps([observed_return(run) for run in history])
                )
            for name in ("online.py", "online_worker.py", "return_history.py"):
                shutil.copyfile(Path(__file__).parent / name, d / name)
            change(
                reuse,
                "mkdir result\n",
                'mkdir result\nfor i in {1..40}; do touch "result/cmd.$i" "result/ack.1.$i" "result/ack.2.$i"; done\n',
            )
            change(reuse, "--job-name=ccld-handoff", "--job-name=elastic-return")
        else:
            shutil.copyfile(ROOT / "experiments/job_gate/reuse.sh", reuse)
            change(
                reuse,
                "(legacy|job|deny|hold|serial|urgent|eager|probe|fan)[1-9]",
                "elastic",
            )
            change(
                reuse,
                "mkdir result\n",
                'mkdir result\nfor i in {1..20}; do : >"result/cmd.$i"; : >"result/ack.$i"; done\n',
            )
            change(reuse, "--job-name=ccld-gate", "--job-name=elastic-gpt")
        lines = [
            f"{sha256(f.read_bytes()).hexdigest()}  {f.relative_to(d)}\n"
            for f in sorted(d.rglob("*"))
            if f.is_file()
        ]
        (d / "inputs.sha256").write_text("".join(lines))
        with tarfile.open(target, "x:gz", format=tarfile.GNU_FORMAT) as out:
            for item in sorted(d.iterdir()):
                out.add(item, arcname=item.name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--history", action="append", type=Path, default=[])
    args = parser.parse_args()
    if args.history and not args.online:
        parser.error("--history requires --online")
    build(args.target, online=args.online, history=args.history)
