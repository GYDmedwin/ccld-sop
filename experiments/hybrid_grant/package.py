"""Package the live CM and the private control plane from one source tree."""

import hashlib, json, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path
from experiments.q31.package import package, ROOT, copy


def log_costs(kit):
    # Preserve the exact decision predicate. Also log the non-positive case
    # so a diagnostic request that stays queued can be checked independently.
    path = kit / "metastack/joint.inc"
    code = path.read_text()
    old = "    if (move>=stay) return false;\n"
    assert code.count(old) == 1
    path.write_text(
        code.replace(
            old,
            '    if (move>=stay) info("SOP_ASYNC nonpositive job=%u request=%s node=%s ms=%llu age_us=%llu stay_us=%llu move_us=%llu", r->jid,r->nonce,n->name,(unsigned long long)now,(unsigned long long)waited,(unsigned long long)stay,(unsigned long long)move);\n'
            + old,
        )
    )


def build(dst):
    outputs = ROOT.parent / "outputs"
    prior = outputs / "CCLD-Switch/evidence/d1/result/node-0/auto1/switch-offer.json"
    history = json.loads(prior.read_text())["history"]
    assert len(history) == 2 and all(h["profile"] == "rail0" for h in history)
    with tempfile.TemporaryDirectory() as tmp:
        k = Path(tmp)
        package(k / "control.tgz", priority=True, next_ready=True, customize=log_costs)
        copy(
            ROOT / ".build/cluster_manager",
            k / "hcu-training-reliability/cluster_manager",
        )
        # Keep the frozen CM and all historical source bundles immutable.
        subprocess.run(
            [
                "git",
                "apply",
                "--no-index",
                str(Path(__file__).with_name("resume.patch").resolve()),
            ],
            cwd=k / "hcu-training-reliability",
            check=True,
        )
        copy(ROOT / "adapters", k / "adapters", "controller")
        for n in ("tools", "ccld_sop"):
            copy(ROOT / n, k / n)
        copy(outputs / "CCLD-Runtime/cc-runtime", k / "cc-runtime")
        ib = outputs / "CCLD-RDMA-Balance/experiment"
        for n in ["include", "native"]:
            copy(ib / n, k / n)
        for n in ["native_abi.h", "checkpoint.py"]:
            shutil.copyfile(ib / n, k / n)
        for n in ["boundary.py", "live.py", "net.cpp", "rdma_observer.h", "LICENSE.txt", "env.sh"]:
            shutil.copyfile(ROOT / "experiments/one_side" / n, k / n)
        for n in [
            "controller.py",
            "control.sh",
            "train.py",
            "runner.py",
            "decision.py",
            "stream.py",
            "nodes.py",
            "step.sh",
            "reuse.sh",
        ]:
            shutil.copyfile(Path(__file__).parent / n, k / n)
        (k / "prior.json").write_text(json.dumps(history))
        lines = [
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(k)}\n"
            for p in sorted(k.rglob("*"))
            if p.is_file()
        ]
        (k / "inputs.sha256").write_text("".join(lines))
        with tarfile.open(dst, "x:gz", format=tarfile.GNU_FORMAT) as out:
            for p in sorted(k.iterdir()):
                out.add(p, arcname=p.name)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
