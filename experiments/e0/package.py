"""Local ablation inside the same private controller build. No online changes."""

import argparse, shutil
from pathlib import Path
from experiments.q31.package import package, change
from experiments.q3_joint.package import extend as previous
from experiments.e0.config import WAVES, ARMS

HERE = Path(__file__).resolve().parent


def extend(kit, order=ARMS, *, fixed=1):
    assert fixed in (1, 2)
    assert sorted(order) == sorted(ARMS)
    previous(kit)
    c = kit / "cluster"
    t = kit / "tests"
    shutil.copyfile(HERE / "config.py", c / "config.py")
    if fixed == 2:
        change(c / "config.py", "print(2, int(name in", "print(2, 2 * int(name in")
    change(
        c / "isolated.sh",
        "trials=(calibrate live)",
        "trials=(calibrate " + " ".join(order) + ")",
    )
    change(c / "reuse.sh", "timeout -k 8 418", "timeout -k 8 602")
    change(c / "reuse.sh", "--time=00:06:50", "--time=00:09:50")
    change(
        c / "inner.sh",
        "waves=(w0 w1 w2 w3)",
        "waves=(" + " ".join(f"w{i}" for i in range(len(WAVES))) + ")",
    )
    change(
        c / "inner.sh",
        "export SOP_WINDOW_MS=65000;",
        'export SOP_WINDOW_MS=65000; export E0_ARM="$3";',
    )
    change(
        t / "workloads.py", "if initial else 750", 'if initial else cfg["return_ms"]'
    )
    # A monotonic timestamp at the normal-job submission call. No future knowledge.
    # Parsed equally under both arms. All prices still sent to equalize RPC traffic.
    change(t / "lab.py", ":{cap}',", ":{cap}:{now()//1000000}',")
    change(
        kit / "metastack/ccld_async.inc",
        "_work(d->comment,&value)",
        "_work(d->comment,&value,NULL)",
    )
    src = kit / "metastack/joint.inc"
    change(
        src,
        "static bool _work(const char *msg, unsigned *value)",
        "static bool _work(const char *msg, unsigned *value, uint64_t *arrival)",
    )
    change(
        src,
        "unsigned us, boot, cap;",
        "unsigned us, boot, cap; unsigned long long tick=0;",
    )
    change(
        src,
        '"WORK5:%9u:%6u:%9u%n",&us,&boot,&cap,&end)!=3',
        '"WORK5:%9u:%6u:%9u:%15llu%n",&us,&boot,&cap,&tick,&end)!=4',
    )
    change(src, "*value=MIN(cap,", "if (arrival) *arrival=tick;\n    *value=MIN(cap,")
    change(src, "unsigned work;", "unsigned work; uint64_t submitted;")
    change(src, "_work(job->comment,&work)", "_work(job->comment,&work,&submitted)")
    change(
        src,
        "        unsigned ordinary,best=0;",
        """        unsigned ordinary,best=0;
        bool local=!xstrcmp(getenv("E0_ARM"),"local");""",
    )
    change(
        src,
        """            unsigned gain=_gain(r,now);
            if (!choice || gain>best) {""",
        """            unsigned gain=local ? 1 : _gain(r,now);
            if (!choice || (local ? r->created<choice->created : gain>best)) {""",
    )
    change(
        src,
        "        if (!best && !b) continue;",
        """        if (!best && !b) continue;
        uint64_t submitted=0;
        if (b && !_work(b->comment,&ordinary,&submitted)) continue;
        /* No gain or job length enters FCFS. A tie goes to the ordinary job. */
        bool take_move=local ? (choice && (!b || choice->created<submitted)) : best>ordinary;
        info("SOP_ASYNC e0 arm=%s ms=%llu node=%s move=%u created=%llu ordinary=%u submitted=%llu winner=%u",
             getenv("E0_ARM"),(unsigned long long)now,n->name,choice?choice->jid:0,
             (unsigned long long)(choice?choice->created:0),b?b->job_id:0,
             (unsigned long long)submitted,take_move?choice->jid:b->job_id);""",
    )
    change(
        src, "best>ordinary?choice->jid:b->job_id", "take_move?choice->jid:b->job_id"
    )
    change(src, "if (best>ordinary) _offer", "if (take_move) _offer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("order", nargs="*")
    parser.add_argument("--fixed", type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    package(
        args.destination,
        customize=lambda p: extend(p, args.order or ARMS, fixed=args.fixed),
    )
