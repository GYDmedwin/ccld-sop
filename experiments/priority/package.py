"""Run the same priority-aware controller with either FCFS or coordinated ties."""

import argparse
from pathlib import Path
import shutil

from experiments.eta_stream.package import extend as stream, ORDERS as PREVIOUS
from experiments.priority.config import ORDERS
from experiments.q31.package import change, package as build


def instrument(kit):
    """Add E0's monotonic submission timestamps and FCFS to the private build.

    Both arms log the current price. Only coordinated ties use the price.
    The production adapter neither accepts client timestamps nor needs an arm.
    """
    src = kit / "metastack/joint.inc"
    change(
        src,
        "unsigned us, boot, cap;",
        "unsigned us, boot, cap; unsigned long long tick;",
    )
    change(
        src,
        '"WORK5:%9u:%6u:%9u%n",&us,&boot,&cap,&end)!=3',
        '"WORK5:%9u:%6u:%9u:%15llu%n",&us,&boot,&cap,&tick,&end)!=4',
    )
    change(
        src,
        "unsigned ordinary,best=0,tier=0;",
        """unsigned ordinary,best=0,tier=0;
        bool local=getenv("SOP_INDEPENDENT")!=NULL;""",
    )
    change(
        src,
        "_sop_tier(parent)==tier && gain>best",
        "_sop_tier(parent)==tier && (local? r->created<choice->created : gain>best)",
    )
    change(
        src,
        "if (!best && !b) continue;",
        """if (!(local ? choice!=NULL : best>0) && !b) continue;
        unsigned long long submitted=0;
        if (b && sscanf(b->comment,"WORK5:%*9u:%*6u:%*9u:%15llu",&submitted)!=1) continue;""",
    )
    change(
        src,
        "            move_first=tier>_sop_tier(b);",
        """            move_first=tier>_sop_tier(b);
        else if (local)
            move_first=choice && (!b || choice->created<submitted);""",
    )
    change(
        src,
        """priority ms=%llu node=%s move=%u move_tier=%u ordinary=%u ordinary_tier=%u winner=%u",
             (unsigned long long)now,n->name,choice?choice->jid:0,tier,
             b?b->job_id:0,_sop_tier(b),move_first?choice->jid:b->job_id);""",
        """priority ms=%llu node=%s local=%u move=%u move_tier=%u created=%llu ordinary=%u ordinary_tier=%u submitted=%llu winner=%u",
             (unsigned long long)now,n->name,(unsigned)local,choice?choice->jid:0,tier,
             (unsigned long long)(choice?choice->created:0),b?b->job_id:0,_sop_tier(b),
             submitted,move_first?choice->jid:b->job_id);""",
    )


def extend(kit, block):
    stream(kit, 1)
    cluster, tests = kit / "cluster", kit / "tests"
    change(cluster / "isolated.sh", " ".join(PREVIOUS[1]), " ".join(ORDERS[block]))
    shutil.copyfile(
        Path(__file__).with_name("config.py"), cluster / "priority_cases.py"
    )
    cfg = cluster / "config.py"
    source = cfg.read_text()
    change(
        cfg,
        source[source.index("ORDERS = ") : source.index("FOLLOW = ")],
        "from priority_cases import ORDERS\n",
    )
    inner = cluster / "inner.sh"
    line = next(
        s for s in inner.read_text().splitlines() if s.startswith("PartitionName=")
    )
    change(
        inner,
        line,
        "\n".join(
            line.replace("emulated", name).replace(
                "Default=YES", "Default=NO" if tier != 2 else "Default=YES"
            )
            + f" PriorityTier={tier}"
            for tier, name in enumerate(("standard", "emulated", "urgent"), 1)
        ),
    )
    change(
        inner,
        "== E ]]; then export SOP_NEXT_READY=2; fi;",
        "== C ]]; then export SOP_NEXT_READY=2; else export SOP_INDEPENDENT=1; fi;",
    )
    lab = tests / "lab.py"
    change(
        lab,
        '            "JobId",',
        '            "Partition",\n            "Priority",\n            "JobId",',
    )
    change(
        lab,
        "import base_work",
        "import base_work\nfrom priority_cases import partition",
    )
    change(
        lab,
        '"--partition=emulated",',
        '"--partition=" + partition(os.environ["E0_ARM"], key),',
    )
    change(lab, ":{cap}',", ":{cap}:{now()//1000000}',")
    change(
        tests / "workloads.py",
        '    snapshot("initial")',
        '    stamp("partitions", raw=e.run("scontrol", "-o", "show", "partition"))\n    snapshot("initial")',
    )
    instrument(kit)
    for f in (cfg, lab, tests / "workloads.py"):
        compile(f.read_text(), str(f), "exec")


def package(path, block):
    build(
        path, customize=lambda kit: extend(kit, block), next_ready=True, priority=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("block", type=int, choices=tuple(ORDERS))
    args = parser.parse_args()
    package(args.path, args.block)
