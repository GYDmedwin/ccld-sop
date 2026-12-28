"""Re-use Q3.1 lab isolation, CM, native build, transport and FTCCL actuator."""

from pathlib import Path
import shutil, sys
from experiments.q31.package import package, change

here = Path(__file__).resolve().parent
base = here.parent / "q31"


def extend(kit, cases):
    test = kit / "tests"
    lib, _ = (base / "workloads.py").read_text().split("with ExitStack() as stack:")
    (test / "base_work.py").write_text(lib)
    tcp, _ = (base / "tcp_worker.py").read_text().split('with (root / f"events/')
    assert tcp.count("epoch=0,") == 1
    (test / "transport.py").write_text(tcp.replace("epoch=0,", 'epoch=init["epoch"],'))
    for name in ("train", "pair", "manager", "workloads"):
        shutil.copyfile(here / (name + ".py"), test / (name + ".py"))
    c = kit / "cluster"
    (c / "config.py").rename(c / "prior.py")
    shutil.copyfile(here / "config.py", c / "config.py")
    change(
        c / "isolated.sh",
        "trials=(fast-fixed0 slow-fixed0)",
        "trials=(calibrate " + " ".join(cases) + ")",
    )
    change(
        c / "isolated.sh",
        'if [[ "$2" == trials ]]; then trials=("${cases[@]}"); fi',
        '[[ "$2" == smoke ]] || exit 22',
    )
    change(
        c / "inner.sh",
        """        for f in "$n"/*.log""",
        """        if [[ -d "$n/next" ]]; then cp -R "$n"/next/*.log "$OUT/$n/" || :; fi
        for f in "$n"/*.log""",
    )
    change(
        test / "collect.py",
        "for key in ['a']:",
        """for key in ("a","b","d","a/next"):
    if not Path(key).exists():continue""",
    )
    change(
        test / "collect.py",
        'for key in ["c"]:',
        'for key in (["c"] if Path("c").exists() else []):',
    )


if __name__ == "__main__":
    cases = sys.argv[2:] or ["move", "ordinary", "rigid", "early"]
    assert (
        cases
        and len(cases) == len(set(cases))
        and set(cases) <= {"move", "ordinary", "rigid", "early"}
    )
    package(Path(sys.argv[1]), customize=lambda kit: extend(kit, cases))
