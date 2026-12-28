"""Use one namespace, controller and monotonic clock for every wave of a policy."""

import shutil
import sys
from pathlib import Path
from experiments.q31.package import package, change
from experiments.q33.package import extend as previous
from experiments.q35.config import WAVES, WIDTH, MODES

HERE = Path(__file__).resolve().parent


def extend(kit, names, *, waves=WAVES):
    assert len(names) == 1 and names[0] in MODES
    previous(kit, names)
    c = kit / "cluster"
    shutil.copyfile(HERE / "config.py", c / "config.py")
    shutil.copyfile(HERE / "between.py", kit / "tests/between.py")
    # First full run used 406 of 410 s. Leave enough room for the entire
    # non-preemptible ordinary queue in controls, with identical in-job clocks.
    ceiling = 356 if names == ["live"] else 450
    change(c / "isolated.sh", "timeout -k 4 245", f"timeout -k 4 {ceiling}")
    if names != ["live"]:
        change(c / "reuse.sh", "timeout -k 8 418", "timeout -k 8 518")
        change(c / "reuse.sh", "--time=00:06:50", "--time=00:08:30")
    # Active job A ends earlier. Recovery or handoff can still miss that
    # deadline. Only a real native release + inspect + PASS supplies capacity.
    driver = kit / "tests/workloads.py"
    change(
        driver,
        '        emit(p / "window.json", windows)',
        """        finish = begin + 1_000_000 * cfg["a_end_ms"] if p == a else windows["end_ns"]
        emit(p / "window.json", dict(windows,end_ns=finish))""",
    )
    # Lab-only administration to return the two original placements to
    # native salloc between waves. Block unless the entire partition is idle.
    change(
        kit / "metastack/ccld_async.inc",
        '    if (!strncmp(op,"PRESSURE:",9))',
        """    if (!strcmp(op,"LAB_FREE") && sop.window_ms && !live.open && h==SOP_READY) {
        for (int i=0;i<node_record_count;i++)
            if (!_sop_idle(node_record_table_ptr[i])) return EBUSY;
        _sop_set(n,SOP_NORMAL,0,"lab_only");
        return SLURM_SUCCESS;
    }
    if (!strncmp(op,"PRESSURE:",9))""",
    )
    inner = c / "inner.sh"
    change(
        inner,
        "export SOP_RESERVED SOP_PROTECT SOP_POLICY",
        "export SOP_RESERVED SOP_PROTECT SOP_POLICY\n"
        f'if [[ "$3" != calibrate ]]; then export SOP_WINDOW_MS={WIDTH}; fi',
    )
    change(
        inner,
        "rc=0\npython3 -B -u /ft/tests/workloads.py",
        """parent=$OUT
waves=(calibrate)
if [[ "$3" != calibrate ]]; then waves=(WAVES); fi
for wave in "${waves[@]}"; do
if [[ $wave != calibrate ]];then
    export OUT="$parent/$wave"
    mkdir "$OUT"
    python3 -B /ft/cluster/config.py "$wave" "$OUT/provision.json" >/dev/null
    echo WAVE "$3" "$wave" "$controller" >>"$parent/sequence"
fi
line=$(wc -l <ctld.log)
rc=0
python3 -B -u /ft/tests/workloads.py""".replace(
            "(WAVES)", "(" + " ".join(f"w{i}" for i in range(len(waves))) + ")"
        ),
    )
    change(
        inner,
        "python3 -B -u /ft/tests/collect.py",
        """python3 -B -u /ft/tests/collect.py
if [[ $wave != calibrate ]];then
    tail -n +$((line+1)) ctld.log | grep SOP_ASYNC > "$OUT/controller.log"
    if [[ $wave != "${waves[-1]}" ]];then
        python3 -B /ft/tests/between.py
        mkdir "done.$wave"
        mv a b c d events.jsonl window.json driver.log "done.$wave/"
    fi
    kill -0 "$controller" "$daemon"
fi
done""",
    )


if __name__ == "__main__":
    package(Path(sys.argv[1]), customize=lambda kit: extend(kit, sys.argv[2:]))
