"""Small controls. All state comes from recorded prefixes or explicit fixtures."""

import json
import logging

from experiments.role import semantic, upstream
from experiments.role.verify import ROOT, dump


def controls():
    for case, hosts in (("exit", ["v0001"]), ("degraded", ["v0001", "v0002"])):
        for visible in (False, True):
            for spare in [None, "v0002"] if case == "exit" else [None]:
                obs = semantic.decide(
                    case, hosts, [spare] if spare else [], expose_files=visible
                )
                yield dict(
                    case=case,
                    available=int(visible),
                    spare=spare,
                    **{
                        k: obs[k]
                        for k in (
                            "action",
                            "reason",
                            "common_update",
                            "checkpoint",
                            "from_step",
                            "minimum",
                            "optional",
                            "saved_s",
                            "conservative_saved_s",
                        )
                    }
                )


def main():
    logging.disable(logging.INFO)
    ROOT.mkdir(exist_ok=True)
    dump(ROOT / "checkpoint.csv", list(controls()))
    controls_native = []
    for kind in ("root_cause", "node", "global_rank"):
        for spare in (None, "v0002"):
            x = upstream.decide(
                ["v0001"], "v0001", event=kind, spare=spare, rank=3, exit_code=-9
            )
            controls_native.append(dict(event=kind, spare=spare, **x))
    (ROOT / "native.json").write_text(json.dumps(controls_native, indent=2) + "\n")


if __name__ == "__main__":
    main()
