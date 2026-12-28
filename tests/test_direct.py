"""Study design and runnable source boundaries. These checks do not contact Slurm."""

import ast
from itertools import product

from experiments.direct import config, crash_package, package


def test_workload_assignment():
    by_lane = [config.lane(k) for k in range(4)]
    cfgs = [config.inputs(n) for wave in by_lane for n in wave]
    assert len(cfgs) == 40
    assert {(t["scene"], t["arm"], t["block"]) for t in cfgs} == set(
        product(config.SCENES, config.ARMS, (1, 2))
    )
    for s in config.SCENES:
        seen = [t for t in cfgs if t["scene"] == s]
        variants = {
            str({k: v for k, v in t.items() if k not in ("block", "arm")}) for t in seen
        }
        assert len(variants) == 1
        order = [[t["arm"] for t in seen if t["block"] == b] for b in (1, 2)]
        assert order[0] == order[1][::-1]
    crash = [n for k in range(4) for n in crash_package.lane(k)]
    assert len(set(crash)) == len(crash) == 24
    assert set(crash) == {
        "-".join(t)
        for t in product(crash_package.SCENES, crash_package.ARMS, ("1", "2"))
    }


def test_files_cannot_import_the_job_manager():
    forbidden = {"cluster_manager", "adapters", "ccld_sop"}
    for module in ("launch", "retry", "port", "price", "neutral"):
        tree = ast.parse(package.HERE.joinpath(module + ".py").read_text())
        imports = set()
        for stmt in ast.walk(tree):
            if isinstance(stmt, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in stmt.names)
            elif isinstance(stmt, ast.ImportFrom):
                imports.add(stmt.module.split(".")[0])
        assert not imports & forbidden
        if module in ("launch", "retry"):
            # The launcher receives evidence from workers. The schedule is private
            # to the workload driver and workers even for a pre-planned test.
            forbidden_keys = {
                "scene",
                "withhold",
                "delay_ms",
                "later_ms",
                "initial_ms",
                "next_ms",
                "provision.json",
            }
            assert not forbidden_keys & {
                t.value
                for t in ast.walk(tree)
                if isinstance(t, ast.Constant) and isinstance(t.value, str)
            }


def test_only_latest_atomic_publication_visible(tmp_path):
    from experiments.direct.neutral import atomic_json
    import json

    p = tmp_path / "published.json"
    atomic_json(p, 8)
    atomic_json(p, 16)
    assert json.loads(p.read_text()) == 16 and list(tmp_path.iterdir()) == [p]
