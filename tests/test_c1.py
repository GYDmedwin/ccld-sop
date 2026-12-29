"""Joint dispatch uses current entitlements, capacity and generation."""

import subprocess
import pytest
from tools.controller_fixture import compile_controller


@pytest.fixture(scope="module")
def controller(tmp_path_factory):
    return compile_controller(tmp_path_factory.mktemp("c1"), "../tests/c1")


@pytest.mark.parametrize(
    "case,expected",
    [
        ("risk_ordinary", "v0003"),
        ("risk_move", "v0003"),
        ("risk_checking", "v0003"),
        ("risk_reversed", "v0006"),
        ("hard_late_high", "second"),
        ("hard_tie", "first"),
        ("hard_partition", "first"),
        ("hard_changed", "first"),
        ("positive", "2"),
        ("typical", "2"),
        ("guard", "0"),
        ("failed", "0"),
        ("partial", "2"),
        ("repeat", "verified"),
    ],
)
def test_actual_dispatch(controller, case, expected):
    assert subprocess.check_output([controller, case], text=True).strip() == expected


def test_second_repair_keeps_absolute_training_progress():
    from types import SimpleNamespace
    from tools.replay_cm import cm  # load the same staged manager as the replay
    from experiments.q31.tcp_health import TCPHealth
    from adapters.performance import measure

    obs = TCPHealth()
    steps = SimpleNamespace(
        base=128, issue=None, common=201, updated=201, samples=201 * 6
    )
    view = SimpleNamespace(
        world=2,
        steps=steps,
        groups=[("DP", (0, 1))],
        instances={r: dict(pid=r + 40) for r in range(2)},
        exits=[],
    )
    for r in range(2):
        meta = dict(rank=r, worker_pid=r + 40)
        now = r * 10**13
        obs.add(
            "worker",
            dict(meta, event="layout", buckets=[64], groups={"dp": [0, 1]}, seq=1),
        )
        for i in range(129, 202):
            start = now
            now += (100 if i < 169 else 200) * 10**6
            obs.add(
                "worker",
                dict(
                    meta, event="update", step=i, begin=start, mono=now, samples=i * 6
                ),
            )
            obs.add(
                "collective",
                dict(
                    meta,
                    event="sum",
                    seq=i,
                    comm="tcp",
                    local_rank=r,
                    lane=int(i >= 169),
                    start=start + 1,
                    ms=2 if i < 169 else 102,
                    count=64,
                ),
            )
            if i == 169:
                obs.add(
                    "transport",
                    dict(
                        meta,
                        event=("peer_eof", "reconnected")[r],
                        seq=i,
                        peer=1 - r,
                        mono=now - 1,
                        digest="same",
                        lane=1,
                    ),
                )
    result = obs.assess(view)
    assert result["repairs"][0]["step"] == 169
    assert result["training"] == "degraded"
    inbox = SimpleNamespace(view=view, _transport_health=obs, skipped=False)
    rates, _, unit, window = measure(inbox, result)
    assert (unit, window) == (6, (170, 201))
    assert (rates.before, rates.current) == (60, 30)
    obs.updates[0][129]["samples"] += 1
    with pytest.raises(ValueError):
        measure(inbox, result)
    assert obs.assess(view)["transport"] == "unconfirmed"
    del obs.updates[0][129]
    assert obs.assess(view)["transport"] == "unconfirmed"
