from adapters.performance import handover
from experiments.elastic_mega.return_history import profile, timing


def test_only_previous_matching_replacements_can_price_a_return():
    cfg = dict(tp=4, pp=2, batch=12, width=1280, sequence=1024, end=704)
    hosts = ["a", "b", "c"]
    previous = dict(
        profile=profile(cfg, hosts), attempt="old", kind="replacement", pause_s=80
    )
    rows = [
        previous,
        dict(previous, pause_s=900),
        dict(previous, attempt="running", pause_s=500),
        dict(previous, attempt="other", kind="shrink", pause_s=40),
    ]
    offer = timing(dict(cfg, end=1200), hosts, "running", rows, 40)
    cost = handover(dict(offer, attempt="running"), None)
    assert (cost.method, cost.observations, cost.typical) == ("history", 1, 80)
    for history, layout, spec in (
        ([], hosts, cfg),
        (rows, hosts[::-1], cfg),
        (rows, hosts, dict(cfg, width=1024)),
        (rows[2:], hosts, cfg),
    ):
        assert timing(spec, layout, "running", history, 40) == {"pause_s": 40}
