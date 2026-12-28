"""Offline negative tests for the Slurm priority and grant audit."""

import pytest

from experiments.priority.verify import decisions, MS, partitions, select, TIERS


def test_partition_aliases_use_the_same_capacity():
    raw = "\n".join(
        f"PartitionName={p} PriorityTier={t} Nodes=v[0001-0013] TotalNodes=13 State=UP"
        for p, t in TIERS.items()
    )
    assert partitions(raw) == TIERS
    for before, after in [
        ("PriorityTier=3", "PriorityTier=2"),
        ("v[0001-0013]", "v[0002-0014]"),
        ("State=UP", "State=DOWN"),
    ]:
        with pytest.raises(AssertionError):
            partitions(raw.replace(before, after, 1))


@pytest.mark.parametrize(
    "arm,ordinary_tier,submitted,expected,reason",
    [
        ("pIA1", 1, 90, "a", "tier"),
        ("pCA1", 1, 90, "a", "tier"),
        ("lID3", 3, 110, "d", "tier"),
        ("lCD3", 3, 110, "d", "tier"),
        ("pIT3", 2, 100, "d", "fcfs"),
        ("lIT1", 2, 110, "a", "fcfs"),
        ("pCT3", 2, 90, None, "finish"),
    ],
)
def test_tier_precedes_the_tie_break(arm, ordinary_tier, submitted, expected, reason):
    evidence = dict(
        move_tier=2, ordinary_tier=ordinary_tier, created=100, submitted=submitted
    )
    event = dict(ready="2", guard="1")
    assert select(arm, event, "a", "d", "d", evidence) == (expected, reason)


TRACE = """SOP_ASYNC decision job=3 status=QUEUED
SOP_ASYNC price job=3 request=q ms=1000 step=40 left=100 redo=0 fast_us=45000 stay_us=150000 pause=1000 basis_ms=1000
SOP_ASYNC priority ms=1010 node=v0010 local=1 move=3 move_tier=2 created=1000 ordinary=5 ordinary_tier=3 submitted=1003 winner=5
SOP_ASYNC compare ms=1010 node=v0010 ready=2 guard=1 window=12000 move=3 gain=20 ordinary=5 work=80 winner=5
SOP_ASYNC lend job=5 node=v0010 ms=1010
"""


def replay(ctrl):
    work = dict(
        update=40, remaining=100, replay=0, fast_us=45000, stay_us=150000, pause_ms=1000
    )
    return decisions(
        "lID3",
        ctrl,
        dict(a="3", d="5"),
        dict(ordinary_us=85000, boot_ms=3000),
        [dict(event="move", work=work, request=dict(request_id="q"))],
        dict(arrivals=dict(d=[1003, 80])),
        0,
        dict(d=1003 * MS),
        jobs=dict(a=dict(tier=2), d=dict(tier=3, submitted_ms=1003, queued_ms=1005)),
    )


def test_native_tier_beats_earlier_request_and_requires_real_grant():
    (choice,) = replay(TRACE)
    assert choice["winner"] == "d" and choice["reason"] == "tier"
    assert choice["created"] < choice["submitted"]
    for before, after in [
        ("ordinary_tier=3", "ordinary_tier=2"),
        ("created=1000", "created=1001"),
        ("submitted=1003", "submitted=1004"),
        ("priority ms=1010", "priority ms=1009"),
        ("winner=5", "winner=3"),
        ("lend job=5 node=v0010", "lend job=5 node=v0009"),
    ]:
        with pytest.raises(AssertionError):
            replay(TRACE.replace(before, after))


def test_pending_order_uses_tier_after_consent_filter():
    jobs = dict(
        b=dict(tier=2, submitted_ms=900, queued_ms=910),
        d=dict(tier=3, submitted_ms=950, queued_ms=960),
    )
    ids = dict(a="3", b="4", d="5")

    def order(keys, bound=False):
        lines = ["standby action=CONSENT peer=4 node=v0009"] if bound else []
        for i, key in enumerate(keys):
            j, job = ids[key], jobs[key]
            base = f"ms={1000+i} node=v{9+i:04d}"
            lines.extend(
                [
                    f"priority {base} local=1 move=0 move_tier=0 created=0 ordinary={j} "
                    f"ordinary_tier={job['tier']} submitted={job['submitted_ms']} winner={j}",
                    f"compare {base} ready=2 guard=1 window=12000 move=0 gain=0 "
                    f"ordinary={j} work=80 winner={j}",
                    f"lend job={j} {base}",
                ]
            )
        return decisions(
            "pID2",
            "".join("SOP_ASYNC " + line + "\n" for line in lines),
            ids,
            dict(ordinary_us=85000, boot_ms=3000),
            [],
            dict(arrivals=dict(b=[900, 80], d=[950, 80])),
            0,
            dict(b=900 * MS, d=950 * MS),
            jobs=jobs,
        )

    assert order("db")[0]["winner"] == "d"
    assert order("bd", bound=True)[0]["winner"] == "b"
    with pytest.raises(AssertionError):
        order("bd")
    with pytest.raises(AssertionError):
        order("db", bound=True)


def after_d(mode, trace):
    """D has the sole higher tier. E competes with the original A request."""
    sent = []
    for event, step in [("move", 40), ("refresh", 80)]:
        sent.append(
            dict(
                event=event,
                request=dict(request_id="q"),
                source="v0002",
                work=dict(
                    update=step,
                    remaining=140 - step,
                    replay=0,
                    fast_us=45000,
                    stay_us=150000,
                    pause_ms=1000 if event == "move" else 3000,
                ),
            )
        )
    return decisions(
        f"l{mode}D3",
        trace.replace("local=1", f"local={int(mode == 'I')}"),
        dict(a="3", d="5", e="8"),
        dict(ordinary_us=85000, boot_ms=3000),
        sent,
        dict(arrivals=dict(d=[1003, 80], e=[1500, 24])),
        0,
        dict(d=1003 * MS, e=1500 * MS),
        jobs=dict(
            a=dict(tier=2),
            d=dict(tier=3, submitted_ms=1003, queued_ms=1005),
            e=dict(tier=2, submitted_ms=1500, queued_ms=1510),
        ),
    )


AFTER_D = (
    TRACE
    + """SOP_ASYNC state node=v0009 before=NORMAL after=SUSPECT
SOP_ASYNC return_clock node=v0009 event=start ms=12000
SOP_ASYNC state node=v0009 before=SUSPECT after=READY
SOP_ASYNC return_clock node=v0009 event=pass ms=16000
SOP_ASYNC price job=3 request=q ms=19990 step=80 left=60 redo=0 fast_us=45000 stay_us=150000 pause=3000 basis_ms=19990
"""
)
SECOND = """SOP_ASYNC priority ms=20000 node=v0009 local=1 move=3 move_tier=2 created=1000 ordinary=8 ordinary_tier=2 submitted=1500 winner=8
SOP_ASYNC compare ms=20000 node=v0009 ready=1 guard=0 window=12000 move=3 gain=0 ordinary=8 work=24 winner=8
"""
E_ALONE = """SOP_ASYNC priority ms=21000 node=v0010 local=1 move=0 move_tier=0 created=0 ordinary=8 ordinary_tier=2 submitted=1500 winner=8
SOP_ASYNC compare ms=21000 node=v0010 ready=1 guard=0 window=12000 move=0 gain=0 ordinary=8 work=24 winner=8
SOP_ASYNC lend job=8 node=v0010 ms=21000
"""
CANCEL = "SOP_ASYNC decision job=3 request=q status=NO_CAPACITY reason=cancelled\n"


def test_second_contest_replays_latest_quote_and_uses_e_as_contender():
    orders = (
        "SOP_ASYNC orders ms=20000 node=v0009 mode=2 next=none source=none eta=0 "
        "cycle=4000 wait_d=7045 wait_a=9040 move_ms=5700 stay_ms=9000 "
        "ordinary_ms=5040 a_first=12085 d_first=9000 baseline=8 chosen=8\n"
    )
    end = SECOND + "SOP_ASYNC lend job=8 node=v0009 ms=20000\n"
    first, second = after_d("C", AFTER_D + orders + end + CANCEL)
    assert (first["reason"], first["winner"]) == ("tier", "d")
    assert (second["reason"], second["winner"]) == ("finish", "e")
    assert (second["latest_cp"], second["first_cp"]) == (80, 40)
    assert (
        second["stay_ms"] > second["move_ms"] and second["a_first"] > second["d_first"]
    )
    for invalid in (
        orders.replace("chosen=8", "chosen=5"),
        orders.replace("ordinary_ms=5040", "ordinary_ms=9800"),
        CANCEL + orders,
    ):
        with pytest.raises(AssertionError):
            after_d("C", AFTER_D + invalid + end)


def test_fcfs_keeps_creation_time_but_drops_cancelled_move():
    offer = "SOP_ASYNC decision job=3 request=q status=OFFER node=v0009\n"
    second = SECOND.replace("winner=8", "winner=3")
    _, pick, last = after_d("I", AFTER_D + second + offer + E_ALONE)
    assert pick["winner"] == "a" and pick["reason"] == "fcfs"
    assert last["winner"] == "e" and last["move"] is None
    _, single = after_d("I", AFTER_D + CANCEL + E_ALONE)
    assert single["winner"] == "e" and single["move"] is None
    for invalid in (CANCEL + second, second.replace("created=1000", "created=19990")):
        with pytest.raises(AssertionError):
            after_d("I", AFTER_D + invalid + offer + E_ALONE)
