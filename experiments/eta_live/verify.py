"""Recover native scheduling decisions from their prefixes, then audit execution."""

import argparse
import hashlib
import json
import tarfile
from statistics import mean

from experiments.checkpoint_live.verify import compact, dispatch_window
from experiments.e0 import verify as e0
from experiments.eta.config import WAVES, inputs as eta_inputs
from experiments.eta_live.package import ROOT, ORDERS, extend
from experiments.information.verify import H, Quote, project
from experiments.revision.verify import compare as price_history
from experiments.q32.verify import pair
from experiments.q3_joint.verify import (
    find,
    get,
    grouped,
    only,
    records,
    rows,
    seconds,
    stream,
)

ARCHIVE = ROOT.parent / "outputs/CCLD-ETA-Live"
TARGET = ROOT / "results/eta-live"
MS = e0.MS
TIMES = (30, e0.WINDOW, 45)


def signals(prefix, at, current, old, until):
    """Last completed cycle and earliest eligible inspection known at dispatch."""
    starts, state, reviews, bound = {}, {}, {}, set()
    cycle = 0
    for line in prefix.splitlines():
        if "SOP_ASYNC " not in line:
            continue
        kind = line.split("SOP_ASYNC ", 1)[1].split()[0]
        if kind not in ("state", "review", "return_clock", "standby", "settle"):
            continue
        (r,) = records(line, kind)
        node = r.get("node")
        if kind == "standby" and r["action"] == "CONSENT":
            bound.add(node)
        if kind == "settle":
            bound.discard(r["borrowed"])
        if kind == "state":
            assert state.get(node, "NORMAL") == r["before"]
            state[node] = r["after"]
            reviews.pop(node, None)
        if kind == "review":
            assert state[node] == "CHECKING"
            reviews[node] = int(r["due_ms"])
        if kind == "return_clock":
            tick = int(r["ms"])
            if r["event"] == "start":
                assert node not in starts and state[node] == "SUSPECT"
                starts[node] = tick
            else:
                start = starts.pop(node)
                if r["event"] == "pass":
                    assert state[node] == "READY" and tick >= start
                    cycle = tick - start
    # Both jobs use the same homogeneous partition. The old host is the
    # running job's ordinary second host, not an outstanding private loan.
    assert state[current] == "READY" and current not in bound
    assert state.get(old, "NORMAL") == "NORMAL" and old not in bound
    candidates = []
    for node, status in state.items():
        if node in bound or node == current or status not in ("CHECKING", "SUSPECT"):
            continue
        if node in reviews:
            due, source = reviews[node], "review"
        elif cycle and node in starts:
            due, source = starts[node] + cycle, "history"
        else:
            continue
        if at < due < until:
            candidates.append((due - at, node, source))
    return cycle, min(candidates, default=(0, "none", "none"))


def millis(us):
    return (us + 999) // 1000


def completion_times(q, age_ms):
    assert age_ms >= 0
    elapsed = age_ms * 1000 // q.stay_us
    move = q.pause_ms + millis((q.remaining + q.replay) * q.fast_us)
    stay = millis(max(q.remaining - elapsed, 0) * q.stay_us)
    return move, stay


def estimate(prefix, at, node, hist, cap, old, budget, default, *, ordinary_key="d"):
    """Neither forced order, future PASS times nor later checkpoints enter the choice."""
    prices = records(prefix, "price")
    last = prices[-1]
    until = int(prices[0]["ms"]) + budget
    basis = int(last["basis_ms"])
    assert basis <= int(last["ms"]) <= at < until
    cycle, (eta, nxt, source) = signals(prefix, at, node, old, until)
    q = Quote.parse(last)

    def wait(delay):
        options = [eta] if eta else []
        if cycle:
            options.append(delay + cycle)
        return min(options, default=0)

    move, stay = completion_times(q, at - basis)
    ordinary = hist["boot_ms"] + millis(cap * hist["ordinary_us"])
    wait_d = wait(q.pause_ms + millis(q.fast_us))
    wait_a = wait(ordinary)
    a_first = max(move, wait_d + ordinary) if wait_d else 0
    later = min(stay, wait_a + move) if at + wait_a < until else stay
    d_first = max(ordinary, later) if wait_a else 0
    pick = default
    if a_first and d_first and a_first != d_first:
        pick = "a" if move < stay and a_first < d_first else ordinary_key
    return pick, dict(
        next=nxt,
        source=source,
        eta=eta,
        cycle=cycle,
        wait_d=wait_d,
        wait_a=wait_a,
        move_ms=move,
        stay_ms=stay,
        ordinary_ms=ordinary,
        a_first=a_first,
        d_first=d_first,
    )


def decisions(
    arm, ctrl, ids, hist, log, cfg, begin, arrivals, *, single=True, policy=None
):
    labels = {v: k for k, v in ids.items()} | {"0": None}
    mode = {"F": 0, "E": 2}[arm[1]] if policy is None else 2
    result = []
    for event in records(ctrl, "compare"):
        at, node = int(event["ms"]), event["node"]
        move, ordinary, actual = (
            labels[event[k]] for k in ("move", "ordinary", "winner")
        )
        prefix, after = ctrl.split(f"SOP_ASYNC compare ms={at} node={node} ")
        assert move in (None, "a") and (move or ordinary)
        assert int(event["window"]) == H and int(event["ready"]) > int(event["guard"])
        if ordinary:
            assert arrivals[ordinary] // MS <= at
        cap = cfg["arrivals"][ordinary][1] if ordinary else 0
        work = min(cap, max(0, H - hist["boot_ms"]) * 1000 // hist["ordinary_us"])
        gain = e0.priced_gain(prefix, log, event, hist, cap) if move else 0
        assert (gain, work) == (int(event["gain"]), int(event["work"]))
        pick = baseline = move if gain > work else ordinary
        extra = {}
        one_slot = int(event["ready"]) == 1 + int(event["guard"])
        if single and move and ordinary:
            assert ordinary == "d" and one_slot
        # A caller may resolve a dispatch before the completion-time comparison.
        # Replay all receipts, prices and grants identically in either case.
        if policy is not None:
            pick, extra = policy(prefix, event, move, ordinary, baseline)
        if move and ordinary and one_slot and (policy is None or pick is None):
            before, _ = prefix.split(f"SOP_ASYNC orders ms={at} node={node} ")
            (quoted,) = records(prefix[len(before) :], "orders")
            old = only(log, "move")["source"]
            predicted, fields = estimate(
                before, at, node, hist, cap, old, 60000, baseline, ordinary_key=ordinary
            )
            assert predicted in (move, ordinary)
            if mode == 2:
                pick = predicted
            expected = dict(fields, mode=mode, baseline=ids[baseline], chosen=ids[pick])
            assert all(quoted[k] == str(v) for k, v in expected.items()), (
                quoted,
                expected,
            )
            extra.update(fields, predicted=predicted)
        assert pick and pick == actual
        # Bind the comparison to the immediately following assignment on this node.
        suffix = after.split("SOP_ASYNC compare ", 1)[0]
        if pick == "a":
            (offer,) = [
                r
                for r in grouped(suffix, "decision", ids[pick])
                if r["status"] == "OFFER"
            ]
            assert (
                offer["node"] == node
                and offer["request"] == records(prefix, "price")[-1]["request"]
            )
        else:
            (grant,) = grouped(suffix, "lend", ids[pick])
            assert grant["node"] == node and int(grant["ms"]) == at
        result.append(
            dict(
                s=seconds(at * MS - begin),
                ms=at,
                node=node,
                move=move,
                ordinary=ordinary,
                work=work,
                gain=gain,
                baseline=baseline,
                winner=actual,
                protected=int(event["guard"]),
                **extra,
            )
        )
    count = len(records(ctrl, "orders"))
    assert count == sum("predicted" in r for r in result)
    if single:
        assert count == 1
    return result


def inspections(events, ctrl):
    """Match issued inspections to completed tests by generation, not return order."""
    checks, tests = find(events, "check"), find(events, "test")
    by_id = {t["generation"]: t for t in tests}
    assert len(by_id) == len(tests) == len(checks)
    last = 0
    for issued, forecast in zip(checks, records(ctrl, "review"), strict=True):
        gen = issued["generation"]
        assert gen > last
        last = gen
        test = by_id.pop(gen)
        assert issued["node"] == test["node"] == forecast["node"]
        assert issued["delay"] == int(forecast["expected_ms"])
        due = int(forecast["due_ms"])
        assert gen <= due - issued["delay"] <= issued["mono"] // MS
        assert test["mono"] > issued["mono"] and test["mono"] // MS >= due
    assert not by_id
    # Initial public standby passes before the workload starts.
    assert ["v0010", *(t["node"] for t in tests)] == [
        x["node"]
        for x in records(ctrl, "state")
        if x["reason"] == "PASS" and x["after"] == "READY"
    ]
    # Ordinary loans and unverified releases also require inspection, but
    # only a VERIFIED retirement can seed a measured turnover interval.
    pending, expected = set(), []
    for state in records(ctrl, "state"):
        node = state["node"]
        if state["before"] == "VERIFIED" and state["after"] == "SUSPECT":
            assert node not in pending
            expected.append((node, "start"))
            pending.add(node)
        if node in pending and state["reason"] == "PASS":
            expected.append((node, "pass"))
            pending.remove(node)
    assert not pending
    assert expected == [(r["node"], r["event"]) for r in records(ctrl, "return_clock")]


def handover(d, w, arm, ctrl, ref):
    """Follow the same request from CM publication to the first new update."""
    a = d / "a"
    init = get(a / "allocation.json")
    assert init["budget_ms"] == 60000 and init["hosts"] == ["v0001", "v0002"]
    gated = arm[0] == "p"
    assert init["withhold"] == gated
    log = rows(a / "capacity.jsonl")
    request = only(log, "move")["request"]
    rid = request["request_id"]
    assert request["job_id"] == init["job"] == w["ids"]["a"]
    plan = get(a / "cm-plan.json")
    assert init["attempt"] == request["attempt"] == plan["attempt"]
    assert init["epoch"] == request["epoch"] == plan["epoch"]
    native = grouped(ctrl, "decision", init["job"])
    assert all(r["request"] == rid for r in native)
    pre = get(a / "done-0.json")["step"]
    assert pre == get(a / "done-1.json")["step"]
    written = range(8, pre + 1, 8)
    unpublished = [i for i in written if gated and 72 < i < 168]
    assert get(a / "saved.json") == max(i for i in written if i not in unpublished)
    assert (a / "unpublished.json").exists() == bool(unpublished)
    if unpublished:
        assert get(a / "unpublished.json") == max(unpublished)
    # Some extra CM messages can race with a grant. Only accepted prices
    # enter the controller prefix. Trace each back to the sender in order.
    sent = iter(x for x in log if x["event"] in ("move", "refresh"))
    updates = pair(a, ref)
    checkpoint = 0
    for p in records(ctrl, "price"):
        q = Quote.parse(p)
        step = int(p["step"])
        assert step + q.remaining == init["updates"]
        assert checkpoint <= step - q.replay <= pre
        checkpoint = step - q.replay
        assert checkpoint in written and checkpoint not in unpublished
        work = dict(update=step, **vars(q))
        receipt = next(x for x in sent if x["work"] == work)
        assert receipt["request"] == request and p["request"] == rid
        assert updates[step] // MS <= int(p["ms"]) <= receipt["mono"] // MS

    if not w["optional"]["changed"]:
        assert not list(a.glob("handover-*.json"))
        assert not (a / "next/allocation.json").exists()
        assert not any(
            find(log, stage) for stage in ("approved", "activate", "move_delivery")
        )
        assert plan["action"] == "CONTINUE" and plan["target"] == init["hosts"]
        assert (
            pre == init["updates"] and only(log, "complete")["epoch"] == init["epoch"]
        )
        assert only(log, "cancel")["request"] == rid
        assert [r["status"] for r in native] == ["QUEUED", "NO_CAPACITY"]
        assert native[-1]["reason"] == "cancelled"
        return None, None, None

    assert list(a.glob("handover-*.json")) == [a / f"handover-{rid}.json"]
    identity = (
        "job",
        "attempt",
        "epoch",
        "request",
        "action",
        "reason",
        "scope",
        "original",
        "target",
        "from_step",
    )
    assert get(a / f"handover-{rid}.json") == {k: plan[k] for k in identity}
    alloc = get(a / "next/allocation.json")
    assert alloc["request"] == plan["request"] == rid
    assert alloc["attempt"] == plan["attempt"]
    assert plan["epoch"] == alloc["epoch"] - 1
    assert [r["status"] for r in native] == ["QUEUED", "OFFER", "DELIVERED", "VERIFIED"]
    assert all(r["node"] == alloc["hosts"][1] for r in native[1:])
    cp = alloc["checkpoint"]
    assert cp >= checkpoint
    assert (
        cp in written
        and cp not in unpublished
        and pre - cp == w["optional"]["replayed"]
    )
    for rank in (0, 1):
        restored = only(rows(a / f"next/worker-{rank}.jsonl"), "restored")
        assert restored["step"] == cp and restored["state"] == ref[cp]["state"]

    return cp, pre, only(log, "activate")["mono"]


def second_dispatch(ctrl, x, y):
    """A passing node may still be protected. Keep the two clocks separate."""
    if not y:
        return dict(
            second_stock_ms=None,
            second_guard_wait_ms=None,
            second_ready_count=None,
            second_guard=None,
        )
    before = ctrl.split(f'SOP_ASYNC compare ms={y["ms"]} node={y["node"]} ')[0]
    tail = before.rsplit(
        f'SOP_ASYNC state node={y["node"]} before=CHECKING after=READY ', 1
    )[1]
    assert tail.startswith("owner=0 reason=PASS")
    stocks = records(tail, "stock")
    first, last = stocks[0], stocks[-1]
    assert int(last["spare"]) > 0 and int(last["guard"]) == y["protected"]
    ready = int(first["ms"])
    assert x["ms"] <= ready <= int(last["ms"]) <= y["ms"]
    # First inventory snapshot with unprotected capacity after this PASS.
    free = next(int(s["ms"]) for s in stocks if int(s["spare"]) > 0)
    return dict(
        second_stock_ms=ready - x["ms"],
        second_guard_wait_ms=free - ready,
        second_ready_count=int(first["ready"]),
        second_guard=int(first["guard"]),
    )


def optional_again(ctrl, x, y, job):
    """Look for the first later surplus even when no second dispatch exists."""
    blank = dict(
        next_surplus_ms=None,
        next_step=None,
        next_cp=None,
        next_gain=None,
        next_move_ms=None,
        next_stay_ms=None,
    )
    if x["winner"] != "d":
        return blank
    before, later = ctrl.split(f'SOP_ASYNC compare ms={x["ms"]} node={x["node"]} ')
    last = records(before, "price")[-1]
    for line in later.splitlines():
        if grouped(line, "decision", job):
            break
        for p in records(line, "price"):
            last = p
        for s in records(line, "stock"):
            if int(s["spare"]) == 0:
                continue
            at = int(s["ms"])
            q = Quote.parse(last)
            age = at - int(last["basis_ms"])
            gain = project(q.summary(), age)
            move, stay = completion_times(q, age)
            if y and at == y["ms"]:
                assert y["gain"] == gain
            # A positive count here only describes inventory. The final
            # grant still depends on ownership and job eligibility.
            return dict(
                next_surplus_ms=at - x["ms"],
                next_step=int(last["step"]),
                next_cp=int(last["step"]) - q.replay,
                next_gain=gain,
                next_move_ms=move,
                next_stay_ms=stay,
            )
    return blank


def comparison(d, w, arm, ref):
    opening, x, *tail = w["decisions"]
    assert opening["winner"] == "b" and opening["move"] is None
    assert x["move"] == "a" and x["ordinary"] == "d"
    if w["optional"]["changed"]:
        (y,) = tail
        assert {x["winner"], y["winner"]} == {"a", "d"} and not (
            y["move"] and y["ordinary"]
        )
    else:
        assert x["winner"] == "d" and not tail
        y = None
    ctrl = (d / "controller.log").read_text()
    events = rows(d / "events.jsonl")
    inspections(events, ctrl)
    (obs,), _ = price_history(ctrl)
    assert obs["current"] == x["gain"] == obs["recorded"]
    assert obs["at_ms"] == x["ms"]
    prices = records(ctrl, "price")
    p = prices[obs["prices"] - 1]
    cp, pre, activated = handover(d, w, arm, ctrl, ref)
    assert cp is None or obs["latest_cp"] <= cp
    d_grant = x if x["winner"] == "d" else y
    assert d_grant["node"] == w["normal"]["d"]["node"]
    post = pair(d / ("a/next" if y else "a"), ref)
    d_steps = e0.ordinary(d / "d", ref)
    end_d = d_steps[-1]
    native = e0.target(events, "ordinary_start", "d")["mono"]
    assert d_grant["ms"] * MS <= native < d_steps[0]
    origin = get(d / "window.json")["start_ns"]
    end_a = post[max(post)]
    if y:
        assert pre < max(post) and post[pre + 1] > activated
    at = x["ms"]
    predicted = x[x["winner"] + "_first"]
    second = x["wait_d" if x["winner"] == "a" else "wait_a"]
    elapsed = round((max(end_a, end_d) - at * MS) / MS, 3)
    assert elapsed > 0 and (not y or elapsed > y["ms"] - at > 0)
    # Compare forecasts only with the executed order. A later dispatch
    # can use a different node than the one initially under inspection.
    passed = None
    if x["next"] != "none":
        passed = next(
            int(r["ms"]) - at
            for r in records(ctrl, "return_clock")
            if r["event"] == "pass" and r["node"] == x["next"] and int(r["ms"]) > at
        )
    return dict(
        scenario="long_review" if arm.startswith("l") else w["name"],
        policy={"F": "fixed12", "E": "finish"}[arm[1]],
        withheld=arm[0] == "p",
        dispatch_s=x["s"],
        first_cp=obs["first_cp"],
        latest_cp=obs["latest_cp"],
        latest_step=int(p["step"]),
        age_ms=at - int(p["basis_ms"]),
        prices=obs["prices"],
        gain=x["gain"],
        work=x["work"],
        baseline=x["baseline"],
        predicted=x["predicted"],
        winner=x["winner"],
        first_node=x["node"],
        second_node=y["node"] if y else None,
        **{
            key: x[key]
            for key in (
                "next",
                "source",
                "eta",
                "cycle",
                "wait_d",
                "wait_a",
                "move_ms",
                "stay_ms",
                "ordinary_ms",
                "a_first",
                "d_first",
            )
        },
        actual_pass_ms=passed,
        **second_dispatch(ctrl, x, y),
        **optional_again(ctrl, x, y, w["ids"]["a"]),
        predicted_second_ms=second or None,
        actual_second_ms=y["ms"] - at if y else None,
        predicted_pair_ms=predicted or None,
        actual_pair_ms=elapsed,
        pair_error_ms=round(elapsed - predicted, 3) if predicted else None,
        loaded_cp=cp,
        retired_step=pre,
        replayed=pre - cp if y else 0,
        activate_s=seconds(activated - origin) if y else None,
        beyond_s=seconds(post[pre + 1] - origin) if y else None,
        d_grant_to_native_ms=round((native - d_grant["ms"] * MS) / MS, 3),
        d_native_to_first_ms=round((d_steps[0] - native) / MS, 3),
        d_grant_to_finish_ms=round((end_d - d_grant["ms"] * MS) / MS, 3),
        d_finish_s=seconds(end_d - origin),
        pair_finish_s=seconds(max(end_a, end_d) - origin),
        moved=w["optional"]["changed"],
        withdrawn_s=w["optional"].get("withdrawn_s"),
        reason=w["optional"].get("reason"),
    )


def long_delay(item, events, expected):
    """Only the first inspection of C's returned v0009 gets a long deadline."""
    finished = e0.target(events, "finished", "c")["mono"]
    after = next(
        x
        for x in find(events, "check")
        if x["node"] == "v0009" and x["mono"] > finished
    )
    if item["mono"] == after["mono"]:
        assert expected == 3900
        return 14000
    return expected


def checked_build(p, order, check, customize):
    result = e0.audited_group(p, order, check, customize, archive_only=not check)
    log = (p / "control.log").read_text()
    assert "PROBE_ACCOUNTED" in log and log.count("No KFD PIDs currently running!") == 2
    assert "CPU_ONLY_STEP" in (p / "job.log").read_text()
    assert (
        (p / "accounting.txt")
        .read_text()
        .strip()
        .endswith("|cpu=12,mem=32G,node=1|0:0")
    )
    build = (result / "build-run.log").read_text().splitlines()
    assert [l for l in build if l.startswith("START ")] == ["START calibrate"] + [
        "START " + a for a in order
    ]
    assert (
        build.count("BUILD_OK") == 1 and build.count("ASYNC_COMPLETE") == len(order) + 1
    )
    ref = e0.reference(0)
    hist = e0.calibration(result / "calibrate", ref)
    return result, ref, hist


def checked_controller(path, arm, hard):
    d = path / "w0"
    (sequence,) = (path / "sequence").read_text().splitlines()
    assert sequence.split()[:3] == ["WAVE", arm, "w0"]
    ctrl = (path / "controller.log").read_text()
    assert (d / "controller.log").read_text() in ctrl
    assert records(ctrl, "online") == [dict(width=str(e0.WIDTH), fixed="1")]
    (config,) = records(ctrl, "config")
    assert config["budget"] == "2" and config["guard"] == "1"
    assert not records(ctrl, "e0") and not records(ctrl, "forecast")
    stream(ctrl, expected=hard)
    assert (path / "limits").read_text().strip() == "2 1 adaptive"
    return d, ctrl


def block(i, check=False):
    order = ORDERS[i]
    p = ARCHIVE / f"round{i}"
    result, ref, hist = checked_build(p, order, check, lambda kit, _: extend(kit, i))
    cfg = eta_inputs("w0" if i <= 2 else "w3", dict(replace=3277, shrink=150))
    cfg["scene"] = "w0"
    if i <= 2:
        cfg["arrivals"] = dict(b=[400, 46], d=[1900, 80])
    trials = {}
    for arm in order:
        d, ctrl = checked_controller(result / arm, arm, 2)
        slow = arm.startswith("l")
        w = e0.wave(
            d,
            arm,
            cfg,
            hist,
            ref,
            audit=decisions,
            review_delay=long_delay if slow else None,
        )
        assert w["review_ms"].get("14000", 0) == int(slow)
        if slow:
            assert i in (3, 4) and w["hard"]["c"]["node"] == "v0009"
        w["comparison"] = comparison(d, w, arm, ref)
        w["dispatch_window"] = dispatch_window(d, w, ref, cfg)
        trials[arm] = w
    return dict(order=list(order), calibration=hist, trials=trials)


def summarize(waves):
    delays = [
        w["comparison"]["actual_second_ms"] for w in waves if w["optional"]["changed"]
    ]

    def avg(f):
        return round(mean(f(w) for w in waves), 4)

    summary = e0.summarize(waves)
    summary["total_rechecks_by_delay_ms"] = {
        str(t): sum(w["review_ms"].get(str(t), 0) for w in waves)
        for t in (750, 3900, 14000)
    }
    return dict(
        **summary,
        mean_elapsed_pair_ms=avg(lambda w: w["comparison"]["actual_pair_ms"]),
        second_dispatches=len(delays),
        mean_second_ms=round(mean(delays), 4) if delays else None,
        mean_d_wait_s=avg(lambda w: w["normal"]["d"]["wait_s"]),
        mean_net_pair_12=avg(lambda w: w["dispatch_window"]["pair_net"]),
        mean_net_all_12=avg(lambda w: w["dispatch_window"]["all_net"]),
        samples_s_by_window={
            t: avg(lambda w: w["cumulative_steps"][t] * e0.BATCH / t) for t in TIMES
        },
    )


def normalized_manifest(folder, i):
    """Allow only the exact arm order, arrival schedule and one inspection override."""
    hashes = {
        f: h
        for h, f in (
            line.split("  ", 1)
            for line in (folder / "kit.sha256").read_text().splitlines()
        )
    }
    changes = {
        "cluster/isolated.sh": [
            ("trials=(calibrate " + " ".join(ORDERS[i]) + ")", "trials=(calibrate)")
        ],
        "cluster/config.py": [(f"ARMS = {ORDERS[i]!r}", "ARMS = ()")],
    }
    if i <= 2:
        changes["cluster/config.py"].append(("d=[1900, 80]", "d=[1900, 24]"))
    else:
        review = next(w for w in WAVES if w["name"] == "review")
        changes["cluster/config.py"].append((f"WAVES = ({review!r},)\n\n", ""))
        changes["tests/workloads.py"] = [
            (
                '    slow_return = __import__("os").environ["E0_ARM"].startswith("l")\n',
                "",
            ),
            ("nonlocal origin, slow_return", "nonlocal origin"),
            (
                '                if slow_return and host == "v0009" and "c" in finished and not initial:\n'
                "                    delay = 14000\n"
                "                    slow_return = False\n",
                "",
            ),
        ]
    with tarfile.open(folder / "inputs.tgz") as src:
        for file, edits in changes.items():
            text = src.extractfile(file).read().decode()
            for before, after in edits:
                assert text.count(before) == 1
                text = text.replace(before, after)
            hashes[file] = hashlib.sha256(text.encode()).hexdigest()
    return hashes


def report(indices, check=False):
    blocks, summary = {}, {}
    common = versions = None
    for i in indices:
        if i % 2 == 0:
            assert [k[:2] for k in ORDERS[i]] == [
                k[:2] for k in reversed(ORDERS[i - 1])
            ]
        name = f"round{i}"
        blocks[name] = block(i, check)
        shared = normalized_manifest(ARCHIVE / name, i)
        installed = (ARCHIVE / name / "result/versions.txt").read_bytes()
        if common is None:
            common, versions = shared, installed
        assert versions == installed
        assert shared == common, sorted(
            f for f in shared.keys() | common.keys() if shared.get(f) != common.get(f)
        )
        for arm, w in blocks[name]["trials"].items():
            key = w["comparison"]["scenario"] + "_" + arm[:2]
            summary.setdefault(key, []).append(w)
    return dict(
        window_s=e0.WINDOW,
        samples_per_update=e0.BATCH,
        competitor="d",
        blocks=blocks,
        summary={k: summarize(v) for k, v in sorted(summary.items())},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rounds", type=int, choices=tuple(ORDERS), default=len(ORDERS))
    group.add_argument(
        "--block",
        type=int,
        choices=tuple(ORDERS),
        help="Verify a single block without writing",
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    if args.block and args.write:
        parser.error("Use --rounds to write a prefix of the ordered blocks")
    indices = [args.block] if args.block else range(1, args.rounds + 1)
    result = report(indices, args.check_sources)
    table = compact(result)
    if not args.block:
        for ext, contents in [
            (".json", json.dumps(result, indent=2) + "\n"),
            (".csv", table),
        ]:
            target = TARGET.with_suffix(ext)
            if args.write:
                target.write_text(contents)
            elif args.rounds == len(ORDERS):
                assert target.read_text() == contents
    print(table)
