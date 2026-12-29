"""Control a private pair of CPU trainers on a synthetic site.

Use one new directory and Python process per case. A failure kills only the
second child owned by this process. No job policy or target is injected.
"""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
import logging
from pathlib import Path
import secrets
import time
from tools import replay_cm as r
from experiments.job_cycle.cases import CASES, DECLINED
from experiments.job_cycle.controller import controller

from adapters.coordination import Coordination
from adapters.inspection import JobCheck
from adapters.metastack.operations import SiteReview, read_assistance
from adapters.metastack.health import inspect_referral
from experiments.q32.local_execution import staged_workers


def checkpoint(m, label, step):
    inbox = m.ctx.sop_inbox
    m.event_bus.publish(
        r.Event(
            r.EventType.LOG_MONITOR,
            dict(
                **inbox.binding,
                type="checkpoint_" + label,
                iteration=step,
                path=str(inbox.view.checkpoint),
            ),
        )
    )


def run(folder, case):
    source = r.OUTPUT / "CCLD-Equal/live/result/both-D-1/a"
    init = dict(
        r.read(source / "allocation.json"),
        attempt=secrets.token_hex(12),
        updates=160,
        delay_ms=0,
    )
    replaces = case in ("lost", "ack_lost", "ack_missing", "review")
    inspection = []
    answers = []
    needs = replaces or case in DECLINED
    hosts, spare = init["hosts"], "v0003"
    folder.mkdir(parents=True)
    meta = dict(
        r.read(source / "manifest.json"),
        attempt=init["attempt"],
        checkpoint=str(folder / "checkpoints"),
    )
    domain = r.read(source / "domain.json")
    r.create_inbox(folder, meta, domain)
    r.put(folder / "allocation.json", init)
    site = r.Site(hosts, hosts, [*hosts, spare])
    job = r.manager(folder, site)
    p = job.ctx.sop_planner
    all_procs = []
    with staged_workers(folder), controller(folder, site, init) as (api, port), closing(
        Coordination(p, port, init["job"], budget_ms=init["budget_ms"])
    ) as s:
        import pair

        old = pair.spawn(folder)
        all_procs.extend(old)
        new = []

        def membership(job_id):
            # The requester consults the synthetic scheduler, never the job
            # answer, for the registration and the current allocation.
            info, members = api.inspect(job_id)
            assert info["JobId"] == init["job"] and info["Restarts"] == "0"
            return (job_id, init["attempt"], init["epoch"]), members

        def retire(action):
            assert all(proc.poll() is not None for proc in old)
            ids = [r.lines(folder / f"events/{i}.jsonl")[0] for i in range(2)]
            assert [x["pid"] for x in ids] == [proc.pid for proc in old]
            assert [x["instance"] for x in ids] == action["old_instances"]
            return action["old_instances"]

        def launch(action):
            nxt = folder / "next"
            new.extend(pair.launch_new(folder, action, init["updates"]))
            all_procs.extend(new)
            (nxt / "watch").mkdir()
            r.put(
                nxt / "manifest.json",
                dict(meta, epoch=action["epoch"], resume_step=action["checkpoint"],
                     **({"restart": action["restart"]} if "restart" in action else {})),
            )
            r.put(nxt / "domain.json", domain)
            proof = pair.wait(nxt, new, "proof")
            assert all(
                row["request"] == action["request"]
                and row["pid"] == new[i].pid
                and row["step"] == action["checkpoint"] + 1
                for i, row in enumerate(proof)
            )
            fresh = r.manager(nxt, site)
            for i, row in enumerate(proof):
                loaded = r.lines(nxt / f"worker-{i}.jsonl")[0]
                saved = next(
                    x
                    for x in r.lines(folder / f"worker-{i}.jsonl")
                    if x.get("step") == action["checkpoint"]
                )
                assert (
                    loaded["event"] == "restored" and loaded["state"] == saved["state"]
                )
            checkpoint(fresh, "loaded", action["checkpoint"])
            r.tick(fresh)
            return (
                proof[0]["request"],
                fresh.ctx.sop_inbox,
                {x["rank"]: x["state"] for x in proof},
            )

        try:
            pair.wait(folder, old, "ready")
            r.tick(job)
            s.bind_checkpoint(retire, launch)
            s.enable_execution()
            if case == "inquiry":
                check = SiteReview("maintenance")
                p.site_check = JobCheck(folder)
                target = {port.scope: (folder, hosts[0])}
                check.revise(1, target)
                r.tick(job)
                answers.append(check.status(port.scope, membership))
                assert answers[-1]["use"] == "training"
                assert answers[-1]["progress"] == "unconfirmed"
            r.put(folder / "window.json", {})
            end = time.monotonic() + 20
            saved = folder / "saved.json"
            while not saved.exists() or r.read(saved) < 24:
                if time.monotonic() > end or any(
                    proc.poll() is not None for proc in old
                ):
                    raise RuntimeError("peer did not checkpoint")
                time.sleep(0.002)
            if case in ("clean", "inquiry"):
                done = pair.joined(folder, old)
                plan, _ = r.tick(job)
                assert (
                    plan["action"] == "CONTINUE"
                    and not p.reports.last
                    and not p.assistance.last
                )
                if case == "inquiry":
                    answers.append(check.status(port.scope, membership))
                    assert answers[-1]["progress"] == "advanced"
                    # Identical workers and placement, fresh question. Old
                    # progress is not a response to the new maintenance round.
                    check.revise(2, target)
                    assert check.status(port.scope, membership)["use"] == "unknown"
                    r.tick(job)
                    answers.append(check.status(port.scope, membership))
                    assert answers[-1]["progress"] == "unconfirmed"
                    assert answers[-1]["common"] == answers[-2]["common"] == 160
                    assert not api.events and not s.activated
            else:
                old[1].terminate()
                for proc in old:
                    assert proc.wait(20) != 0
                # Only publish a save once both step streams have reached it.
                r.tick(job)
                if case != "unusable":
                    checkpoint(job, "saved", r.read(saved))
                for i, proc in enumerate(old):
                    path = folder / f"events/{i}.jsonl"
                    r.append(
                        path,
                        dict(
                            r.lines(path)[0],
                            kind="process_exit",
                            code=proc.returncode,
                            observed_mono_ns=time.monotonic_ns(),
                        ),
                    )
                if case == "review":
                    # A failed local check while the native allocation is intact
                    # is not permission to replace the host or probe it in use.
                    host = hosts[1]
                    site.passed.remove(host)
                    site.failed.add(host)
                    decision, _ = r.tick(job)
                    assert decision["reason"] == "reconcile_allocation"
                    assert (
                        not s.need
                        and not p.reports.last
                        and p.assistance.last.state == "open"
                    )
                    detector = r.Site([], [])
                    inspection.append(inspect_referral(api, detector, host))
                    assert inspection == ["busy"] and detector.probes == 0
                    p.refresh = True
                if needs:
                    api.exchange("lost")
                api.drop_ack = {"ack_lost": "after", "ack_missing": "before"}.get(case)
                for i in range(6):
                    try:
                        plan, _ = r.tick(job)
                    except ValueError as exc:
                        if case != "ack_missing" or "commit not accepted" not in str(
                            exc
                        ):
                            raise
                        plan = p.previous
                        assert s.hold["reason"] == "unconfirmed_completion"
                        assert s.hold["first"] == s.resumption
                        for _ in range(2):
                            assert r.tick(job)[1] == "NONE"
                        break
                    if i == 0 and needs:
                        assert s.need and not s.delivery and not p.reports.last
                        assert api.exchange("read")["mailbox"].startswith("QUEUED:")
                        api.exchange("expire" if case == "exhausted" else "inspect")
                        if case == "expired":
                            assert api.exchange("read")["mailbox"].startswith("OFFER:")
                            api.exchange("expire")
                    if s.proof or (
                        p.assistance.last and p.assistance.last.state == "open"
                    ):
                        break
                if case == "unusable" or case in DECLINED:
                    assert not s.proof and not p.reports.last
                    assert p.assistance.last.reason == (
                        "no_recovery_point"
                        if case == "unusable"
                        else "capacity_" + DECLINED[case]
                    )
                    if case in DECLINED:
                        assert s.hold["site_reason"] == DECLINED[case]
                    done = None
                else:
                    if case == "ack_missing":
                        assert not s.proof and s.resumption and s.hold
                        assert len(new) == 2 and not api.drop_ack
                    else:
                        assert s.proof and s.proof["digests_checked"] and not s.hold
                    assert p.reports.last.result == "resumed"
                    done = pair.joined(folder / "next", new)
            for stream in (p.assistance, p.reports):
                if stream.future:
                    stream.future.result(timeout=5)
                assert not stream.pending
            if case == "review":
                # The new generation is running. The original node still needs
                # site evidence. Missing, negative and new positive probes differ.
                assert p.assistance.last.state == "withdrawn"
                assert port.disposition(host, p.reviews[host]["ticket"]) == "CHECKING"
                inspection.append(inspect_referral(api, detector, host))
                detector.failed.add(host)
                inspection.append(inspect_referral(api, detector, host))
                api.exchange("node2 SOP2:CHECK")
                detector.failed.clear()
                detector.passed.add(host)
                inspection.append(inspect_referral(api, detector, host))
                assert inspection == ["busy", "unknown", "QUARANTINED", "NORMAL"]
                assert port.disposition(host, p.reviews[host]["ticket"]) == "NORMAL"
            native = api.exchange("read")
            commands = [x["command"] for x in api.events]
            submitted = sum(cmd.startswith("SOP3:NEED:") for cmd in commands)
            assert submitted == int(needs)
            assert api.ack_attempts == int(replaces) and not api.drop_ack
            assert sum(cmd.startswith("ACK2:") for cmd in commands) == int(
                replaces and case != "ack_missing"
            )
            assert sum(cmd.startswith("SOP3:REVIEW:") for cmd in commands) == int(
                case == "review"
            )
            assert native["notifications"] == int(replaces or case == "crash")
            assert native["recipient"] == native["notifications"]
            assert ("SOP3:HELP:" in native["advisory"]) == (
                case in ("unusable", "ack_missing", "review") or case in DECLINED
            )
            assert read_assistance(api, port.scope) == p.assistance.last
            if replaces:
                assert (
                    native["mailbox"]
                    == ("DELIVERED:" if case == "ack_missing" else "VERIFIED:")
                    + s.resumption["request"]
                    + ":"
                    + spare
                )
            if done:
                assert all(d["step"] == init["updates"] for d in done)
            record = dict(
                case=case,
                decision=plan["action"],
                reason=plan["reason"],
                checks=site.probes,
                inspection=inspection,
                answers=answers,
                submitted=submitted,
                mailbox=native["mailbox"],
                notifications=native["notifications"],
                allocation=site.assigned,
                exited=[proc.returncode for proc in old],
                proof=s.proof,
                resumption=s.resumption,
                acknowledgement_attempts=api.ack_attempts,
                operation=asdict(p.reports.last) if p.reports.last else None,
                assistance=asdict(p.assistance.last) if p.assistance.last else None,
                final=done[0]["step"] if done else None,
                state=done[0]["state"] if done else None,
            )
            r.put(folder / "verification.json", record)
            print(json.dumps(record))
        finally:
            for child in all_procs:
                if child.poll() is None:
                    child.kill()
                child.wait(15)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("case", choices=CASES)
    args = cli.parse_args()
    logging.disable(logging.INFO)
    run(args.folder.resolve(), args.case)
