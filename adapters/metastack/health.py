"""Private controller health checks. Job reports evidence; only the site tests it."""

import re
import subprocess
from adapters.resources import inspect_hosts


def _node(site, name):
    if not re.fullmatch(r"v[0-9]{4}", name):
        raise ValueError("outside the private partition")
    node = site.fields(site.run("scontrol", "-d", "-o", "show", "node", name))
    if node["NodeName"] != name:
        raise ValueError("foreign node record")
    return node


def _read(node, ticket):
    words = node.get("Comment", "").split("/")
    if (
        (len(words) < 4 or (len(words) - 4) % 3)
        or words[0] != "SOP2"
        or words[3] != ticket
    ):
        return None
    if not words[2].isdecimal() or words[1] not in (
        "VERIFIED",
        "IN_USE",
        "READY",
        "CHECKING",
        "SUSPECT",
        "NORMAL",
        "QUARANTINED",
    ):
        raise ValueError("malformed inspection record")
    return words[1], int(words[2])


def _finding(finding):
    if finding is None:
        return ""
    hint = f"/{finding['kind']}/{finding['device'] or '-'}/{finding['observed_ns']}"
    if not re.fullmatch(r"/[a-z_]{1,32}/[a-zA-Z0-9_.:-]{1,48}/[0-9]{1,20}", hint):
        raise ValueError("malformed device evidence")
    return hint


def refer(channel, name, owned, ticket, finding=None):
    """Owner may request review, never set its outcome. Preserve the capacity mailbox."""
    site = channel.s
    state = channel.verify(sorted(owned))
    node = _node(site, name)
    hint = _finding(finding)
    if name not in owned or not re.fullmatch("[0-9a-f]{16}", ticket):
        raise ValueError("unscoped review")

    def matches():
        if _read(node, ticket) is None:
            return False
        if not hint:
            return True
        return any(
            f["kind"] == finding["kind"] and f["device"] == (finding["device"] or "-")
            for f in _targets(node)
        )

    if not matches():
        site.run(
            "scontrol",
            "update",
            "JobId=" + channel.job,
            f"Comment=SOP3:REVIEW:{ticket}:{name}:" + state["NodeList"] + hint,
        )
        node = _node(site, name)
    result = _read(node, ticket)
    if not result or not matches():
        raise ValueError("unconfirmed site review")
    if result[0] in ("VERIFIED", "IN_USE"):
        if str(result[1]) != channel.job:
            raise ValueError("foreign review owner")
        return "inspect_on_return"
    return result[0]


def vacant(node):
    """Safe to inspect, including a drained host. This is NOT dispatch eligibility."""
    return (
        node.get("State") in ("IDLE", "IDLE+DRAIN")
        and node.get("GresUsed", "").split("(")[0] == "gpu:0"
    )


def _ticket(node):
    parts = node.get("Comment", "").split("/")
    if len(parts) >= 4 and re.fullmatch("[0-9a-f]{16}", parts[3]):
        return parts[3]


def _targets(node):
    fields = node["Comment"].split("/")[4:]
    targets = []
    for i in range(0, len(fields), 3):
        kind, device, stamp = fields[i : i + 3]
        target = dict(kind=kind, device=device, observed_ns=int(stamp))
        _finding(target)
        targets.append(target)
    return targets


def _verdict(detector, name, targets):
    """Read the whole host and the exact components outside the controller lock."""
    evidence = inspect_hosts(detector, [name])
    if evidence is not None and name in evidence[1]:
        return "FAIL"
    unknown = evidence is None
    probe = getattr(detector, "check_device", None)
    for item in targets:
        if not probe or item["device"] == "-" or item["kind"] == "incomplete":
            unknown = True
            continue
        ok = probe(name, item["kind"], item["device"])
        if ok is False:
            return "FAIL"
        if ok is not True:
            unknown = True
    if unknown:
        return "unknown"
    return "COVERED" if targets else "PASS"


def inspect_referral(site, detector, name):
    """Run outside scheduler locks. A broken check cannot consume a round."""
    node = _node(site, name)
    token = _ticket(node)
    before = token and _read(node, token)
    if not before or before[0] != "CHECKING":
        return None
    if not vacant(node):
        return "busy"
    try:
        outcome = _verdict(detector, name, _targets(node))
    except (OSError, RuntimeError, ValueError, TypeError, subprocess.SubprocessError):
        return "unknown"
    if outcome == "unknown":
        return outcome
    # The controller checks the same round and native vacancy under lock.
    site.run(
        "scontrol",
        "update",
        "NodeName=" + name,
        f"Comment=SOP2:RESULT:{before[1]}:{outcome}",
    )
    final = _read(_node(site, name), token)
    allowed = ("QUARANTINED",) if outcome == "FAIL" else ("NORMAL", "READY", "SUSPECT")
    if not final or final[1] != 0 or final[0] not in allowed:
        raise ValueError("inspection result not confirmed")
    return final[0]


def disposition(site, name, ticket):
    """A read-only lookup. Another ticket is never evidence for this one."""
    result = _read(_node(site, name), ticket)
    return result[0] if result else "unknown"


def review_return(site, detector, name, notify, *, repaired=False, expected=None):
    """One site worker pass. Operator recheck is explicit. Never undrain a node."""
    site.isolate()
    node = _node(site, name)
    ticket = _ticket(node)
    if expected and ticket != expected:
        return None
    before = ticket and _read(node, ticket)
    if not before or before[0] in ("NORMAL", "READY"):
        return None
    if not vacant(node):
        return "busy"
    state, generation = before
    if state == "SUSPECT" or (repaired and state in ("CHECKING", "QUARANTINED")):
        command = f"RESULT:{generation}:RECHECK" if state == "CHECKING" else "CHECK"
        site.run("scontrol", "update", "NodeName=" + name, "Comment=SOP2:" + command)
        node = _node(site, name)
        checked = _read(node, ticket)
        if not checked or checked[0] != "CHECKING" or not vacant(node):
            raise ValueError("review changed while starting inspection")
        state, generation = checked
    if state == "CHECKING":
        result = inspect_referral(site, detector, name)
        if result not in ("QUARANTINED", "unknown"):
            return result
    else:
        # Retry a failed notification or an interrupted isolation without
        # treating a still-quarantined host as a new diagnosis.
        result = state
    node = _node(site, name)
    expected_state = (
        ("CHECKING", generation) if result == "unknown" else ("QUARANTINED", 0)
    )
    if _read(node, ticket) != expected_state or not vacant(node):
        raise ValueError("superseded inspection")
    if result == "QUARANTINED" and node["State"] == "IDLE":
        try:
            site.run(
                "scontrol",
                "update",
                "NodeName=" + name,
                "State=DRAIN",
                "Reason=sop-" + ticket,
            )
        except (OSError, RuntimeError, subprocess.SubprocessError):
            # A lost reply is not a confirmation. Keep the admission block
            # and report an unconfirmed native drain to the same operator.
            pass
        node = _node(site, name)
    if _read(node, ticket) != expected_state or not vacant(node):
        raise ValueError("inspection changed during isolation")
    drained = node["State"] == "IDLE+DRAIN"
    action = (
        "verify_probe"
        if result == "unknown"
        else ("inspect_device" if drained else "check_isolation")
    )
    targets = _targets(node)
    notify(
        dict(
            node=name,
            ticket=ticket,
            result=result,
            drained=drained,
            action=action,
            reason=node.get("Reason"),
            finding=targets[0] if targets else None,
            targets=targets,
            **({"recheck": generation} if repaired else {}),
        )
    )
    if action == "check_isolation":
        raise RuntimeError("native drain not confirmed")
    return result


def notify_inbox(directory, event):
    """Publish complete, idempotent site notices to the operator's local inbox."""
    from pathlib import Path
    from tempfile import NamedTemporaryFile
    import json
    import os

    folder = Path(directory)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = "{node}-{ticket}-{result}".format(**event)
    if not re.fullmatch(r"v[0-9]{4}-[0-9a-f]{16}-(unknown|QUARANTINED)", key):
        raise ValueError("invalid review notification")
    if event.get("action") == "check_isolation":
        key += "-unconfirmed"
    if "recheck" in event:
        key += f'-recheck-{int(event["recheck"])}'
    target = folder / (key + ".json")
    with NamedTemporaryFile("w", dir=folder) as tmp:
        json.dump(event, tmp, allow_nan=False)
        tmp.flush()
        try:
            os.link(tmp.name, target)
        except FileExistsError:
            if json.loads(target.read_text()) != event:
                raise ValueError("conflicting notification")
    return target


class ReleaseInspector:
    """Site process. Poll the existing private inventory, independent of any job."""

    def __init__(self, site, detector, notify):
        self.site, self.detector, self.notify = site, detector, notify
        self.waiting = {}

    def poll(self, repairs=()):
        """A repair acknowledgement names the node and ticket, never a verdict."""
        self.site.isolate()
        raw = self.site.run("scontrol", "-d", "-o", "show", "nodes")
        changes = []
        for line in raw.splitlines():
            row = self.site.fields(line)
            ticket = _ticket(row)
            if not ticket or not vacant(row):
                continue
            node = row["NodeName"]
            key = (node, ticket)
            record = _read(row, ticket)
            if not record:
                continue
            state, generation = record
            if state in ("NORMAL", "READY", "VERIFIED", "IN_USE"):
                continue
            previous = self.waiting.get(node)
            if (
                previous == (ticket, state, generation, row.get("State"))
                and key not in repairs
            ):
                continue
            try:
                result = review_return(
                    self.site,
                    self.detector,
                    node,
                    self.notify,
                    repaired=key in repairs,
                    expected=ticket,
                )
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as error:
                # One unavailable node must not starve other pending reviews.
                import logging

                logging.getLogger(__name__).warning(
                    "Inspection pending on %s: %s", node, error
                )
                continue
            if result in ("busy", None):
                continue
            after = _node(self.site, node)
            now = _read(after, ticket)
            if now and (result == "unknown" or result in ("QUARANTINED", "SUSPECT")):
                self.waiting[node] = (ticket, *now, after.get("State"))
            else:
                self.waiting.pop(node, None)
            changes.append(
                dict(
                    node=node,
                    ticket=ticket,
                    result=result,
                    targets=_targets(row),
                    state=after["State"],
                )
            )
        return changes
