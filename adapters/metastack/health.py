"""Two sides of a referral in the private controller. No Slurm state writes by CM."""

import re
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
    if len(words) != 4 or words[0] != "SOP2" or words[3] != ticket:
        return None
    if not words[2].isdecimal() or words[1] not in (
        "CHECKING",
        "NORMAL",
        "QUARANTINED",
    ):
        raise ValueError("malformed inspection record")
    return words[1], int(words[2])


def refer(channel, name, owned, ticket):
    """Owner may request review, never set its outcome. No job reply is consumed."""
    site = channel.s
    state = channel.verify(sorted(owned))
    node = _node(site, name)
    if name not in owned or not re.fullmatch("[0-9a-f]{16}", ticket):
        raise ValueError("unscoped review")
    if _read(node, ticket) is None:
        if node.get("Comment", "").startswith(("SOP2/VERIFIED/", "SOP2/IN_USE/")):
            # Managed capacity already has a mandatory return inspection.
            return "inspect_on_return"
        site.run(
            "scontrol",
            "update",
            "JobId=" + channel.job,
            f"Comment=SOP3:REVIEW:{ticket}:{name}:" + state["NodeList"],
        )
        node = _node(site, name)
    result = _read(node, ticket)
    if not result:
        raise ValueError("unconfirmed site review")
    return result[0]


def inspect_referral(site, detector, name):
    """Site worker. Reuse the site's NHC only after release, outside scheduler locks.

    The worker may run after the job has ended. Obtain both nonce and inspection
    round from the live node record, never from a job-provided file.
    """
    node = _node(site, name)
    token = node.get("Comment", "").split("/")[-1]
    if not re.fullmatch("[0-9a-f]{16}", token):
        return None
    before = _read(node, token)
    if not before or before[0] != "CHECKING":
        return None
    if node["State"] != "IDLE" or node.get("GresUsed", "").split("(")[0] != "gpu:0":
        return "busy"
    evidence = inspect_hosts(detector, [name])
    if evidence is None:
        return "unknown"
    outcome = "PASS" if name in evidence[0] else "FAIL"
    # The controller checks native eligibility and the original round again.
    site.run(
        "scontrol",
        "update",
        "NodeName=" + name,
        f"Comment=SOP2:RESULT:{before[1]}:{outcome}",
    )
    final = _read(_node(site, name), token)
    if final != ("NORMAL" if outcome == "PASS" else "QUARANTINED", 0):
        raise ValueError("inspection result not confirmed")
    return final[0]


def disposition(site, name, ticket):
    """A read-only lookup. Another ticket is never evidence for this one."""
    result = _read(_node(site, name), ticket)
    return result[0] if result else "unknown"
