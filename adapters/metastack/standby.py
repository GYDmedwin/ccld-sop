"""Extra operations for opt-in private Slurm standby registrations."""

import os
import re
import secrets
from .shared import Shared


class Standby(Shared):
    local = None
    verified = None

    def withdrawn(self, peer):
        action, other = self._reply("CONSENT", "WITHDRAWN", "PENDING")
        if action == "PENDING":
            return False
        if other != peer:
            raise ValueError("foreign loan")
        return action == "WITHDRAWN"

    def register(self, active, minimum, allow, *, previous=None):
        ch = self.channel
        self.active = list(dict.fromkeys(active))
        if previous is not None and not re.fullmatch("[0-9a-f]{16}", previous):
            raise ValueError("invalid previous registration")
        spare = set(ch.initial) - set(self.active)
        if (
            not self.active
            or not set(self.active) <= set(ch.initial)
            or len(spare) > 1
            or (allow and not spare)
        ):
            raise ValueError("invalid standby allocation")
        self.spare = next(iter(spare), None)
        self.version = secrets.token_hex(8)
        self.rigid = bool(minimum)
        self.local = None
        state = ch.verify(ch.initial)
        if self.spare:
            self._check_spare(registered=False)
        op = "RISK" if previous is None else "RENEW:" + previous
        self._write(
            f"SOP3:{op}:{self.version}:{int(minimum)}:{int(allow)}:{self.spare or 'none'}:"
            + state["NodeList"]
        )
        self._reply("REGISTERED")
        return dict(
            version=self.version,
            active=self.active,
            owned=ch.initial,
            spare=self.spare,
            minimum=minimum,
            lendable=allow,
        )

    def _check_spare(self, registered=True):
        s = self.channel.s
        n = s.fields(s.run("scontrol", "-d", "-o", "show", "node", self.spare))
        if (
            n.get("NodeName") != self.spare
            or n["State"] != "ALLOCATED"
            or n["GresUsed"].split("(")[0] != "gpu:8"
            or (registered and n.get("Comment") != "SOP2/IN_USE/" + self.channel.job)
        ):
            raise ValueError("unusable private standby")

    def _write(self, message):
        ch = self.channel
        ch.s.run("scontrol", "update", "JobId=" + ch.job, "Comment=" + message)

    def _reply(self, *valid):
        ch = self.channel
        msg = ch.s.run("squeue", "-h", "-j", ch.job, "-o", "%k").split(":")
        if (
            len(msg) != 4
            or msg[0] not in valid
            or msg[1:3] != [self.version, self.spare or "none"]
            or not msg[3].isdecimal()
        ):
            raise RuntimeError("unexpected standby reply")
        return msg[0], msg[3]

    def proposal(self):
        action, peer = self._reply(
            "REGISTERED", "YIELD", "RETAIN", "PRIVATE", "SHARED", "PENDING"
        )
        if action == "YIELD":
            return peer

    def protection(self):
        """Explicit read after settlement. Never race a pending transfer."""
        if self.channel.sent and self.channel.sent != self.verified:
            raise ValueError("pending capacity operation")
        self._write("SOP3:COVER:" + self.version)
        status, peer = self._reply("PRIVATE", "PENDING", "SHARED")
        return dict(
            version=self.version,
            status=status,
            actual=peer if peer != "0" else None,
            node=self.spare if status == "PRIVATE" else None,
        )

    def give(self, peer, *, allow_hard=False):
        ch = self.channel
        if ch.sent or not self.spare or self.spare in self.active:
            raise ValueError("busy or missing standby")
        state = ch.verify([*self.active, self.spare])
        self._check_spare()
        op = "GIVE_HARD" if allow_hard else "GIVE"
        self._write(
            f"SOP3:{op}:{self.version}:{self.spare}:{peer}:" + state["NodeList"]
        )
        action, other = self._reply("CONSENT", "RETAIN")
        if action == "RETAIN":
            return None
        if other != peer:
            raise ValueError("wrong borrower")
        # Never give the borrower rights here. Only native release and a
        # subsequent health PASS can make the host a dispatch candidate.
        current = self.release_owner(self.active)
        ch.initial = list(self.active)
        return current

    def release_owner(self, keep):
        ch = self.channel
        ch.s.run("scontrol", "update", "JobId=" + ch.job, "NodeList=" + ",".join(keep))
        return ch.verify(keep)

    def use_local(self, req, node):
        ch = self.channel
        if (
            not node
            or node != self.spare
            or node not in ch.initial
            or ch.sent
            or node in req.retained
            or (req.job_id, req.attempt, req.epoch) != self.scope
        ):
            raise ValueError("not a local standby")
        allocated = sorted([*req.retained, node])
        state = ch.verify(allocated)
        self._check_spare()
        if self.rigid and os.environ.get("SOP_WINDOW_MS"):
            self._write(
                f"SOP3:TAKE:{self.version}:{req.request_id}:" + state["NodeList"]
            )
        self.local = req.request_id
        return dict(
            kind="delivery",
            status="DELIVERED",
            request=req.request_id,
            new_host=node,
            allocation=allocated,
            job_receipt=state,
            local=True,
            version=self.version,
        )

    def acknowledge(self, plan):
        if self.local is None:
            result = super().acknowledge(plan)
            self.verified = plan["request"]
            return result
        if (
            plan["request"] != self.local
            or plan["rank_to_host"][str(plan["failed"])] != self.spare
        ):
            raise ValueError("wrong local activation")
        self.channel.verify(sorted(set(plan["rank_to_host"].values())))
        self._check_spare()
        self._write("SOP3:LOCAL:" + self.version)
        self._reply("LOCAL")
        return "LOCAL:" + self.version + ":" + self.spare
