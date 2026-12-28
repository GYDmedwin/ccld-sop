"""Private FrontEnd optional move and native resize. No training policy here."""

from . import MetaStack


class Shared(MetaStack):
    def move(self, req, source, work, budget_ms):
        if (
            req.minimum
            or source not in req.retained
            or self.channel.sent not in (None, req.request_id)
            or not 0 < budget_ms <= 120000
        ):
            raise ValueError("invalid optional request")
        state = self._check(req)
        typical = (work.typical_fast_us, work.typical_stay_us, work.typical_pause_ms)
        if all(x is None for x in typical):
            typical = ()
        elif not (
            all(type(x) is int for x in typical)
            and 0 < typical[0] <= work.fast_us
            and typical[1] >= work.stay_us > 0
            and typical[0] < typical[1]
            and 0 <= typical[2] <= work.pause_ms
        ):
            raise ValueError("invalid typical estimate")
        data = ":".join(
            str(x)
            for x in (
                budget_ms,
                work.update,
                work.remaining,
                work.replay,
                work.fast_us,
                work.stay_us,
                work.pause_ms,
                *typical,
                source,
            )
        )
        self._post("MOVE2" if typical else "MOVE", req, state, data)
        self.channel.kept = list(req.retained)
        self.channel.sent = req.request_id

    def status(self, req):
        return self._reply(req)[0]

    def _reply(self, req):
        if self.channel.sent != req.request_id:
            raise ValueError("unexpected request")
        words = self.channel.s.run("squeue", "-h", "-j", req.job_id, "-o", "%k").split(
            ":"
        )
        if (
            len(words) != 3
            or words[1] != req.request_id
            or words[0] not in ("QUEUED", "OFFER", "NO_CAPACITY")
        ):
            raise ValueError("not an outstanding request")
        return words

    def cancel(self, req):
        if self.channel.sent != req.request_id or req.minimum:
            raise ValueError("not the active optional request")
        self.channel.s.run(
            "scontrol",
            "update",
            "JobId=" + req.job_id,
            "Comment=SOP3:CANCEL:" + req.request_id,
        )
        reply = self._reply(req)
        if reply[0] != "NO_CAPACITY":
            raise RuntimeError("cancellation not confirmed")
        why = self.channel.decline_reason(reply)
        self.channel.sent = None
        return why

    def release(self, req, host, keep):
        """Shrink the verified parent. The controller, not CM, clears health."""
        if req.minimum:
            raise ValueError("invalid shrink")
        return self._return(req, host, keep)
