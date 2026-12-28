"""Request a counter sample over the unused direction of a two-node relay."""

import json
import select
import socket


class ProbeLink:
    """The job inbox and the primary relay can run in separate local processes."""

    def __init__(self, inbox, peer, remote=None):
        self.inbox, self.peer, self.remote = inbox, peer, remote
        self.buffer = b""
        self.closed = False
        self.path = inbox.root / "hardware" / "probe.requests"
        if remote is None:
            try:
                self.path.parent.mkdir(exist_ok=True)
                self.path.touch(exist_ok=False)
            except OSError:
                self.closed = True

    @staticmethod
    def request(root, job, view, rank, incident):
        """Only an active relay opts in. No driver paths or commands on the wire."""
        path = root / "hardware" / "probe.requests"
        if not path.is_file():
            return
        proc = view.instances[rank]
        msg = dict(
            job=job,
            attempt=view.attempt,
            epoch=view.epoch,
            rank=rank,
            instance=proc["instance"],
            host=proc["host"],
            pid=proc["pid"],
            incident=incident,
        )
        with path.open("a") as out:
            out.write(json.dumps(msg, separators=(",", ":")) + "\n")

    def poll(self):
        """Never wait for a reply. Evidence travels back with the usual hardware rows."""
        if self.closed:
            return
        try:
            if self.remote is None:
                if not self.buffer:
                    self.buffer = b"".join(self.inbox.lines(self.path))
                if self.buffer:
                    n = self.peer.send(self.buffer, socket.MSG_DONTWAIT)
                    self.buffer = self.buffer[n:]
            elif select.select([self.peer], [], [], 0)[0]:
                block = self.peer.recv(65536)
                if not block:
                    self.closed = True
                    return
                rows = (self.buffer + block).split(b"\n")
                self.buffer = rows.pop()
                if len(self.buffer) > 65536:
                    self.closed = True
                for raw in rows:
                    self.remote.sample_communication(json.loads(raw))
        except (BlockingIOError, InterruptedError):
            pass
        except (OSError, ValueError):
            # This channel supplies optional hardware evidence, never liveness.
            self.closed = True
