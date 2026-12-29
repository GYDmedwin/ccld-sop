# Final three-layer integration checks

The experiment reuses the isolated FrontEnd launcher, the Job emergency socket, the capacity client, site incident tracking and the ordinary CPU worker. No production scheduler changes or physical fault injection are required.

## Decisions under test

- A new quote can be skipped when the current time to finish is at most the existing typical handover estimate. The client processes pending replies first. A changed estimate may reopen the same observation window. An outstanding grant still goes through its original disposition path.
- One execution may obtain successive commands for different connections. Job checks the previous operation's verified delivery and subsequent common progress, serializes command logging, and rejects duplicates. Rebuilding the observer from the command log restores expectations. Execution still requires matching endpoint receipts. The in-flight and drained-boundary protocols run in separate jobs.
- The private controller considers partition membership and current permissions when evaluating the protected public pool. It checks eligibility again for a dedicated loan. Ready alternatives count up to the existing guard. The existing last-unit ETA exception remains separately gated. This conservative check can leave capacity idle with disjoint partitions.

## Reproduce

Run in the research checkout with Python 3.12 and the archived inputs under the sibling outputs directory. Use an environment permitting local Unix sockets.

```bash
python3.12 -B -m tools.prepare_cm
python3.12 -B -m pytest -q tests/test_convergence.py tests/test_c1.py tests/test_native_gate.py
python3.12 -B -m experiments.convergence.replay
python3.12 -B -m experiments.convergence.package /path/to/new-kit.tgz
```

Packaging submits no work. The [private launcher](../c2/README.md) requires its prepared Linux dependency bundle and a disposable loopback-only namespace. The archive is external to this repository. To compare the earlier controller, the updated controller and the combined run, pass their three extracted directories to the verifier.

```bash
python3.12 -B -m experiments.convergence.verify /path/to/old /path/to/new /path/to/joint
```

The original mixed-parallel recordings contain simultaneous failures. The replay separates two connections in time, shifts the second sequence and endpoint clocks, binds the Job command IDs and withholds delivery until a later pass. No transport hardware is involved. The quote experiment uses observations after an unused grant was returned, with costs known at that return. The pool experiment uses actual private scheduler allocations, a CPU training worker and a controlled minimum request withdrawn before activation. It measures dispatch and receipt times. No claim about physical relocation time or long-run training throughput follows from those timings.
