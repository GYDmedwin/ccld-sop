# Device-aware inspection on release

This private CPU experiment uses the previous four-job run, the controller's existing review tickets and the site operator inbox. The site inspector is a separate process. It watches the private inventory even after the reporting job has terminated. It checks only vacant nodes with pending referrals. Unticketed standby returns in the four-job workload retain the earlier controlled test inputs.

The site checks the host and each distinct pair of finding type and device. A detector supplies the existing `run_nhc(hostfile)` interface and a synchronous `check_device(host, kind, device)` method. The latter returns true for an explicit pass, false for a confirmed failure, and no result for insufficient evidence. An unsupported target leaves the review pending. A controller callback includes the current round. A generic pool pass cannot settle a device referral.

The inspector sends unresolved cases to a local inbox. A simulated operator can request another check for a specific node and ticket. The operator can lift only the test's own drain after a successful check. A repaired standby still under drain stays out of the pool until a final eligible check. An unrelated maintenance drain remains in place.

## Reproduction

Use the pinned source archives and private Linux launcher described in [the inspection experiment](../inspection/README.md). Packaging creates an archive without submitting any jobs.

```bash
python3.12 -B -m tools.prepare_cm
python3.12 -B -m pytest -q tests/test_c2.py tests/test_concurrent_review.py
python3.12 -B -m experiments.c2.package /path/to/automatic.tgz
python3.12 -B -m experiments.c2.package /path/to/repair.tgz --repair
```

Run each kit in smoke mode on its own disposable, loopback-only controller. Preserve the private run directory including the job exit code and scheduler accounting record. Check both histories independently.

```bash
python3.12 -B -m experiments.c2.verify /path/to/automatic-run
python3.12 -B -m experiments.c2.verify /path/to/repair-run --repair
```

The six-host case injects virtual host output and component readings. It checks actual private admission attempts, invalid output, missing port coverage, a second device on the same host, a failed repair and an independent maintenance restriction. The joint case combines CPU training and actual private scheduler expansion with a virtual NIC fault on a replacement. The two runs vary the device reading. No physical devices, production notifications or real maintenance actions are involved.
