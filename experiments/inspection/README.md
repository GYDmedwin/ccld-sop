# Concurrent node review and replacement

This CPU integration test uses the isolated Slurm FrontEnd and training pair from the existing joint scheduling experiments. It requires the adjacent private source archive and prebuilt Linux sandbox. It must run in the loopback namespace with simulated GRES. The operator inbox is local to the test.

## Reproduction

From the repository root, use the prepared environment and a new output file. The packaging step does not submit a job.

```bash
python3.12 -B -m tools.prepare_cm
python3.12 -B -m pytest -q tests/test_concurrent_review.py tests/test_operations.py
python3.12 -B -m experiments.inspection.package /path/to/new-kit.tgz
```

Use the existing private Q3.1 CPU launcher in smoke mode with this kit. The launcher checks the parent allocation and host occupancy, unpacks a disposable copy of the scheduler and runs the private controller. Keep the outer job log, accounting and completion receipts together with the result directory. Verify the exported run offline with the following command.

```bash
python3.12 -B -m experiments.inspection.verify /path/to/export
```

The training pair loses a private TCP stream at step 41. Its alternate path is slower. Job decides whether to request a replacement, rechecks its benefit on delivery and verifies the first update of the new training group. The test controls the arrival of a simulated port observation relative to the real request. It exercises review before submission, concurrent submission, queued repricing and review after delivery.

Each source review first encounters two probe timeouts. The same inspection remains pending. The site reports one probe issue per ticket, separately from any confirmed device failure. The first case then passes. The others fail the link check, block a competing allocation, and require an explicit simulated repair and fresh inspection. The virtual operator clears only the experiment's own drain. The independent maintenance drain stays in effect. The replacement is counted as available again only after its own return and pool inspection.

The verifier checks request identity, the overlap of the concurrent calls, native admission and membership, checkpoint and update digests, duplicate notifications, operator receipts, stale results and reuse. It does not infer a physical NIC failure or delivery to a real on-call service.
