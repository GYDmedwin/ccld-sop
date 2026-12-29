# Let a job reconsider an unused minimum request

A site check establishes what happened to a particular request. The job decides whether it still needs capacity. The site leaves the incident open until it has evidence of progress or a verified final outcome.

## Integration

Keep the normal job event loop and the process supervisor alive during a review. Register the private execution directory and the existing allocation lookup with the site consumer. The site owns the question and review snapshots. The job owns its answers, holds and ordered assistance stream.

```python
jobs = {(job_id, attempt, epoch): (directory, lookup)}
desk.poll(controller_log, jobs=jobs)
```

The lookup returns the current execution identity and its actual members. Supply this information from the trusted site registry and scheduler. An invalidated request can be checked automatically. A capacity deadline or an assigned operator case needs an explicit review from the current owner. The operator endpoint must authenticate the caller before invoking these hooks.

```python
desk.claim(key, revision, actor)
desk.review_job(key, revision, directory, lookup, actor=actor, proof=evidence)
```

Both paths require a terminal refusal from the controller. The return value reports publication of the fact. The job matches the job, attempt, epoch, ticket, revision, request and retained nodes. It independently checks the live controller reply and allocation. A missing or conflicting execution marker leaves an invalidated request on hold. An activation, an unknown post-execution result or a missing completion acknowledgement stays on its existing reconciliation path.

On a match, the job archives the old hold, keeps the withdrawal marker, acknowledges the assistance ticket and invokes its usual planner against current evidence. A new minimum request has a fresh identity. A missing checkpoint can keep the job waiting. Repeated questions use the existing revision and host fields. The single site writer retires the exact question on answer, withdrawal, replacement or closure. Another maintenance question remains intact.

## Verification

```sh
python3.12 -B -m experiments.cj.package /tmp/feedback.tgz
python3.12 -B -m experiments.cj.verify /path/to/completed-private-run
python3.12 -B -m pytest -q -p no:cacheprovider tests/test_cluster_feedback.py
```

Use the [private C3 harness](../c3/README.md) with this package and the smoke suite. The feedback scene runs three separate jobs. It exercises consecutive questions with a site restart and a late answer, a controlled checkpoint sequence over real scheduler requests, and a supervised worker exit in CPU training. The last job waits through a deadline and a simulated operator review. The verifier checks job and controller records, the first common update, the later commit and the returned node's health check. The regular support, device and competing-job scenes follow unchanged.

The fixture uses synthetic step receipts and checkpoint files. The CPU job uses real worker processes and virtual node allocations. Device checks, on-call intervention and private notification routes are controlled test inputs. The pilot assumes a live job manager, a trusted per-execution directory and one site writer. It does not implement a durable transaction spanning a job-manager crash and the site store.
