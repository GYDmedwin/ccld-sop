# When the Job manager disappears

The manager, the workers and the allocation have independent lifetimes. The site keeps the original incident open across a manager outage. It can observe training, reconcile an earlier delivery and dispatch outstanding notices. Training policy stays with the Job.

## Integration

Use the existing [incident desk](../c3/README.md) with one trusted site writer. Give each job ID, attempt and membership epoch its own private evidence directory shared by the supervisor, the Job and the site. The registration callback must re-read the live allocation and verify the original start identity and attempt. The pilot uses the numeric job ID as the runtime identity. Clocks must be comparable and the filesystem must provide shared advisory locks, exclusive creation and atomic replace.

1. Start workers independently of the decision process. Wrap the whole decision process, including any async execution callbacks, in [JobLink](../../adapters/job_link.py). The planning loop updates a small liveness record. A replacement that sees `AwaitHandback` should retry after reconciliation. The writer lock must be released only after all callbacks have stopped.
2. Drain controller events into the same desk before calling [JobWatch.poll](../../adapters/metastack/watch.py). Pass the existing scheduler client to [reconcile_delivery](../../adapters/metastack/reconcile.py) as in [the pilot](supervisor.py). Use the existing notification route. Healthy polls read the Job pulse only. After a missed pulse, the site reads the independent runtime receipts on demand. It never issues a training plan.
3. Compare two all-rank committed updates and their sample counts to establish progress. A stall requires fresh coverage at the same frontier through the observation interval. An unplanned supervised exit is direct evidence of interruption. Missing, stale or contradictory evidence leaves progress unknown. The site cannot infer throughput recovery from progress.
4. For an outstanding delivery, wait for the writer lock, check the original request and verify native membership. An exclusive unused marker fences a later launch before a return. A matching activation, checkpoint and digest-verified first update allow completion of the original handoff. A partial launch needs operator review. Keep both allocations until resolved or the scheduler confirms terminal return. A paused owner holding the lock blocks mutation even after its heartbeat expires.
5. A replacement reloads the evidence, pending operation references and current allocation. Its acceptance is bound to its boot identity, the offer token, membership, incident revisions, any witnessed exits and a fixed progress floor. The site confirms ownership durably before the planner can act. An activated successor registers under its own epoch. Only a trusted terminal result settles the training obligation. Device inspections, delivery and notification receipts have independent completion conditions.

This is opt-in supervision in the private pilot. It assumes a trusted site process, a surviving supervisor and an intact shared ledger. A partitioned filesystem, a missing initial registration or the loss of both independent evidence sources needs site intervention. The handshake does not implement distributed consensus. Pending help and device tickets stay with the existing desk. The reconciler handles a single delivered node and a supported checkpoint proof. Other execution formats require review.

## Reproduction

Use the [isolated Linux launcher and prerequisites](../c2/README.md). Packaging is local. Run the kit only inside the isolated controller with emulated resources. Verification reads the collected files without a live scheduler or model weights.

```bash
python3.12 -B -m tools.prepare_cm
python3.12 -B -m pytest -q tests/test_job_watch.py tests/test_c3.py
python3.12 -B -m experiments.job_watch.package /path/to/new-kit.tgz
python3.12 -B -m experiments.job_watch.verify /path/to/run/result/watch
```

Two CPU training processes communicate over loopback TCP. The driver injects a transport interruption, supplies a controlled demand and kills the decision process after a live delivery and before use. It pauses training, suspends one reporting process, restarts the site reader and replaces the manager twice. Only the original CPU workers train. Three separate allocation exercises supply controlled markers and execution receipts to the running private controller. They cover an unused delivery, an ambiguous activation and a verified activation with a missing acknowledgement. The pilot does not exercise an actual checkpoint move, physical device inspection or delivery to human recipients.
