# Deciding whether to restart on the same hosts

The Job can act on two facts without assigning a software or hardware cause.

* A trusted observer can establish that the requirements of the current execution conflict. The [Runtime adapter](../../adapters/runtime.py) accepts distinct verified witnesses for the same requirement and translates complete, comparable collective metadata from the existing analyzer. An unconfirmed suspicion, missing rank or different implementation choice alone gives no such evidence. Job sees a scoped conflict. The identity of the faulty rank can remain unknown.
* After a same-host checkpoint restart, Job compares the latest effective update confirmed by the group with the last one confirmed before the interruption. A second interruption before passing that point blocks another identical attempt. A later interruption after new work can qualify again. A changed rank, an exit code, the identity of the checkpoint or a skipped update cannot renew the opportunity.

The [planner](../../adapters/cm.py) continues to require a confirmed interruption, a usable recovery point, current ownership and positive health checks. It defers an unchanged retry while an existing stream has unread complete records. A temporary wait can resolve without an intervention. A conflict suppresses automatic actions in the affected generation. Waiting for review does not itself terminate a running worker. An independently established loss of capacity still follows the existing resource policy.

## Implementation boundary

The [checkpoint executor](../../adapters/checkpoints.py) includes the job, attempt, successor epoch, checkpoint and previous effective update in the restart command. The launcher copies the restart record into the successor manifest before starting the workers. Legacy launchers must keep the successor observation-only until the executor verifies it and persists the record. If an older launcher fails before that handoff, the site must reconcile the unconfirmed launch. The decision path assumes trusted per-execution directories and comparable logical steps in a fixed layout.

If the supervisor confirms that the entire reloaded group exited before its first effective update and the allocation still checks out, Job reports a failed retry. Missing identity, missing load confirmation and partial exit evidence leave the existing supervisor review in force. No unverified activation is counted as a resumption.

The existing assistance channel carries the reason and training progress. The [site consumer](../../adapters/metastack/incidents.py) asks the user to inspect the job. It retains operator ownership of unresolved transfers and independent hardware checks. A delivery receipt records dispatch. A withdrawal or verified terminal outcome settles the user request, while a claim of resumption needs its own training evidence.

This policy allows one unchanged retry at a given progress boundary. It can pause after two unrelated transient interruptions during replay. Repeated failures that each make a little new progress can still consume substantial capacity. There is no new lifetime cap or software-cause classifier.

## Local verification

Use the existing prepared manager, pinned input trees, C compiler, Python 3.12 and CPU PyTorch environment from the job-cycle tests. Set WORKER_PATH if torch lives outside the worker interpreter's default package path. Run from the repository root with assertions enabled and a fresh output directory.

These integration commands require the matching runtime tree under `../outputs/CCLD-Runtime/`. The manager reconstruction test also reads the parallel group fixture at `../outputs/CCLD-Switch/evidence/c2/result/node-0/auto1/domain.json`. These inputs are external. For a checkout without them, use the [offline tests](../../README.md#offline-tests).

```bash
python3.12 -B -m tools.prepare_cm
python3.12 -B -m pytest -q -p no:cacheprovider tests/test_job_retry.py tests/test_requirement_evidence.py tests/test_retry_notice.py
python3.12 -B -m experiments.job_cycle.retry .build/retry-evidence all
python3.12 -B -m experiments.job_cycle.retry .build/retry-evidence check
```

The [lab](retry.py) runs two CPU workers with loopback TCP, real checkpoints, the registered manager, native controller handlers and a persistent incident consumer. Synthetic site membership, device checks and the notification inbox replace external services. The signature case feeds synthetic API metadata through the analyzer. It never corrupts a real transport. The suite compares per-rank losses, gradients and model/optimizer digests to an uninterrupted reference and checks notice delivery across consumer restarts.
