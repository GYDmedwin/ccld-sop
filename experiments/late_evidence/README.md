# Reconciling a lost grant reply and a late device observation

This extends the [Job continuity exercise](../job_watch/README.md). It uses the same site desk, Job writer lock, controller queue, inspection rounds and targeted usage question. It adds no scheduler health states.

## When the original reply and the independent read both fail

The Job retains the pending request on a transport error. It tries the existing read-only lookup immediately, then on changes to the existing evidence window. A negative result requires confirmation of the original request and retained allocation. An unavailable lookup cannot authorize a new claim.

When the Job disappears, the site reconciles its logged request with the native allocation. The site withholds handback while the controller record is missing. Only a fenced writer and a verified original transfer permit a return or an acknowledgement. A hold for missing completion confirmation can be reconciled when its request and first update agree with the independently checked activation and resume records. Other holds still require review. The old execution remains retired. The site never launches a replacement.

## When evidence outlives the allocation

Use [LateEvidence](../../adapters/metastack/late.py) with the single trusted desk writer. Register the scope, directory and actual membership while owned. Seal the observation interval against the original case before release. A late signal triggers a read of the old runtime streams and any pending Job device referrals. The site reuses runtime identity checks and deduplicates by node, component, observation type and timestamp. The pilot expects comparable clocks, trusted per-execution logs, one sealed operation per execution and a retained site registration. It cannot reconstruct missing history.

After verified source release or a trusted Job terminal result, route the findings using current site registrations. The controller checks vacancy or the current owner under the node lock. The former Job has no authority over that allocation. An occupied node gets an inspection ticket and its current Job receives the existing versioned usage question. The Job verifies the targets through its own allocation and reports actual progress. The site retires the question independently of the device ticket. Only the existing post-release checks can settle the physical obligation. The original case retains this reference even when its training has already finished.

## Running the private pilot

Use the [isolated Linux launcher](../c2/README.md). Packaging alone never submits a job.

```bash
python3.12 -B -m tools.prepare_cm
python3.12 -B -m pytest -q tests/test_late_evidence.py tests/test_job_watch.py tests/test_grant_lookup.py
python3.12 -B -m experiments.late_evidence.package /path/to/new-kit.tgz
python3.12 -B -m experiments.late_evidence.verify /path/to/run/result/watch
```

The private controller performs real allocation changes using virtual resources. Two successive CPU training jobs run independent pairs of workers. Only local channels and child processes are disrupted. The Job's delivery RPC commits inside the controller before its reply is suppressed. The independent read then fails, the Job manager exits and the site's own lookup is temporarily unavailable. Rebuilding the desk must preserve the request.

The second job takes one of the former job's nodes. Late port records include a wrong epoch, an observation outside the ownership interval and duplicates. The audit checks both jobs' per-step digests, the original case, the new Job's decision, targeted device checks, controller transitions and the final release of the replacement. Additional private allocations use controlled launch and commit records. Device readings, capacity demand, the proof of checkpoint activation and operator interactions are controlled inputs. Physical device detection, real migration, external notifications and network partition tolerance are outside this experiment.

The strict verifier requires the final post-job inspection. The optional `--pilot` switch reads earlier development archives and reports which later checks were absent.
