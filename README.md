# CCL-D SOP

CCL-D SOP is a prototype for coordinating reliability operations across three layers of distributed training. The **runtime** gathers evidence and executes approved actions. The **job** chooses whether to reroute communication in place, continue training or restart. The **cluster** manages shared nodes, coordinates health checks, and handles requests for operator assistance.

A training process can exit while its host remains healthy. If the original devices remain available, the job can restart on them from a usable checkpoint. After a device loss, the job can check whether a smaller group can resume training. Adding a node requires a grant from the cluster. **Process exit, device availability, and resumed training each require separate evidence.**

## Quick start

Use Python 3.12. The core decision tests use only the standard library and run without GPUs, a scheduler, or external data.

```bash
git clone https://github.com/GYDmedwin/ccld-sop.git
cd ccld-sop
python3.12 -S -B -m unittest tests.test_policy tests.test_benefit
```

## How node availability changes a decision

Suppose training stops after all ranks have confirmed step 25. The latest usable checkpoint is at step 24. Run this example from the repository root to see how the same interruption leads to three different plans.

```python
from ccld_sop.policy import Evidence, Resources, decide

facts = Evidence(
    hosts=("node-a", "node-b"),
    common_update=25,
    interrupted=True,
    checkpoint=24,
)
for resources in (
    Resources(),
    Resources(ready=frozenset(facts.hosts)),
    Resources(
        ready=frozenset({"node-a", "node-c"}),
        unavailable=frozenset({"node-b"}),
        spares=("node-c",),
    ),
):
    plan = decide(facts, resources)
    print(plan.action.value, plan.from_step, plan.target)
```

Expected output

```text
WAIT None ()
RESTART_SAME 24 ('node-a', 'node-b')
REPLACE 24 ('node-a', 'node-c')
```

- **`WAIT`** — The job still needs health checks for the original nodes.
- **`RESTART_SAME`** — Both nodes passed their checks. The job can restart from step 24 on the original nodes.
- **`REPLACE`** — `node-b` is unavailable. The cluster has authorized `node-c` as a spare, so the job can restart on `node-a` and `node-c`.

`decide()` returns a plan. It never launches processes or allocates nodes.

## When to stop retrying

The job can decide whether to retry without identifying a software or hardware cause. If the runtime verifies conflicting execution requirements, the job suspends automatic retries and asks the cluster to notify the user. A suspicion alone leaves the normal progress, checkpoint and host checks in place.

Suppose the job restarts from step 24 after all ranks reached step 25. Repeating step 25 confirms that training resumed. If training stops again before the group completes a new effective update, the job pauses further same-host retries. Once the group advances past step 25, a later interruption can qualify for another retry.

The [retry guide](experiments/job_cycle/RETRY.md) describes how the job carries this progress boundary across launches, how the cluster handles user intervention, and how to run the CPU integration tests.

## How the layers coordinate

| Layer | Responsibility | Code |
| --- | --- | --- |
| Runtime | Report symptoms, group membership, training progress and relevant device observations. Check a command against the current execution, run it and return evidence of delivery or a completed update. | [Event schema](ccld_sop/runtime.py) · [Event collection](adapters/runtime_events.py) · [Hardware probes](adapters/hardware.py) |
| Job | Assess progress across ranks, select a viable layout and checkpoint, and authorize local actions. Revise pending requests as training advances. | [Decision policy](ccld_sop/policy.py) · [Benefit estimates](ccld_sop/benefit.py) · [Coordination](adapters/coordination.py) |
| Cluster | Check capacity and permissions across jobs. Confirm ownership, inspect returned nodes, and notify users and operators about outstanding work. | [Resource interface](ccld_sop/capacity.py) · [Controller](adapters/metastack/controller/) · [Incident tracking](adapters/metastack/incidents.py) |

### From an observation to a verified outcome

1. **Act locally when possible.** The job can issue a command within its allocation and report the intervention to the cluster. The runtime checks the scope of the command. The job verifies delivery and subsequent progress.
2. **Recheck requests while training continues.** A job that can keep working can revise or withdraw an optional request. The cluster considers [which jobs can actually use the remaining nodes](experiments/convergence/README.md). On delivery, the job checks its latest progress and usable checkpoint before it activates or returns the node.
3. **Track progress across worker changes.** A shared update confirms that training resumed. The job tracks [when replay ends and new work begins](experiments/elastic_mega/README.md#verifying-progress-after-an-intervention) separately from its throughput assessment.
4. **Keep outstanding work visible.** The cluster tracks [device inspections](experiments/c2/README.md) and [notifications](experiments/c3/README.md) even after the reporting job exits. It associates [late observations](experiments/late_evidence/README.md) with the previous allocation and checks current ownership before acting.

If the job manager becomes unreachable, the [site monitor](experiments/job_watch/README.md) checks independent progress records and reconciles outstanding grants. Missing evidence leaves the outcome unknown. When the manager returns, it checks current progress and ownership before it [resumes decision making](experiments/cj/README.md).

## Communication and checkpoint examples

In the [in-place communication experiment](experiments/job_gate/README.md), a transport error triggers a single request to the [job planner](ccld_sop/reroute.py). The planner checks whether both endpoints can switch and whether the job already has a handoff in progress. The runtime executes only the approved changes. The job checks delivery on the new paths and confirms progress across ranks.

During an [interrupted gradient transfer](experiments/job_gate/INFLIGHT.md), the receiving progress thread asks the job to replay from the first missing sequence. Both endpoints verify the same command. This exchange can run while the training thread is blocked in a collective.

During in-flight replay, one background worker reads device counters. The job remains the only decision maker and matches later evidence to the original incident. The [timing comparison](experiments/job_gate/INFLIGHT.md#keeping-urgent-decisions-responsive) covers both natural request arrivals and controlled overlap with routine observations.

The [in-flight replay path](experiments/job_gate/INFLIGHT.md#handling-replay-while-a-job-observation-is-running) also checks for one pending request after a complete batch of Job events. It refreshes transport cursors before deciding and continues normal evaluation and publication after the response.

The optional [receiver trace](experiments/job_gate/INFLIGHT.md#timing-the-grant-at-the-receiver) separates the Job reply, socket reads and per-path checks. It can audit a single accepted replay or compare serial checks with two temporary helpers. Serial checks remain the default.

With [elastic checkpoint recovery](experiments/job_cycle/ELASTIC.md), the job selects a supported partition that fits its remaining devices. The runtime restores the selected shards. The job checks the restored model, optimizer state, sample cursor and a shared update before declaring training resumed.

The [Megatron-Core integration](experiments/elastic_mega/README.md) reconnects the job to a dense GPT workload. It can merge contiguous tensor-parallel shards and change data parallelism while keeping the pipeline depth and global batch fixed. Its verifier checks per-rank state digests, sample positions and group membership.

## Offline tests

The following tests cover queue priorities, spare capacity protection, benefit estimates, and retries. The controller tests compile the extension against a [local test fixture](tests/queue_fixture.c). You need a C11 compiler available as `cc`. The tests run without a live cluster.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install pytest==8.3.5
python -B -m pytest -q -p no:cacheprovider \
  tests/test_elastic.py tests/test_megatron_elastic.py \
  tests/test_priority_controller.py tests/test_cover_ctld.py \
  tests/test_dual_ctld.py tests/test_solo.py \
  tests/test_direct_price.py tests/test_direct_retry.py \
  tests/test_priority_accounting.py tests/test_stream_accounting.py
```

## Integration requirements

The quick start and offline tests run without upstream source trees, training data or replay archives. The full integration suite requires external inputs. This repository includes the adapters, test harnesses and setup instructions. It excludes site configuration, training traces and result archives.

### Job manager

Place the matching source tree at `../outputs/CCLD-Runtime/hcu-training-reliability/cluster_manager/` relative to the repository root. Run `python3.12 -B tools/prepare_cm.py`. The tool checks the input against the [pinned checksums](adapters/cm-source.json), applies the patch to a copy, and verifies the result in `.build/cluster_manager/`.

### Cluster controller

Check the [pinned upstream revision and file checksums](adapters/metastack/source.json). Run `python3.12 -B tools/prepare_metastack.py --source /path/to/metastack` to verify that the patch applies without modifying the source tree. Add `--out /path/to/new-tree` to create a patched copy in a new directory.

### Replay and live deployments

The [replay tools](tools/) and [scenario scripts](experiments/) read runtime components and recorded events from `../outputs/`. Some checks also use reference data in `results/`. Replay tests that depend on missing inputs will fail.

The launch scripts and controller retain safeguards specific to the original test environment. Before running on a live cluster, verify site paths, device assignments, allocation permissions, and current resource use. Neither offline test suite requires a `reuse.sh` script.

## Third-party notices

See the [third-party licenses](licenses/) and the [communication adapter notice](experiments/one_side/LICENSE.txt) for the terms covering third-party code and patches.
