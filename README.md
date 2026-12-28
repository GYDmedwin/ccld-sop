# CCL-D SOP

CCL-D SOP is a prototype for coordinating reliability operations across three layers of distributed training. The **runtime** gathers evidence about an incident. The **job** decides whether training can continue and where it can safely restart. The **cluster** manages shared nodes, coordinates health checks, and handles requests for operator assistance.

A training process can exit while its host remains healthy. If the original nodes pass a health check, the job can restart on them from a usable checkpoint. If a node is unavailable, the job must obtain a replacement from the cluster. **Process exit, node availability, and resumed training each require separate evidence.**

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

## How the layers coordinate

| Layer | Responsibility | Code |
| --- | --- | --- |
| Runtime | Report the symptom, associated ranks, communication group, training step, and any relevant hardware observations. An event ID and version link updates even when the root cause is unknown. | [Event schema](ccld_sop/runtime.py) · [Event collection](adapters/runtime_events.py) · [Hardware probes](adapters/hardware.py) |
| Job | Choose an action using progress confirmed across ranks, usable checkpoints, and node health checks. If training continues at reduced throughput, reassess the benefit of replacing a node as the job progresses. | [Decision policy](ccld_sop/policy.py) · [Benefit estimates](ccld_sop/benefit.py) · [Execution and confirmation](adapters/coordination.py) |
| Cluster | Distinguish action reports, requests for operator assistance, and resource requests. Scope grants to a job, execution attempt, and membership epoch. Track returned nodes and their health checks. | [Action and assistance messages](ccld_sop/impact.py) · [Resource interface](ccld_sop/capacity.py) · [Controller extension](adapters/metastack/controller/) |

The job can act within its existing allocation and report the action separately from subsequent training progress. It must obtain a grant before using an additional node. A grant confirms permission to use the node. Only fresh progress from the training ranks confirms that training has resumed.

## Offline tests

The following tests cover queue priorities, spare capacity protection, benefit estimates, and retries. The controller tests compile the extension against a [local test fixture](tests/queue_fixture.c). You need a C11 compiler available as `cc`. The tests run without a live cluster.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install pytest==8.3.5
python -B -m pytest -q -p no:cacheprovider \
  tests/test_priority_controller.py tests/test_cover_ctld.py \
  tests/test_dual_ctld.py tests/test_solo.py \
  tests/test_direct_price.py tests/test_direct_retry.py \
  tests/test_priority_accounting.py tests/test_stream_accounting.py
```

## Integration requirements

The two test suites above run independently of the upstream source trees, training data, logs, and replay archives. The repository omits those inputs, so running the full test suite requires additional setup.

### Job manager

Place the matching source tree at `../outputs/CCLD-Runtime/hcu-training-reliability/cluster_manager/` relative to the repository root. Run `python3.12 -B tools/prepare_cm.py`. The tool checks the input against the [pinned checksums](adapters/cm-source.json), applies the patch to a copy, and verifies the result in `.build/cluster_manager/`.

### Cluster controller

Check the [pinned upstream revision and file checksums](adapters/metastack/source.json). Run `python3.12 -B tools/prepare_metastack.py --source /path/to/metastack` to verify that the patch applies without modifying the source tree. Add `--out /path/to/new-tree` to create a patched copy in a new directory.

### Replay and live deployments

The [replay tools](tools/) and [scenario scripts](experiments/) read runtime components and recorded events from `../outputs/`. Some checks also use reference data in `results/`. Replay tests that depend on missing inputs will fail.

The launch scripts and controller retain safeguards specific to the original test environment. Before running on a live cluster, verify site paths, device assignments, allocation permissions, and current resource use. Neither offline test suite requires a `reuse.sh` script.

## Third-party notices

See the [third-party licenses](licenses/) and the [communication adapter notice](experiments/one_side/LICENSE.txt) for the terms covering third-party code and patches.
