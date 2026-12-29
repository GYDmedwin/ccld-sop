# Job-directed communication rerouting

This pilot tests an in-place path change on two eight-device training hosts.
Each rank has one peer in a two-rank data-parallel group. Tensor and pipeline
parallelism run within each host. The controller and the training ranks run
in separate processes. The job keeps its original allocation throughout.

The default kit tests a drained boundary. The [in-flight kit](INFLIGHT.md)
interrupts a transfer during a collective and uses the same job planner.

## Authority and evidence

1. At a drained update boundary, the [communication plugin](../one_side/net.cpp)
   reads both directions of each primary queue pair and checks the alternate
   paths. It records observations without switching. The [runtime adapter](../../adapters/route_worker.py)
   uses the existing CPU control group to collect the current rank instances,
   last completed update, peer, error count and ability to execute. The leader
   forwards this snapshot over a local socket. Healthy training steps do not
   perform this exchange.
2. The [job planner](../../adapters/cm.py) invokes the [decision policy](../../ccld_sop/reroute.py).
   It checks the execution identity, registered DP groups, progress, worker
   exits, outstanding actions and the evidence from both endpoints. It can
   authorize a specific set of pairs or withhold permission. A previously
   published decision to continue training grants no permission to reroute.
3. The [job adapter](../../adapters/reroute.py) records the decision before replying.
   The control group broadcasts the response. Each worker validates the request
   and targets. The plugin checks its local queue pairs and completion counters
   again before changing paths. All ranks must acknowledge execution before
   training can advance. A missing or mismatched reply, or a failed execution,
   stops this run without claiming success.
4. [Delivery checks](../one_side/boundary.py) match both directions to the authorized
   pairs and the next update. [Operation reporting](../../adapters/impact.py)
   requires matching delivery receipts, followed by a later common training
   update to confirm resumption. The cluster-facing operation ID uses the first
   16 hex digits of the request ID. No new node grant is involved.

## Drained boundary scope

The controlled fault interrupts only the job's own RDMA queue pairs on the
second host between updates 40 and 41. It does not disable a physical device.
One switch per execution is supported. The fixed-layout executor requires
a drained boundary. Errors during an outstanding transfer fail closed in
managed mode. The experiment does not establish recovery from arbitrary
mid-transfer faults, a crashed rank, or a lost host.

## Reproduce

Use Python 3.12 and the matching external runtime and native RDMA sources.
The kit builder checks the job manager patch and includes content hashes.
Run the following commands from the repository root.

```bash
python3.12 -B -m pytest -q tests/test_job_reroute.py tests/test_pre_switch.py tests/test_native_gate.py
python3.12 -B -m experiments.job_gate.package /path/to/new/src.tgz
```

Set `SOP_PILOT_DIR` to the existing site directory containing the shared
`train.lock` and the site's `idle` device probe. Use a fresh private directory
on the test site for each batch. Check the
site environment script, shared training lock, authorized running allocation,
current step membership, and the actual device use before running. The
[launcher](reuse.sh) rechecks these conditions and starts short steps
within an existing allocation. It does not submit or cancel jobs.

```bash
tar xzf src.tgz reuse.sh step.sh env.sh
bash reuse.sh "$JOB_ID" "$PAIR" legacy2 job2 job3 legacy3
```

The numeric suffix matches trials **within** the same step. The legacy
comparison requires a dedicated test build and an explicit switch. The
`job` arm supplies observations to the planner. The `deny` arm withholds
the affected endpoints' readiness evidence. The `hold` arm supplies the
same valid transport observations as `job` but stages an unresolved handoff
in the job's existing hold record. Both negative controls stop after update
40 if the planner withholds permission. Only the negative-control harness
treats that outcome as an expected end of the trial.

Retain the step log, control log, probe and training step IDs, accounting,
exit status and result tree. From the repository root, verify those records
with the following command.

```bash
python3.12 -B -m experiments.job_gate.score /path/to/batch-a /path/to/batch-b
```

The verifier checks all rank updates, communication receipts, decision
ordering, loss traces and parameter and optimizer fingerprints. It computes
durations on one clock at a time. Rank 0 measures the request round trip and
broadcast. The fault step includes the entire interval between updates 40
and 41. Normal and post-switch throughput use updates 17–40 and 42–96.
The `matched` section pairs the two modes on the same hosts and within the
same allocation step. Use `--separate` for different builds.
