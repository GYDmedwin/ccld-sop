# Elastic checkpoint restart on Megatron-Core

This integration uses the [existing GPT workload](../one_side/train.py), Megatron-Core's non-interleaved pipeline schedule, distributed data parallelism and ordinary FP32 AdamW. The job reuses [the checkpoint executor](../../adapters/checkpoints.py) and [the job-level selector](../../ccld_sop/elastic.py). The upstream training installation stays unchanged.

## Two-host shrink test

* The runtime reports the actual process, host, PCI device, tensor, pipeline and data groups, step receipts, sample cursor and device memory. A confirmed process exit and an unavailable device are separate inputs. The test supervisor terminates exactly one of its own paused children and excludes the corresponding device in this execution. It does not reset a GPU, change a network interface or modify scheduler node state.
* The [backend](../../adapters/megatron_elastic.py) enumerates supported layouts. It holds the pipeline depth fixed, accepts integral merges of contiguous tensor shards and requires an integral number of microbatches per replica at the original global batch. Rank order is TP, PP, DP. Each profile uses a balanced placement within the two hosts. The job checks memory, ownership, sample progress and expected shard identities. It compares loading plus training from the saved step. Estimated load time scales the measured checkpoint write time by the merge factor. Step time scales with inverse worker count. These estimates only rank local options. They exclude process startup and are unsuitable as an end-to-end recovery forecast.
* The job retires the complete old group and checks the live Slurm step and the saved files again. The [loader](../../adapters/megatron_shards.py) uses the selected groups and Megatron's parameter partition dimensions to reconstruct the parameters and both moment tensors. It verifies replicated values, optimizer steps, global batch and sample position. Each rank converts the restored state back to the source shard coordinates and reports its digest. The job checks all digests and a common update before releasing the test barrier. This barrier lets the experiment record the first update separately from later progress.
* A smaller group changes active ranks within the same step. The cluster still owns the allocation. The two-host test ends here. The three-host mode below continues to run and price an optional replacement.

### Validation

The uninterrupted control and the interrupted run start with identical seeds, input sample IDs and layout. Sample IDs determine token generation independently of rank. The loss logger clones the per-sample value before the pipeline scales its backward tensor by the number of microbatches. Comparison with the uninterrupted run uses the original shard coordinates. A separate test-only reference uses the control's saved tensors, reconstructs each entire stage tensor, then repartitions it for the actual target layout and sets AdamW state directly. It never participates in the decision.

The workload starts on two eight-device hosts, each holding a complete data replica. The checkpoint is local to each host. The two-host test covers a single group restart, two pipeline stages, dense unstrided tensors, no dropout, no learning-rate schedule and a fixed global batch within a run. It cannot recover a lost host, missing storage or a distributed optimizer checkpoint. It does not claim general support for Megatron's distributed checkpoint formats. The test excludes one device after a completed update. It does not measure hardware fault detection or a mid-kernel interruption.

### Reproduction

Run the selector and loader tests locally. The tensor test uses PyTorch when installed.

```bash
python3.12 -B -m pytest -p no:cacheprovider -q tests/test_megatron_elastic.py
```

A live run requires the prepared job manager sources, the runtime and checkpoint helpers used by the other training tests, the site environment, a pre-authorized allocation, and a private shared workspace. The package builder reuses the existing two-host step guard. It does not connect to a cluster.

```bash
python3.12 -B -m experiments.elastic_mega.package /path/to/new/src.tgz
```

On the authorized site, check current assignments, other steps, processes and memory first. In that fresh private directory, with the existing allocation and two confirmed idle hosts selected, run the following. Set the site environment and coordination paths as for the existing job gate. The driver accepts batch 8 or 12. Only the fault injector reads DROP_RANK. The launcher accepts the layout chosen by the job.

```bash
tar xzf src.tgz reuse.sh step.sh env.sh
export HG_PARENT=test ELASTIC_GLOBAL_BATCH=12 DROP_RANK=2
bash reuse.sh "$JOB_ID" "$HOST_PAIR" elastic >control.log 2>&1
printf '%s\n' "$?" >outer.exit
```

Verify the archived receipts without a cluster. The verifier also accepts the first pilot's scaled loss log and marks those reconstructed values separately.

```bash
python3.12 -B -m experiments.elastic_mega.verify /path/to/receipts
```

## Live return to the original layout

The [three-host test](online.py) runs a reduced training group while a private scheduler considers a whole-host exchange. Only two hosts train at a time. The outer allocation stays intact. The isolated controller starts with two assigned hosts and a third under inspection. It operates on virtual names mapped to the physical hosts in this step. No outer scheduler node is drained or transferred.

* The Job starts a new coordination session after the first common update. It carries forward the original slot order, parallel groups, excluded device, global batch and target. A request from the old epoch has no authority here.
* [ReturnToSize](../../adapters/elastic_return.py) reads two complete windows of optimizer updates in the reduced group. The Job compares them with warm windows from the original layout of the same workload. The initial shrink pause is a proxy for the next handover. Both rates exclude checkpoint I/O. The verifier separately measures elapsed time including checkpoint writes and replay.
* The Job uses the existing asynchronous quote, optional request, revision, delivery and return operations. A quote with unknown availability prices a hypothetical immediate switch. It conveys no right to stop the active group. At delivery the Job reevaluates remaining work and replay from the most recent verified save. The request carries aggregate work estimates. Checkpoint paths, tensors and rank mappings remain local until execution.
* The [runtime](online_worker.py) exports canonical TP shards on the retained replica. Every replica computes hashes covering parameters, AdamW state and sample position. The Job accepts a new index only after all writers agree. A granted target replaces the constrained host at its original slots. The old group exits together at an update boundary. The new peer receives its shards over the DP groups. The Job verifies new membership, shard hashes, the sample cursor and the first common update before acknowledging the allocation and releasing the old host. An unused grant is returned without stopping training. Each returned host is checked independently.

The online workload uses DP2/TP4/PP2 initially, a fixed global batch of 12 and a fault on the second host. It requires a surviving local copy of all canonical shards on the first host. Its per-step Gloo gather supports the test's verification and stop barrier. There is no per-step call to the scheduler. The elapsed comparison covers this instrumentation and a single controlled failure. It does not establish performance bounds or support arbitrary parallelism changes.

### What reaches the cluster

The original group reports the verified reduction in worker count through the existing operation channel. Training can continue while that notice is in transit. The same job still owns both hosts. The next group can request a replacement under its own generation after the previous capacity session has closed. An operation notice neither requests nor returns a host.

An optional move keeps its request ID across new measurements and checkpoints. If its delivery reply is still pending, a new measurement window, committed checkpoint or verdict can trigger a read-only lookup. The shared controller adapter enables this path by default. It checks the original request before and after reading actual membership, device assignments and the owner of the incoming host. It can reconstruct a minimal receipt without a cached delivery. A queue position, an offer or an inconclusive lookup conveys no authority. This path requires the original outstanding request and a live job session. The job evaluates a verified delivery against current progress and the latest usable checkpoint, then uses the host or returns it. A second copy cannot trigger a second handover.

The cost of restarting a smaller group on existing hosts can differ from moving onto a new host. The online test accepts earlier verified runs through repeated `--history /path/to/run` options when building the bundle. It extracts only completed replacements and reuses the Job's existing handover estimator for the same ordered hosts, model shape, parallel layout and batch. The current attempt and repeated records for the same attempt are excluded. The original local restart time remains a cold-start fallback. History provides an estimated duration. The current progress, measured throughput and usable checkpoint determine the decision.

### Running the pair

Build one bundle with the same frozen inputs as the [private scheduler test](../hybrid_grant). Use a separate fresh directory for each run. Before each one, select three idle hosts in an authorized allocation and check the actual job, active steps, device processes and memory. The existing reuse script repeats the checks. Apply the same training environment and isolated controller configuration on both runs.

```bash
python3.12 -B -m experiments.elastic_mega.package /path/to/src.tgz --online
```

On the test site, place that bundle at `src.tgz` in the run directory. Set `HG_REPLY_DELAY=0` for an ordinary reply and `HG_REPLY_DELAY=210` to delay the original reply after the isolated controller grants the resource. An independent read can now confirm delivery earlier. Both runs may therefore choose the same action. Training continues during the wait.

```bash
tar xzf src.tgz reuse.sh step.sh env.sh
export HG_PARENT=test ELASTIC_GLOBAL_BATCH=12 DROP_RANK=11
export GROW_WIDTH=1280 GROW_SEQ=1024 GROW_END=704 GROW_SAVE=32
export HG_READY_AFTER=12 HG_REPLY_DELAY
rc=0
bash reuse.sh "$JOB_ID" "$HOST_TRIO" >control.log 2>&1 || rc=$?
printf '%s\n' "$rc" >outer.exit
```

Two optional controls default to zero.

* `HG_LOOKUP_OUTAGE` delays visibility through the independent lookup for a number of seconds after the native claim. Keep the primary reply delay fixed to compare different times of confirmation. The delay starts after the isolated controller has already assigned the node. `HG_READY_AFTER` separately controls when the spare can pass inspection.
* `GROW_STRAGGLER_MS` makes the last worker of the reduced group wait inside each timed update, after device synchronization. This emulates a slow process on the constrained host. Both members of a pair must use the same setting. No change is made to the measured rates, saved state or policy. At zero delay the smaller group may run faster and never request a host.

Run the verifier on each archive. It distinguishes a local operation record from an accepted notification and identifies decisions that used a read-only lookup. It matches each released node to a new inspection round, reads the physical device and port evidence, and checks the final allocation and free-device count in the isolated controller. Use the paired comparison only when the first run switched hosts and the second returned an unused delivery. The paired estimate for a hypothetical late switch reuses the measured full-size suffix and handover from the first run.

```bash
python3.12 -B -m experiments.elastic_mega.verify_online /path/to/run
python3.12 -B -m experiments.elastic_mega.verify_online /path/to/early /path/to/delayed
```

### Verifying progress after an intervention

The online driver returns the original workers' final committed step, sample count and global batch with their exit receipts. The replacement planner follows the verified successor through the existing step inbox. The request ID continues to identify the actual intervention. A move that addresses an outstanding degradation also names that earlier operation.

Keep three milestones separate. The first post-load update proves that training resumed. Reaching the previous sample count finishes replay. Only a later update adds work. A batch of receipts can cross both boundaries at once. The site records the first observed crossing and suppresses a second notification for new work alone.

The two existing training windows use the same fixed-work reference across both changes of membership. The timed region excludes checkpoint export, controller delays and restart downtime. A stable result means both measured windows are within the existing tolerance. A window containing the first cold update cannot establish a rate.

For archives that include the extended records, the single-run verifier also matches the Job ledger to controller receipts, the site case, and the per-revision delivery record. It checks each file delivered to the isolated test mailbox. A controller acknowledgement or inbox write cannot establish that a person read the message. Earlier archives retain their original evidence level.
