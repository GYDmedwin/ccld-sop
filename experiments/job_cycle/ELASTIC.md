# Restarting a job on its remaining devices

If a worker exits and its device is unavailable, the job may be able to resume from the same checkpoint with a different partition. This optional path borrows one idea from [Elastor](https://doi.org/10.1145/3774934.3786445). The checkpoint identifies slices of training state independently of the workers that saved them. The job can assign those slices to a smaller group.

## Decision and execution

Bind the existing checkpoint executor with `session.bind_checkpoint(retire, launch, elastic=reader)` before enabling execution. The reader is optional. Without it the fixed-layout path is unchanged.

1. When an interrupted job needs a checkpoint restart, `reader(binding, directory, step)` returns a [Snapshot](../../ccld_sop/elastic.py). It identifies the run and saved state, the sample cursor, global batch, training goal, device budgets and supported partitions. Each partition specifies rank placement, communication groups, peak memory, estimated load and step times, and expected model and optimizer digests. The backend is responsible for proving that these are valid partitions of the same computation. Zero budget marks an unavailable device. Missing readings mean the job cannot safely decide.
2. The job considers only original devices on healthy, authorized hosts. It compares feasible partitions by `load_s + (goal_step - saved_step) * step_s`, which counts any work that will be repeated. A process exit alone does not justify shrinking. A whole-host loss without a viable local placement falls back to the existing replacement path. Unverified evidence or a partial device loss with no compatible local partition leaves the job waiting for review.
3. The [coordinator](../../adapters/coordination.py) reuses the existing shrink action with scope `elastic_checkpoint`. The [executor](../../adapters/checkpoints.py) checks the chosen layout before stopping any worker. The stop command names the full old group. Once every old writer has exited or been fenced, the job rechecks the allocation, checkpoint and placement. A changed decision invalidates the launch.
4. The launch command names the next epoch, target hosts, devices and groups, checkpoint identity, sample cursor and global batch. The runtime loads the specified shards. The job checks the actual members, each restored digest, sample progress and a common update after loading. Replaying an old update proves that training resumed. Only progress past the old high-water mark counts as new work.

This path changes the training group within an existing allocation. It issues no request for extra capacity and releases no devices. It does not compare a local restart with waiting for a replacement. The example covers a single restart and a fixed global batch.

## Reproduce locally

Run the selector tests from the repository root with Python 3.12 and pytest.

```bash
python3.12 -B -m pytest -q -p no:cacheprovider tests/test_elastic.py
```

The integration tests and [CPU example](elastic.py) need the prepared job manager in `.build`, its dependencies and the runtime modules used by [the replay harness](../../tools/replay_cm.py). The example also needs PyTorch with Gloo and NumPy. Use fresh output directories and leave assertions enabled.

```bash
python3.12 -B -m pytest -q -p no:cacheprovider tests/test_elastic_dispatch.py
python3.12 -B -m experiments.job_cycle.elastic ./run-wide --last-budget 4096
python3.12 -B -m experiments.job_cycle.elastic ./run-tight --last-budget 1536
```

Each run trains a small tensor-parallel classifier with four CPU workers, both uninterrupted and with one worker exiting after an update. The loader reconstructs weights and AdamW state by row. `result.json` records the job's choice, resumption proof, loss comparison and final errors. Hosts, device availability, memory budgets and cost estimates are simulated. The example measures state correctness only. General heterogeneous partition search and GPU training require a backend adapter.
