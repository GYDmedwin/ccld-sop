# Joint resource coordination

This experiment runs four jobs against one private FrontEnd controller. It reuses the Q3.1 and Q3.2 training workers, job managers, native expansion path and inspection callbacks. Run the kit only with the project's isolated Linux launcher. Each instance uses a separate user, PID and network namespace, a loopback network, simulated GPU resources and CPU training. Never apply the private Slurm configuration to the host scheduler.

## Reproduction

Prepare the pinned sources and archived workload dependencies as for Q3.1. Build two kits from the repository root.

```sh
python -m experiments.c1.package current.tgz
python -m experiments.c1.package --legacy-merge control.tgz
```

Use a clean state directory for each run. The negative control omits only the correction to the allocated GRES total after native expansion. Both kits include the same dispatch logic. A host-specific CPython mount or equivalent network isolation checks must be applied identically to both kits.

## Workload and checks

- C and H each lose one member and cannot continue at reduced scale. C queues first. H has the higher native partition tier. Neither request supplies its own priority.
- A and E can train through a private transport failure. Their managers update their offers during training. The calibration and all actual switches include the same controlled startup delay, longer than the short comparison window.
- The site releases inspection results after all four requests are queued. Only the controller chooses candidates. Each job checks a delivered allocation before acting. Once A has committed on its new host, a second transport failure affects the replacement itself.
- A released node must have no allocated devices and must pass a fresh inspection before reuse. The final audit checks device counters on all thirteen virtual nodes.

The verifier uses controller transitions, acknowledgments, rank-local updates, checkpoints, overlapping gradient and state digests, allocation changes and inspection receipts. Run it on the directory containing `outer.exit`, `accounting.txt` and `result/`.

```sh
python -m experiments.c1.verify RUN_DIRECTORY
python -m experiments.c1.verify --incomplete NEGATIVE_CONTROL_DIRECTORY
```

The diagnostic mode always reports `verified_closed=false`. A missing final inspection or incomplete allocation accounting cannot count as a successful run. This is a resource coordination test. The injected delays and synthetic device events do not measure hardware failure rates or production recovery latency.
