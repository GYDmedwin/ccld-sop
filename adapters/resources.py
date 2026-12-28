"""Read current CM inventory without allocating, excluding, or releasing a node."""

from tempfile import NamedTemporaryFile
from ccld_sop.policy import Resources


def inspect_hosts(detector, hosts):
    """Require a complete partition. A broken probe is never a negative test."""
    with NamedTemporaryFile(mode="w") as stream:
        stream.writelines(h + "\n" for h in hosts)
        stream.flush()
        passed, failed, valid = detector.run_nhc(stream.name)
    if (
        not valid
        or set(passed) & set(failed)
        or set(passed) | set(failed) != set(hosts)
    ):
        return None
    return frozenset(passed), frozenset(failed)


def recheck(manager, hosts, down):
    """Only probe the current job's own hosts. Unknown is different from failed."""
    pool = manager.ctx.node_pool_proxy
    with pool.pool_lock:
        local = set(pool.normal_nodes())
        spares = list(pool.backup_nodes())
        # Use the existing blacklist as a filter, never mutate it from a log hint.
        bl = pool.bl_mgr.allocate_nodes(sorted(local), required_count=len(local))
        spares = [h for h in spares if h in bl.healthy_nodes]
        unavailable = set(pool.abnormal_nodes()) | set(down) | set(bl.rejected_nodes)
    if manager.slurm_mgr is None:
        owned = local | unavailable
    else:
        ok, assigned = manager.slurm_mgr.get_job_nodes(verbose=False)
        if not ok or not assigned:
            return Resources(unavailable=frozenset(unavailable))
        owned = set(assigned)
        unavailable.update(set(hosts) - owned)
    # This pool is job-local. Do not include ranks on a loan or inactive grants.
    scoped = (local & owned) - unavailable
    candidates = [n for n in dict.fromkeys([*hosts, *spares]) if n in scoped]
    inspected = inspect_hosts(pool.detector, candidates) if candidates else None
    passed, failed = inspected or (frozenset(), frozenset())
    unavailable.update(failed)
    return Resources(
        passed,
        frozenset(unavailable),
        tuple(h for h in spares if h in passed),
        frozenset(owned),
        failed | (frozenset(down) & owned),
    )
