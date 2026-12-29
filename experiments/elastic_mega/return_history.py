"""Use the Job's existing handover estimator for the same placement and workload."""

from adapters.performance import handover


def profile(config, hosts):
    # This pilot always restores the same 12 -> 16 layout on the third host.
    # The remaining number of steps is a benefit input, not a load-time class.
    return dict(
        hosts=list(hosts),
        **{key: config[key] for key in ("tp", "pp", "batch", "width", "sequence")}
    )


def timing(config, hosts, attempt, history, fallback):
    offer = dict(profile=profile(config, hosts), history=history)
    if handover(dict(offer, attempt=attempt), None) is None:
        return dict(pause_s=fallback)
    return offer
