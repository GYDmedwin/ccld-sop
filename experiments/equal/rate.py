"""An event script for a queued quote, independent of the CM rate estimator."""
from dataclasses import replace

WINDOW = 16


def due(previous, common, saved):
    return previous is None or previous[1] != saved or common - previous[0] >= WINDOW


def reprice(initial, common, saved, streams):
    # Past the first estimate use only publication, progress, and local
    # worker times. Keep the initial move speed and handoff estimate.
    if not (WINDOW <= common and 0 < saved <= common and
            initial.update <= common < initial.update + initial.remaining):
        raise ValueError("invalid common step or recovery point")
    if not all(k in streams.get(r, {}) for r in (0, 1) for k in (common, common-WINDOW)):
        return None
    elapsed = max(streams[r][common]["mono"] - streams[r][common-WINDOW]["mono"]
                  for r in (0,1))
    unit = elapsed // (WINDOW * 1000)
    if unit <= initial.typical_fast_us:
        return None
    return replace(initial, update=common, remaining=initial.remaining+initial.update-common,
                   replay=common-saved, stay_us=unit, typical_stay_us=unit)
