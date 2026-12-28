from experiments.direct.price import beneficial, quote


def observations():
    # Local clocks have no shared origin. Rank 1 takes 160 ms after repair.
    return {
        r: {
            i: dict(
                rank=r,
                step=i,
                samples=6 * i,
                worker_pid=r + 5,
                event="update",
                mono=r * 10**13
                + 40_000_000 * i
                + (110 + r * 10) * 10**6 * max(0, i - 40),
            )
            for i in range(1, 101)
        }
        for r in (0, 1)
    }


def calibration():
    row = dict(
        kind="replacement",
        profile="model",
        attempt="probe",
        before_tps=120,
        after_tps=120,
        pause_s=3,
    )
    return dict(profile="model", history=[row], repair_step=41)


def test_launcher_work_and_boundary():
    streams, profile = observations(), calibration()
    work = quote(streams, 73, 72, 100, profile)
    assert work == dict(
        update=73,
        remaining=27,
        replay=1,
        fast_us=40000,
        stay_us=160000,
        pause_ms=3000,
        typical_fast_us=40000,
        typical_stay_us=160000,
        typical_pause_ms=3000,
    )
    assert beneficial(work, 0.199)
    assert not beneficial(work, 0.2)
    assert not beneficial(quote(streams, 73, 64, 100, profile))
    assert not beneficial(None)
    assert not beneficial(work, -1)
    # Post-quote changes cannot affect the quote.
    del streams[1][74]
    assert quote(streams, 73, 72, 100, profile) == work


def test_launcher_rejects_unavailable_or_invalid_measurements():
    streams, profile = observations(), calibration()
    for k, saved in [(72, 64), (73, None), (73, 0), (73, 74), (100, 72)]:
        assert quote(streams, k, saved, 100, profile) is None
    for key, val in [("worker_pid", 77), ("samples", 0), ("mono", 1), ("rank", 0)]:
        altered = observations()
        altered[1][62][key] = val
        assert quote(altered, 73, 72, 100, profile) is None
    del streams[0][58]
    assert quote(streams, 73, 72, 100, profile) is None


def test_launcher_calibration_and_repair_boundary():
    streams, profile = observations(), calibration()
    first = profile["history"][0]
    profile["history"] += [
        first,
        dict(first, profile="other", attempt="ignored"),
        dict(first, attempt="second", after_tps=60, pause_s=5),
    ]
    work = quote(streams, 73, 72, 100, profile)
    assert (work["fast_us"], work["typical_fast_us"]) == (80000, 53334)
    assert (work["pause_ms"], work["typical_pause_ms"]) == (5000, 4000)
    assert not beneficial(work)
    assert quote(streams, 73, 72, 100, dict(profile, repair_step=42)) is None
    assert quote(streams, 73, 72, 100, dict(profile, history=[])) is None
    first["after_tps"] = float("nan")
    assert quote(streams, 73, 72, 100, profile) is None
