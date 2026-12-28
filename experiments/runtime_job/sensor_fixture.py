"""Temporary device files for counterfactual tests. Never change the live driver."""

from .replay import gpu_fixture
from adapters.hardware import HostProbe

# Expected changes to a single, already published event.
SENSOR_ARMS = {
    "hot": "temperature_high",
    "prior_hot": "temperature_high",
    "power_cap": "power_limit",
    "thermal": "thermal_throttle",
    "ppt": "power_throttle",
    "gone": "device_missing",
    "idle": None,
    "read_gap": None,
    "other_hot": None,
}


def history(hotspot=8, ppt=3, idle=120):
    return (
        "Throttler Status: 0x00010001\n"
        f"Hotspot Limit: {hotspot}\nHBM Limit: 0\nPPT Limit: {ppt}\n"
        f"VRHot Limit: 0\nIdle Limit: {idle}\n"
    )


def fixture(root, pci):
    assert root.name == "sys" and not root.exists()
    device = gpu_fixture(root, pci).parents[1]
    bus = root / "bus/pci/devices"
    (bus / "0000:00:01.0").mkdir(parents=True)
    (bus / pci).symlink_to(device)
    folder = device / "hwmon/hwmon4"
    folder.mkdir(parents=True)
    for name, value in dict(
        temp1_input=51000,
        temp1_crit=100000,
        temp1_fault=0,
        temp1_enable=1,
        power1_average=69000000,
        power1_cap=1000000000,
        power1_cap_max=1200000000,
        freq1_input=1500000000,
    ).items():
        (folder / name).write_text(str(value))
    (device / "pp_gfx_limit_info").write_text(history())
    return device, folder


def trial(root, pci, arm):
    device, folder = fixture(root, pci)
    probe = HostProbe(root)
    if arm in ("hot", "other_hot", "prior_hot"):
        (folder / "temp1_input").write_text("102000")
        if arm == "prior_hot":
            # Advance one recorder tick in this private fixture, then cool.
            probe.sensors.last_record -= probe.sensors.interval
            probe.begin_batch()
            (folder / "temp1_input").write_text("50000")
            probe.begin_batch()
    elif arm == "power_cap":
        (folder / "power1_average").write_text("1000000000")
    elif arm in ("thermal", "ppt", "idle"):
        (device / "pp_gfx_limit_info").write_text(
            history(hotspot=8 + (arm == "thermal"), ppt=3 + (arm == "ppt"), idle=125)
        )
        (folder / "freq1_input").write_text("600000000")
    elif arm == "gone":
        (root / "class/drm/card0/device").unlink()
        (root / "bus/pci/devices" / pci).unlink()
    elif arm == "read_gap":
        (folder / "temp1_input").unlink()
        (device / "pp_gfx_limit_info").unlink()
    else:
        raise ValueError(arm)
    return probe
