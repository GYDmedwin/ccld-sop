"""Exercise the Megatron backend contract without a cluster or model download."""

from copy import deepcopy

import pytest

from adapters.megatron_elastic import catalogue, digest, groups, pieces
from ccld_sop.elastic import select
from ccld_sop.policy import Resources


BIND = dict(attempt="trial", epoch=0)
SLOTS = [(host, str(i)) for host in ("a", "b") for i in range(8)]


def row(rank):
    host, device = SLOTS[rank]
    return dict(
        **BIND,
        host=host,
        device=device,
        rank=rank,
        peak=10,
        train_s=1.0,
        saved=dict(
            index=rank % 8,
            tp=4,
            pp=2,
            dp=2,
            cursor=24,
            step=2,
            digest=digest(rank % 8),
            write_s=0.1,
        )
    )


def read(rows, inventory):
    return catalogue(BIND, rows, inventory, step=2, end=6, batch=12, tp=4, pp=2)


def choose(inventory):
    shot = read([row(i) for i in range(16)], inventory)
    return select(
        shot,
        binding=BIND,
        step=2,
        common=3,
        samples=36,
        original=SLOTS,
        resources=Resources(owned=frozenset("ab"), ready=frozenset("ab")),
    )


@pytest.mark.parametrize("lost", range(16))
def test_placement_follows_lost_device_and_preserves_global_batch(lost):
    budget = dict.fromkeys(SLOTS, 80)
    assert choose(budget) is None
    budget[SLOTS[lost]] = 0
    hosts, cmd, proofs = choose(budget)
    assert SLOTS[lost] not in zip(hosts, cmd["devices"])
    assert len(hosts) == 12 and cmd["name"] == "dp3-tp2-pp2"
    assert cmd["consumed_samples"] == 24 and cmd["global_batch"] == 12
    assert proofs[0] == proofs[4] == proofs[8] == digest([digest(0), digest(1)])
    assert proofs[3] == proofs[7] == proofs[11] == digest([digest(6), digest(7)])
    assert ["PP", [9, 11]] in cmd["groups"]
    assert ["DP", [3, 7, 11]] in cmd["groups"]
    assert ["TP", [6, 7]] in cmd["groups"]


def test_feasible_width_depends_on_memory():
    budget = dict.fromkeys(SLOTS, 12)
    budget[SLOTS[11]] = 0
    assert choose(budget)[1]["name"] == "dp1-tp4-pp2"
    del budget[SLOTS[11]]
    with pytest.raises(ValueError):
        choose(budget)


def test_same_device_failure_with_a_different_batch():
    inventory = dict.fromkeys(SLOTS, 80)
    inventory[SLOTS[2]] = 0
    assert choose(inventory)[1]["name"] == "dp3-tp2-pp2"
    rows = [row(i) for i in range(16)]
    for x in rows:
        x["saved"]["cursor"] = 16
    shot = catalogue(BIND, rows, inventory, step=2, end=6, batch=8, tp=4, pp=2)
    assert "dp3-tp2-pp2" not in {x.name for x in shot.profiles}
    hosts, command, _ = select(
        shot,
        binding=BIND,
        step=2,
        common=3,
        samples=24,
        original=SLOTS,
        resources=Resources(owned=frozenset("ab"), ready=frozenset("ab")),
    )
    assert len(hosts) == 8 and command["name"] == "dp1-tp4-pp2"
    assert command["global_batch"] == 8 and command["consumed_samples"] == 16


@pytest.mark.parametrize(
    "key,value",
    [("index", 1), ("cursor", 25), ("step", 1), ("digest", "bad"), ("tp", 2)],
)
def test_incoherent_save(key, value):
    rows = [row(i) for i in range(16)]
    rows[8]["saved"][key] = value
    with pytest.raises(ValueError):
        read(rows, dict.fromkeys(SLOTS, 100))


def test_mapping():
    assert list(pieces(4, 2, 2, 6)) == [4, 5]
    with pytest.raises(ValueError):
        pieces(4, 3, 2, 0)
    assert len(groups(2, 2, 3)) == 16


def test_megatron_axes_round_trip_and_training(tmp_path):
    torch = pytest.importorskip("torch")
    from adapters.megatron_shards import capture, restore, signature, split

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.row = torch.nn.Parameter(
                torch.arange(16, dtype=torch.float32).view(4, 4)
            )
            self.col = torch.nn.Parameter(
                torch.arange(16, dtype=torch.float32).view(4, 4)
            )
            self.repl = torch.nn.Parameter(torch.ones(4))
            for p, dim in ((self.row, 0), (self.col, 1)):
                p.tensor_model_parallel = True
                p.partition_dim = dim
                p.partition_stride = 1

    def new():
        net = Net()
        return net, torch.optim.AdamW(net.parameters(), lr=0.01)

    def update(model, opt):
        opt.zero_grad()
        sum(p.square().sum() for p in model.parameters()).backward()
        opt.step()

    net, opt = new()
    update(net, opt)
    old = capture(net, opt, 1, 12)
    parts = split(old, 2)
    assert torch.equal(parts[1]["tensors"]["row"]["weight"], net.row[2:])
    assert torch.equal(parts[1]["tensors"]["col"]["weight"], net.col[:, 2:])
    after, adam = new()
    actual = restore(after, adam, parts, 1, 12)
    assert actual == digest([signature(x) for x in parts])
    update(net, opt)
    update(after, adam)
    assert parts[0]["tensors"]["row"]["step"].item() == 1
    assert signature(capture(net, opt, 2, 24)) == signature(capture(after, adam, 2, 24))
    # The next save comes from the running, merged layout, after another
    # real optimizer step. Each original shard must be independently loadable.
    from adapters.megatron_shards import export_parts

    latest = capture(after, adam, 2, 24)
    hashes = export_parts(latest, [0, 1], tmp_path)
    assert hashes == export_parts(latest, [0, 1])
    for i in range(2):
        item = torch.load(tmp_path / f"{i}.pt", weights_only=True)
        target, target_opt = new()
        target.row.data = target.row.data[:2].clone()
        target.col.data = target.col.data[:, :2].clone()
        assert restore(target, target_opt, [item], 2, 24) == digest([hashes[i]])
        update(target, target_opt)
        assert all(target_opt.state[p]["step"].item() == 3 for p in target.parameters())
    bad = [deepcopy(x) for x in parts]
    bad[0]["tensors"]["repl"]["exp_avg"][1] += 1
    with pytest.raises(ValueError, match="replica"):
        restore(*new(), bad, 1, 12)
    after.row.partition_stride = 2
    with pytest.raises(ValueError, match="unsupported"):
        capture(after, adam, 2, 24)
