"""Real Megatron-Core GPT. The parent owns fault injection and launch decisions."""

import json
import os
from pathlib import Path
import socket
import time
from datetime import timedelta
from statistics import median

import torch
import torch.distributed as dist
from train import (
    build_model,
    get_forward_backward_func,
    mcore,
    mpu,
    model_parallel_cuda_manual_seed,
    VOCAB,
    gpu_address,
    report_step,
)
from adapters.megatron_elastic import pieces, digest
from adapters.megatron_shards import capture, signature, split, restore


def loss_function(output):
    # The pipeline scales the differentiable loss in place for accumulation.
    # Preserve the original per-sample value even when DP changes.
    loss = output.float().mean()
    return loss, {"loss": loss.detach().clone()}


def reference_load(model, opt, cfg, step, cursor):
    """Test-only full reconstruction from the uninterrupted control's files.

    Use the actual pipeline and tensor group coordinates. No calls to the
    elastic loader, its source-index mapping or optimizer deserialization.
    """
    stage = mpu.get_pipeline_model_parallel_rank()
    tp = mpu.get_tensor_model_parallel_world_size()
    rank = mpu.get_tensor_model_parallel_rank()
    base = Path("reference") / f"iter_{step:07d}"
    files = [
        torch.load(
            base / f"{stage * cfg['tp'] + i}.pt", weights_only=True, map_location="cpu"
        )
        for i in range(cfg["tp"])
    ]
    assert all((x["cursor"], x["step"]) == (cursor, step) for x in files)
    with torch.no_grad():
        for name, param in model.named_parameters():
            for key in ("weight", "step", "exp_avg", "exp_avg_sq"):
                values = [x["tensors"][name][key] for x in files]
                if key != "step" and tp == cfg["tp"]:
                    loaded = values[rank].clone()
                elif key == "step" or values[0].shape == param.shape:
                    if not all(torch.equal(values[0], v) for v in values):
                        raise ValueError("nonidentical replicas")
                    loaded = values[0].clone()
                else:
                    (dim,) = [
                        i
                        for i, (a, b) in enumerate(zip(values[0].shape, param.shape))
                        if a != b
                    ]
                    loaded = torch.cat(values, dim).chunk(tp, dim)[rank].clone()
                if key == "weight":
                    param.copy_(loaded)
                elif key == "step":
                    opt.state[param][key] = loaded
                else:
                    opt.state[param][key] = loaded.to(param.device)


def compare(current, refs):
    """Report errors in the original TP coordinates, without dropping replicas."""
    result = {}
    for observed, base in zip(split(current, len(refs)), refs):
        if (
            observed["step"],
            observed["cursor"],
            observed["dims"],
            observed["group"],
        ) != (base["step"], base["cursor"], base["dims"], base["group"]):
            raise ValueError("changed training cursor or optimizer metadata")
        for name, params in observed["tensors"].items():
            for k, v in params.items():
                target = base["tensors"][name][k]
                assert v.shape == target.shape and v.dtype == target.dtype
                err = (v.double() - target.double()).abs()
                assert torch.isfinite(err).all()
                d = result.setdefault(
                    k, dict(max_abs=0.0, sse=0.0, ref_sq=0.0, count=0)
                )
                d["max_abs"] = max(d["max_abs"], err.max().item())
                d["sse"] += err.square().sum().item()
                d["ref_sq"] += target.double().square().sum().item()
                d["count"] += err.numel()
    return result


def train():
    path = Path(os.environ["OUT"])
    cmd = json.loads((path / "command.json").read_text())
    phase = cmd["phase"]
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    attempt, epoch = cmd["attempt"], cmd["epoch"]
    dev = torch.device("cuda", local)
    assert torch.version.hip and torch.cuda.device_count() == 8
    torch.set_num_threads(1)
    torch.cuda.set_device(dev)
    host = socket.gethostname().split(".")[0]
    assert (host, str(local)) == (cmd["hosts"][rank], cmd["devices"][rank])
    meta = dict(
        rank=rank,
        instance=f"{phase}-{epoch}-{rank}",
        attempt=attempt,
        epoch=epoch,
        device=str(local),
        host=host,
    )
    receipts = path / f"steps-{rank}.jsonl"
    os.environ["CCLD_SOP_RECEIPT"] = json.dumps(dict(meta, path=str(receipts)))
    os.environ.pop("CCLD_SOP_Q2", None)
    world = len(cmd["hosts"])
    dims = {a: len(g) for a, g in cmd["groups"] if rank in g}
    tp, pp, dp = dims["TP"], dims["PP"], dims["DP"]
    cfg = cmd["config"]
    batch, seq = cfg["batch"], cfg["sequence"]
    assert world == tp * pp * dp and pp == cfg["pp"] and batch % dp == 0
    dist.init_process_group("nccl", timeout=timedelta(seconds=110))
    control = dist.new_group(backend="gloo", timeout=timedelta(seconds=130))
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        order="tp-cp-ep-pp-dp",
        create_gloo_process_groups=False,
        distributed_timeout_minutes=2,
    )
    torch.manual_seed(1729)
    model_parallel_cuda_manual_seed(1729)
    online = cfg.get("online", False)
    model = build_model(tp=tp, width=cfg["width"], max_length=max(128, seq))
    groups = {
        k: dist.get_process_group_ranks(g)
        for k, g in dict(
            TP=mpu.get_tensor_model_parallel_group(),
            PP=mpu.get_pipeline_model_parallel_group(),
            DP=mpu.get_data_parallel_group(),
        ).items()
    }
    assert groups == {a: g for a, g in cmd["groups"] if rank in g}, groups
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=False, foreach=False)
    dp_rank = mpu.get_data_parallel_rank()
    local_index = rank % (tp * pp)
    indices = list(pieces(cfg["tp"], tp, pp, rank))
    start = cmd["checkpoint"]

    def read(folder, step):
        base = Path(folder) / f"iter_{step:07d}"
        return [
            torch.load(base / f"{i}.pt", map_location="cpu", weights_only=True)
            for i in indices
        ]

    cursor = 0
    actual = None
    if start:
        part = cmd["partition"]
        cursor = part["consumed_samples"]
        assert batch == part["global_batch"] and cursor == batch * start
        if phase == "reference":
            reference_load(model, opt, cfg, start, cursor)
            actual = digest(
                [
                    signature(x)
                    for x in split(capture(model, opt, start, cursor), len(indices))
                ]
            )
        else:
            index = cmd.get("shards") or json.loads(
                (Path("save") / "shards.json").read_text()
            )
            assert (
                digest(
                    [
                        dict(attempt=attempt, epoch=epoch - 1),
                        start,
                        batch,
                        cfg["tp"],
                        pp,
                        index,
                    ]
                )
                == part["checkpoint_id"]
            )
            if phase == "full":
                from online_worker import broadcast_shard

                raw = [
                    broadcast_shard(
                        start, groups["DP"], dev, mpu.get_data_parallel_group()
                    )
                ]
            else:
                raw = read("save", start)
            expected = digest([index[i] for i in indices])
            assert digest([signature(x) for x in raw]) == expected
            actual = restore(model, opt, raw, start, cursor)
            assert actual == expected
            del raw
    print("running", phase, rank, host, local, dims, "loaded", actual, flush=True)
    # Exact reloading must precede any optimizer update on the new group.
    dist.barrier(group=control)
    schedule = get_forward_backward_func()
    positions = torch.arange(seq, device=dev).view(1, seq)
    mask = torch.ones((1, 1, seq, seq), device=dev, dtype=torch.bool).triu(1)

    def forward(iterator, chunk):
        tokens, labels = next(iterator)
        return chunk(tokens, positions, mask, labels=labels), loss_function

    losses, samples, timings, comparisons, hashes = {}, {}, [], {}, {}
    saved = None
    stop = cfg["fault"] if phase == "old" else cfg["end"]
    if online and phase in ("new", "full"):
        from online_worker import Progress

        progress = Progress(path, receipts, control, rank, world)
    # Optional controlled straggler on one remaining worker of the affected
    # host. Delay the actual step, leaving receipts and measured rates intact.
    lag = cfg.get("straggler_ms", 0) if online and phase == "new" and rank == world - 1 else 0
    if lag:
        print("straggler_ms", rank, host, lag, flush=True)
    for step in range(start + 1, stop + 1):
        model.zero_grad_buffer()
        opt.zero_grad(set_to_none=True)
        ids = list(range(cursor + dp_rank, cursor + batch, dp))
        samples[step] = ids
        micro = []
        for sid in ids:
            gen = torch.Generator(device=dev).manual_seed(20261212 + sid)
            x = torch.randint(VOCAB, (1, seq + 1), generator=gen, device=dev)
            micro.append((x[:, :-1].contiguous(), x[:, 1:].contiguous()))
        torch.cuda.synchronize(dev)
        t = time.monotonic()
        result = schedule(
            forward_step_func=forward,
            data_iterator=iter(micro),
            model=model,
            num_microbatches=len(micro),
            seq_length=seq,
            micro_batch_size=1,
            forward_only=False,
        )
        for p in model.parameters():
            p.grad = p.main_grad.to(dtype=p.dtype)
        opt.step()
        torch.cuda.synchronize(dev)
        if lag:
            time.sleep(lag / 1000)
        timings.append(time.monotonic() - t)
        cursor += batch
        report_step(step, False, cursor)
        if phase in ("new", "full") and step == start + 1:
            prepared = dict(
                **meta,
                pid=os.getpid(),
                groups=groups,
                request=cmd["request"],
                loaded=actual,
                gpu_pci=gpu_address(local),
                steps=[json.loads(line) for line in receipts.read_text().splitlines()],
            )
            proof = path / f"proof-{rank}.json"
            tmp = proof.with_suffix(".tmp")
            tmp.write_text(json.dumps(prepared))
            tmp.replace(proof)
            deadline = time.monotonic() + 100
            while not (path / "resume_ok").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("waiting for verification")
                time.sleep(0.04)
        if mpu.is_pipeline_last_stage():
            assert len(result) == len(ids)
            losses[step] = [float(x["loss"].item()) for x in result]
        if online and phase in ("new", "full"):
            due = (step - start) % cfg["interval"] == 0
            state = capture(model, opt, step, cursor) if due else None
            if progress.update(step, timings[-1], state, indices, dp_rank):
                break
            del state
        elif (step == cfg["save"] and phase == "old") or (
            not online and (step in (cfg["save"], cfg["fault"], cfg["end"]) or start)
        ):
            state = capture(model, opt, step, cursor)
            hashes[step] = signature(state)
            if phase == "control" or (phase == "old" and step == cfg["save"]):
                dest = (
                    Path("reference" if phase == "control" else "save")
                    / f"iter_{step:07d}"
                )
                dest.mkdir(parents=True, exist_ok=True)
                file = dest / f"{local_index}.pt"
                when = time.monotonic()
                with file.open("xb") as stream:
                    torch.save(state, stream)
                if phase == "old":
                    saved = dict(
                        index=local_index,
                        step=step,
                        cursor=cursor,
                        tp=tp,
                        pp=pp,
                        dp=dp,
                        digest=hashes[step],
                        size=file.stat().st_size,
                        write_s=time.monotonic() - when,
                    )
            if not online and (
                phase == "old"
                or (phase == "new" and step in (cfg["fault"], cfg["end"]))
            ):
                comparisons[step] = compare(state, read("reference", step))
            del state
    torch.cuda.synchronize(dev)
    dist.barrier(group=control)
    library = Path(os.environ["CCLD_LIB"]).resolve()
    assert {
        Path(s.split()[-1]).resolve()
        for s in Path("/proc/self/maps").read_text().splitlines()
        if "/librccl.so" in s
    } == {library}
    info = dict(
        **meta,
        request=cmd["request"],
        pid=os.getpid(),
        groups=groups,
        dp_rank=dp_rank,
        gpu_pci=gpu_address(local),
        arch=torch.cuda.get_device_properties(local).gcnArchName,
        mcore=mcore,
        torch=str(torch.__version__),
        hip=str(torch.version.hip),
        schedule=schedule.__name__,
        train_s=median(timings[1:] or timings),
        timings=timings,
        peak=torch.cuda.max_memory_allocated(dev),
        free=torch.cuda.mem_get_info(dev)[0],
        saved=saved,
        hashes=hashes,
        loaded=actual,
        samples=samples,
        losses=losses,
        loss_units="per_sample",
        measures=comparisons,
        steps=[json.loads(line) for line in receipts.read_text().splitlines()],
    )
    ready = path / f"rank-{rank}.json"
    tmp = ready.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, allow_nan=False))
    tmp.replace(ready)
    if phase == "old":
        deadline = time.monotonic() + 185
        while not (path / "retire").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("old group waiting for job")
            time.sleep(0.04)
        # The failed peer is gone. No group collective is safe during retirement.
        os._exit(0)
    mpu.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    train()
