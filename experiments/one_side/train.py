"""Megatron-Core GPT runner based on the project's 1213 dense-3d train_wide.py."""

import checkpoint
from cluster_manager.runtime.step_receipt import report_step
from adapters.hardware import gpu_address
from adapters.route_worker import execute
import ctypes
import hashlib

from datetime import datetime
from pathlib import Path
from megatron.core.package_info import __version__ as mcore
from datetime import timedelta
import json
import math
import os

PP = 2
import socket
import time

import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from megatron.core.distributed import (
    DistributedDataParallel,
    DistributedDataParallelConfig,
)
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig


VOCAB = 4096
WIDTH = 1024
HEADS = 8
LAYERS = 4
SEQ = 128
MICROBATCHES = 2


class LocalRMSNorm(torch.nn.RMSNorm):
    def __init__(self, config, hidden_size, eps):
        super().__init__(hidden_size, eps=eps, dtype=config.params_dtype)
        self.weight.sequence_parallel = config.sequence_parallel


def build_model(tp=4, width=WIDTH, max_length=SEQ):
    config = TransformerConfig(
        num_layers=LAYERS,
        hidden_size=width,
        num_attention_heads=HEADS,
        ffn_hidden_size=4 * width,
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=PP,
        sequence_parallel=False,
        normalization="RMSNorm",
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bf16=False,
        params_dtype=torch.float32,
        pipeline_dtype=torch.float32,
        masked_softmax_fusion=False,
        bias_dropout_fusion=False,
        gradient_accumulation_fusion=False,
        attention_softmax_in_fp32=True,
    )
    layer = get_gpt_layer_local_spec(normalization="RMSNorm")
    layer.submodules.input_layernorm = LocalRMSNorm
    layer.submodules.pre_mlp_layernorm = LocalRMSNorm
    block = TransformerBlockSubmodules(
        layer_specs=[layer] * (LAYERS // PP), layer_norm=LocalRMSNorm
    )
    decoder = GPTModel(
        config,
        block,
        vocab_size=VOCAB,
        max_sequence_length=max_length,
        pre_process=mpu.is_pipeline_first_stage(),
        post_process=mpu.is_pipeline_last_stage(),
        share_embeddings_and_output_weights=False,
    ).to(device="cuda", dtype=torch.float32)
    bucket_size = 1 + sum(
        param.numel() for param in decoder.parameters() if param.requires_grad
    )
    ddp = DistributedDataParallel(
        config,
        DistributedDataParallelConfig(
            grad_reduce_in_fp32=False,
            overlap_grad_reduce=True,
            use_distributed_optimizer=False,
            bucket_size=bucket_size,
        ),
        decoder,
    )
    config.no_sync_func = ddp.no_sync
    config.finalize_model_grads_func = finalize_model_grads
    return ddp


def loss_function(output):
    loss = output.float().mean()
    return loss, {"loss": loss.detach()}


def training(rank, device, control):
    model = build_model()
    layouts = {
        axis: dist.get_process_group_ranks(group)
        for axis, group in {
            "tp": mpu.get_tensor_model_parallel_group(),
            "pp": mpu.get_pipeline_model_parallel_group(),
            "dp": mpu.get_data_parallel_group(with_context_parallel=True),
        }.items()
    }
    assert {axis: len(group) for axis, group in layouts.items()} == {
        "tp": 4,
        "pp": PP,
        "dp": 2,
    }
    gradients = [
        bucket.grad_data for group in model.bucket_groups for bucket in group.buckets
    ]
    sizes = [gradient.numel() for gradient in gradients]
    if (
        len(gradients) != 1
        or gradients[0].dtype != torch.float32
        or sizes[0] <= 1_000_000
    ):
        raise RuntimeError(
            f"expected one FP32 gradient bucket above 1M elements, got {sizes}"
        )
    print(
        "model-layout",
        json.dumps(
            dict(
                rank=rank,
                pid=os.getpid(),
                host=socket.gethostname(),
                groups=layouts,
                gradients=sizes,
                params=sum(p.numel() for p in model.parameters()),
                torch=torch.__version__,
                model="Megatron-Core GPT",
                layers=LAYERS,
                width=WIDTH,
                heads=HEADS,
                vocab=VOCAB,
                seq=SEQ,
                microbatches=MICROBATCHES,
            )
        ),
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, fused=False, foreach=False
    )
    schedule = get_forward_backward_func()
    dp_rank = mpu.get_data_parallel_rank()
    positions = torch.arange(SEQ, device=device).view(1, SEQ)
    mask = torch.ones((1, 1, SEQ, SEQ), device=device, dtype=torch.bool).triu(1)

    def step_forward(iterator, chunk):
        tokens, labels = next(iterator)
        return chunk(tokens, positions, mask, labels=labels), loss_function

    root = Path(os.environ["DEST"])
    log = (root / f"worker-{rank}.jsonl").open("x", buffering=1)

    def mark(event, **fields):
        print(
            json.dumps(
                dict(
                    event=event,
                    worker_pid=os.getpid(),
                    rank=rank,
                    ns=time.time_ns(),
                    mono=time.monotonic_ns(),
                    **fields,
                )
            ),
            file=log,
        )

    library = Path(os.environ["CCLD_LIB"]).resolve()
    assert {
        Path(s.split()[-1]).resolve()
        for s in Path("/proc/self/maps").read_text().splitlines()
        if "/librccl.so" in s
    } == {library}
    v = ctypes.c_int()
    assert ctypes.CDLL(str(library)).ncclGetVersion(ctypes.byref(v)) == 0
    mark(
        "layout",
        pid=os.getpid(),
        groups=layouts,
        torch=torch.__version__,
        hip=torch.version.hip,
        device=device.index,
        instance=os.environ.get("CCLD_SOP_INSTANCE"),
        gpu_pci=gpu_address(device.index),
        gfx=torch.cuda.get_device_properties(device).gcnArchName,
        mcore=mcore,
        rccl=v.value,
        lib=hashlib.sha256(library.read_bytes()).hexdigest(),
        schedule=schedule.__name__,
        params=sum(p.numel() for p in model.parameters()),
        model="GPTModel",
        layers=LAYERS,
        width=WIDTH,
        seq=SEQ,
        microbatches=MICROBATCHES,
        buckets=sizes,
    )
    folder = Path(os.environ["CHECKPOINT"]) / "iter_0000089"
    resume = os.environ["PHASE"] == "resume"
    extra = int(os.environ["WORK"])
    total = 89 + extra
    consumed = 0
    base = 0
    if resume:
        # Rebuild the second DP copy on a physically different machine over RCCL.
        data = (folder / f"{rank}.pt").read_bytes() if rank < 8 else b""
        n = torch.tensor([len(data)], device=device, dtype=torch.long)
        group = mpu.get_data_parallel_group()
        dist.broadcast(n, src=rank % 8, group=group)
        size = int(n.item())
        assert 0 < size < 200000000
        buf = (
            torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
            if rank < 8
            else torch.empty(size, dtype=torch.uint8, device=device)
        )
        dist.broadcast(buf, src=rank % 8, group=group)
        import io

        item = torch.load(
            io.BytesIO(buf.cpu().numpy().tobytes()),
            map_location="cpu",
            weights_only=True,
        )
        assert (
            item["iteration"] == 89
            and item["rank"] == rank % 8
            and item["samples"] == 356
        )
        with torch.no_grad():
            for target, value in zip(model.parameters(), item["params"], strict=True):
                target.copy_(value)
        optimizer.load_state_dict(item["optimizer"])
        hashes = checkpoint.fingerprint(model, optimizer)
        assert hashes == item["hashes"]
        mark("loaded", step=89, **hashes)
        base, consumed = 89, 356
        del item, data, buf
        dist.barrier(group=control)
    for step in range(base + 1, total + 1):
        model.zero_grad_buffer()
        optimizer.zero_grad(set_to_none=True)
        rng = torch.Generator(device=device).manual_seed(20261212 + 97 * step + dp_rank)
        batches = []
        for _ in range(MICROBATCHES):
            ids = torch.randint(VOCAB, (1, SEQ + 1), generator=rng, device=device)
            batches.append((ids[:, :-1].contiguous(), ids[:, 1:].contiguous()))
        torch.cuda.synchronize(device)
        if step == 41 and not resume and os.getenv("SOP_INFLIGHT") == "1" and os.getenv("SOP_GATE_TRIAL"):
            # Arm a private transfer, without a boundary barrier or a job RPC.
            ctypes.CDLL(os.environ["NCCL_NET_PLUGIN"]).arm_private_qp()
        elif step == 41 and not resume:
            start_boundary = time.monotonic_ns()
            dist.barrier(group=control)
            plugin = ctypes.CDLL(os.environ["NCCL_NET_PLUGIN"])
            # Only ranks on the second host have a rail selected for injection.
            fire = rank >= 8 and int(os.environ.get("TEST_RAIL", -1)) == rank % 4
            if fire:
                assert plugin.private_boundary(1) == 2
            dist.barrier(group=control)
            peer, = (r for r in layouts["dp"] if r != rank)
            if not execute(plugin, control, root, rank, peer, step - 1, start_boundary, mark):
                mark("held", step=step - 1)
                break
        start = time.monotonic_ns()
        losses = schedule(
            forward_step_func=step_forward,
            data_iterator=iter(batches),
            model=model,
            num_microbatches=MICROBATCHES,
            seq_length=SEQ,
            micro_batch_size=1,
            forward_only=False,
        )
        for param in model.parameters():
            param.grad = param.main_grad.to(dtype=param.dtype)
        optimizer.step()
        torch.cuda.synchronize(device)
        ms = (time.monotonic_ns() - start) / 1e6
        loss = (
            float(torch.stack([t["loss"] for t in losses]).mean()) if losses else None
        )
        assert (loss is not None) == mpu.is_pipeline_last_stage()
        assert loss is None or (math.isfinite(loss) and 0 < loss < 100)
        consumed += MICROBATCHES * 2
        mark("update", step=step, loss=loss, ms=ms, samples=consumed, begin=start)
        report_step(step, 0, consumed)
        if rank == 15:
            with (root / "train.log").open("a") as output:
                print(
                    f"[{datetime.now()}] iteration {step}/{total} | consumed samples: {consumed} | elapsed time per iteration (ms): {ms:.4f} | lm loss: {loss:.8f} | number of skipped iterations: 0 |",
                    file=output,
                )
        if step == 89 and not os.environ.get("SOP_GATE_TRIAL"):
            hashes = checkpoint.fingerprint(model, optimizer)
            all_hash = [None] * 16
            dist.all_gather_object(all_hash, hashes, group=control)
            assert all_hash[:8] == all_hash[8:]
            if rank < 8:
                folder.mkdir(exist_ok=True, parents=True)
                torch.save(
                    dict(
                        rank=rank,
                        params=[p.detach().cpu() for p in model.parameters()],
                        optimizer=optimizer.state_dict(),
                        iteration=step,
                        samples=consumed,
                        hashes=hashes,
                    ),
                    folder / f"{rank}.pt",
                )
            dist.barrier(group=control)
            mark("saved", step=step, **hashes)
            # The controller only sees the readbacks, not TEST_RAIL or the scripted arm.
            stop = [None]
            if not rank:
                (root / "saved").touch()
                limit = time.monotonic() + 40
                while not (root / "gate").exists():
                    if time.monotonic() > limit:
                        raise TimeoutError("controller gate")
                    time.sleep(0.01)
                stop[0] = (root / "gate").read_text().strip()
                assert stop[0] in ("stop", "stay")
            dist.broadcast_object_list(stop, src=0, group=control)
            dist.barrier(group=control)
            mark("branch", action=stop[0], step=step)
            if stop[0] == "stop":
                break
        if step == total:
            dist.barrier(group=control)
            mark("complete", step=step)
    mark(
        "finish",
        pid=os.getpid(),
        samples=consumed,
        **checkpoint.fingerprint(model, optimizer),
    )
    dist.barrier(group=control)
    log.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 8 and torch.version.hip
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    arena = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
    del arena
    dist.init_process_group("nccl", timeout=timedelta(seconds=70))
    assert dist.get_world_size() == 16
    control = dist.new_group(backend="gloo", timeout=timedelta(seconds=55))
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=PP,
        order="tp-cp-ep-pp-dp",
        create_gloo_process_groups=False,
        distributed_timeout_minutes=2,
    )
    torch.manual_seed(1729)
    model_parallel_cuda_manual_seed(1729)
    training(dist.get_rank(), dev, control)
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
