"""Checkpoint adapter for dense Megatron-Core, FP32 and unsharded AdamW.

Only contiguous, stride-one TP partitions and a fixed pipeline are supported.
The runtime may merge the shards requested by the job, never choose a layout.
"""

from hashlib import sha256
import json
import torch

from adapters.megatron_elastic import digest


def axis(param):
    if not getattr(param, "tensor_model_parallel", False):
        return None
    dim = param.partition_dim
    if param.partition_stride != 1 or dim not in (0, 1) or dim >= param.ndim:
        raise ValueError("unsupported Megatron tensor partition")
    return dim


def capture(model, opt, step, cursor):
    params = dict(model.named_parameters())
    if len(opt.param_groups) != 1 or [id(p) for p in params.values()] != [
        id(p) for p in opt.param_groups[0]["params"]
    ]:
        raise ValueError("optimizer order")
    group = dict(opt.state_dict()["param_groups"][0])
    if group.pop("params") != list(range(len(params))):
        raise ValueError("optimizer indices")
    tensors = {}
    for name, p in params.items():
        state = opt.state[p]
        if (
            set(state) != {"step", "exp_avg", "exp_avg_sq"}
            or state["step"].item() != step
        ):
            raise ValueError("missing or stale optimizer")
        tensors[name] = {
            k: v.detach().cpu().clone() for k, v in dict(state, weight=p).items()
        }
    return dict(
        step=step,
        cursor=cursor,
        group=group,
        dims={n: axis(p) for n, p in params.items()},
        tensors=tensors,
    )


def signature(data):
    h = sha256(
        json.dumps(
            {k: v for k, v in data.items() if k != "tensors"}, sort_keys=True
        ).encode()
    )
    for name, values in sorted(data["tensors"].items()):
        for key, tensor in sorted(values.items()):
            h.update(
                json.dumps([name, key, str(tensor.dtype), list(tensor.shape)]).encode()
            )
            h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def split(data, width):
    """Canonicalize a loaded partition to original shards for comparison."""
    parts = [dict(data, tensors={}) for _ in range(width)]
    for name, fields in data["tensors"].items():
        dim = data["dims"][name]
        for key, value in fields.items():
            if dim is None or key == "step":
                chunks = [value] * width
            else:
                if value.size(dim) % width:
                    raise ValueError("fractional shard")
                chunks = value.chunk(width, dim)
            for i, chunk in enumerate(chunks):
                parts[i]["tensors"].setdefault(name, {})[key] = chunk
    return parts


def restore(model, opt, inputs, step, cursor):
    if not inputs:
        raise ValueError("missing source")
    params = dict(model.named_parameters())
    dims = {name: axis(p) for name, p in params.items()}
    for x in inputs:
        if (
            x["step"] != step
            or x["cursor"] != cursor
            or x["group"] != inputs[0]["group"]
            or x["dims"] != dims
            or set(x["tensors"]) != set(params)
        ):
            raise ValueError("different model, optimizer, step or cursor")
    state = {}
    for i, (name, p) in enumerate(params.items()):
        dim = dims[name]
        values = {}
        for key in ("weight", "step", "exp_avg", "exp_avg_sq"):
            chunks = [x["tensors"][name][key] for x in inputs]
            if dim is None or key == "step":
                if not all(torch.equal(chunks[0], v) for v in chunks[1:]):
                    raise ValueError(f"replica disagreement: {name} {key}")
                value = chunks[0].clone()
            else:
                value = torch.cat(chunks, dim=dim)
            if key != "step" and (value.shape != p.shape or value.dtype != p.dtype):
                raise ValueError(f"invalid shape or type: {name} {key}")
            if key == "weight":
                with torch.no_grad():
                    p.copy_(value)
            else:
                values[key] = value
        state[i] = values
    group = dict(inputs[0]["group"], params=list(range(len(params))))
    opt.load_state_dict(dict(state=state, param_groups=[group]))
    actual = split(capture(model, opt, step, cursor), len(inputs))
    return digest([signature(x) for x in actual])


def export_parts(state, indices, folder=None):
    """Write independent, compact original-TP shards on the designated replica.

    Other replicas compute the same expected hashes without writing. The caller
    publishes the checkpoint only after all ranks have completed and agreed.
    """
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("invalid checkpoint indices")
    proofs = []
    for i, part in zip(indices, split(state, len(indices))):
        proofs.append(signature(part))
        if folder is not None:
            folder.mkdir(exist_ok=True, parents=True)
            # A view into a larger tensor would serialize its entire storage.
            part["tensors"] = {
                name: {k: v.clone() for k, v in fields.items()}
                for name, fields in part["tensors"].items()
            }
            with (folder / f"{i}.pt").open("xb") as stream:
                torch.save(part, stream)
    return proofs
