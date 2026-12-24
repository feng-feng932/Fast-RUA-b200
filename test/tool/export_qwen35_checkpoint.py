#!/usr/bin/env python3
"""Export a Fast-RUA Qwen3.5 FSDP2 actor checkpoint to a Hugging Face directory."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
FP32_MODULES = ("visual", "A_log")  # Matches the Fast-RUA Qwen3.5 rollout configuration.

# Use the checkpoint and Transformers compatibility utilities from this checkout.
sys.path.insert(0, str(ROOT / "3rdparty/verl/src"))

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor
from transformers import AutoConfig, AutoModelForImageTextToText
from verl.model_merger.fsdp_model_merger import merge_non_dtensor_shards
from verl.model_merger.output_validation import validate_hf_model_output
from verl.utils.transformers_compat import drop_tied_target_keys


def load_model_shards(actor):
    fsdp_config = json.loads((actor / "fsdp_config.json").read_text())
    if fsdp_config["FSDP_version"] != 2:
        raise ValueError("Expected an FSDP2 checkpoint.")
    world_size = fsdp_config["world_size"]

    def load_rank(rank):
        path = actor / f"model_world_size_{world_size}_rank_{rank}.pt"
        # These are trusted local training checkpoints. mmap keeps tensor storage on disk
        # until the weights for an output shard are read.
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)

    rank_zero = load_rank(0)
    pivot = next((value for value in rank_zero.values() if isinstance(value, DTensor)), None)
    if pivot is None:
        raise ValueError("No DTensor weights in the checkpoint.")

    mesh = pivot.device_mesh
    ranks = mesh.mesh
    if mesh.mesh_dim_names == ("ddp", "fsdp"):
        ranks = ranks[0]  # HSDP saves one copy of the replica group.
    elif mesh.mesh_dim_names != ("fsdp",):
        raise ValueError(f"Unsupported device mesh: {mesh.mesh_dim_names}")
    if ranks[0].item() != 0 or mesh.mesh.numel() != world_size:
        raise ValueError(f"Device mesh disagrees with world_size={world_size}: {mesh.mesh}")

    print(f"Merging model ranks {ranks.tolist()} (world size {world_size}).", flush=True)
    return [rank_zero, *(load_rank(rank) for rank in ranks.tolist()[1:])]


def output_dtype(name, tensor):
    if not tensor.is_floating_point():
        return tensor.dtype
    return torch.float32 if any(pattern in name for pattern in FP32_MODULES) else torch.bfloat16


def merge_weight(name, shards, device_mesh, spec):
    first = shards[0]
    if any(t.shape != spec.shape or t.dtype != first.dtype or type(t) != type(first) for t in shards):
        raise ValueError(f"Inconsistent checkpoint tensors for {name}")
    if not isinstance(first, DTensor):
        return merge_non_dtensor_shards(name, shards).to(dtype=spec.dtype, copy=True).contiguous()

    placements = first.placements
    if any(t.device_mesh != device_mesh or t.placements != placements for t in shards):
        raise ValueError(f"Inconsistent checkpoint placements or device mesh for {name}")
    if device_mesh.ndim == 2 and not placements[0].is_replicate():
        raise ValueError(f"Expected a replicated first mesh dimension for {name}")

    placement = placements[-1]
    local = [tensor.to_local() for tensor in shards]
    if placement.is_replicate() and local[0].shape == spec.shape:
        return local[0].to(dtype=spec.dtype, copy=True).contiguous()
    if not placement.is_shard():
        raise ValueError(f"Unsupported placement for {name}: {placement}")

    dims = placement.dim
    local_shapes = [list(tensor.shape) for tensor in local]
    shard_sizes = [shape.pop(dims) for shape in local_shapes]
    expected_shape = list(spec.shape)
    expected_size = expected_shape.pop(dims)
    if sum(shard_sizes) != expected_size or any(shape != expected_shape for shape in local_shapes):
        raise ValueError(f"Invalid local shard shapes for {name}")
    weight = torch.empty(spec.shape, dtype=spec.dtype, device="cpu")
    return torch.cat(local, dim=dims, out=weight)


def export_checkpoint(actor, output, max_shard_size):
    hf_source = actor / "huggingface"
    config = AutoConfig.from_pretrained(hf_source, local_files_only=True)
    if config.model_type != "qwen3_5":
        raise ValueError(f"Expected a Qwen3.5 checkpoint, got {config.model_type!r}")

    states = load_model_shards(actor)
    device_mesh = next(t.device_mesh for t in states[0].values() if isinstance(t, DTensor))
    if any(state.keys() != states[0].keys() for state in states[1:]):
        raise ValueError("Model ranks contain different state-dict keys.")

    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config)
    expected = model.state_dict()
    drop_tied_target_keys(expected, model, config)
    for state in states:
        drop_tied_target_keys(state, model, config)
        missing = expected.keys() - state.keys()
        unexpected = state.keys() - expected.keys()
        if missing or unexpected:
            raise ValueError(f"Model keys disagree with config. Missing: {sorted(missing)}. Unexpected: {sorted(unexpected)}.")
    del model

    specs = {
        name: torch.empty(tensor.shape, device="meta", dtype=output_dtype(name, states[0][name]))
        for name, tensor in expected.items()
    }
    split = split_torch_state_dict_into_shards(
        specs,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=max_shard_size,
    )

    # Keep only one output shard's assembled weights in memory at a time.
    with torch.inference_mode():
        for filename, names in split.filename_to_tensors.items():
            weights = {
                name: merge_weight(name, [state.pop(name) for state in states], device_mesh, specs[name])
                for name in names
            }
            print(f"Writing {filename}", flush=True)
            save_file(weights, output / filename, metadata={"format": "pt"})
            del weights

    if split.is_sharded:
        index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
        (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")

    for name in ("tokenizer.json", "tokenizer_config.json", "processor_config.json"):
        shutil.copyfile(hf_source / name, output / name)
    for name in ("chat_template.jinja", "generation_config.json"):
        if (hf_source / name).is_file():
            shutil.copyfile(hf_source / name, output / name)
    config.dtype = config.text_config.dtype = torch.bfloat16
    config.vision_config.dtype = torch.float32
    config.save_pretrained(output)
    validate_hf_model_output(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Trusted local global_step_* directory.")
    parser.add_argument("output", type=Path, help="New Hugging Face checkpoint directory.")
    parser.add_argument("--max-shard-size", default="1GB", help="Target shard size; a large tensor can exceed it.")
    args = parser.parse_args()

    checkpoint = args.checkpoint.expanduser().resolve()
    actor = checkpoint / "actor"
    if not (actor / "fsdp_config.json").is_file():
        parser.error(f"Missing checkpoint config: {actor / 'fsdp_config.json'}")

    output = args.output.expanduser().absolute()
    if os.path.lexists(output):
        parser.error(f"Output already exists: {output}")
    if output.resolve().is_relative_to(checkpoint):
        parser.error("Choose an output directory outside the input checkpoint.")

    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Input:  {checkpoint}\nOutput: {output}", flush=True)
    # Stage on the same filesystem and publish the directory only after validation.
    with tempfile.TemporaryDirectory(prefix=".export-qwen35-", dir=output.parent) as temp:
        staging = Path(temp)
        export_checkpoint(actor, staging, args.max_shard_size)
        if os.path.lexists(output):
            raise FileExistsError(output)
        staging.rename(output)
    print(f"Export complete: {output}")


if __name__ == "__main__":
    main()
