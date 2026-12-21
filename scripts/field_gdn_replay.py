"""CPU operator check on the first historical transfer-cube Captioner input.

Use the real checkpoint through the first Gated DeltaNet. Stop before the
first MLP. This cannot produce a caption or certify full-model equivalence.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json

from bir.bounded_gdn import WINDOW_TOKENS, bounded_rule
from bir.native import NativeBackend, MODEL_REVISIONS, _json_digest
from bir.resource_ledger import reject_restarted_execution

if __package__:
    from .field_reuse import CAPTIONS, CAPTIONS_SHA, digest, get_jobs
else:
    from field_reuse import CAPTIONS, CAPTIONS_SHA, digest, get_jobs

MANIFEST = "75241af6f42d26f955f207f8cfb98ba6e6d05c303f74a7c85bde30a6cf997ad8"
FIRST_INPUT = "dda831fb09c04e4ce9951d7771d1a4e478d77c24bfa73f7d45b9abd5b3613e5b"


def tensor_hash(tensor):
    import torch
    return sha256(tensor.detach().contiguous().view(torch.uint8).numpy()).hexdigest()


def first_input(backend, root, path):
    import torch
    if digest(CAPTIONS) != CAPTIONS_SHA:
        raise ValueError("Changed caption intervals")
    record = json.loads(CAPTIONS.read_text())["episodes"][0]
    job = next(j for j in get_jobs(root, download=False) if j["id"] == record["id"])
    episode = backend.prepare(job)
    proc = backend.models.processor("captioner", path)
    session = SimpleNamespace(load=lambda _: (None, proc))
    captured = {}

    class Captured(Exception):
        pass

    def stop(model, processor, inputs, budget):
        captured.update({k: v for k, v in inputs.items() if torch.is_tensor(v)})
        raise Captured

    with patch.object(backend.pipeline, "generate", stop):
        try:
            backend.pipeline.caption_three(episode.videos, record["segments"], session, "", backend.progress)
        except Captured:
            pass
    metadata = {k: dict(sha256=tensor_hash(v), dtype=str(v.dtype), shape=list(v.shape))
                for k, v in captured.items()}
    if _json_digest(metadata) != FIRST_INPUT:
        raise ValueError(f"Unexpected first input digest {_json_digest(metadata)}")
    return captured


def load_prefix(path):
    """Load exactly the checkpoint tensors used in this CPU replay."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5GatedDeltaNet, Qwen3_5RMSNorm, Qwen3_5VisionModel,
    )

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    text = config.text_config
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    # The caller verified every file against the pinned source manifest.
    # Construct the visual tower on CPU to initialize its non-persistent rotary buffer.
    vision = Qwen3_5VisionModel._from_config(config.vision_config, attn_implementation="sdpa")
    with torch.device("meta"):
        embed = torch.nn.Embedding(text.vocab_size, text.hidden_size)
        norm = Qwen3_5RMSNorm(text.hidden_size, eps=text.rms_norm_eps)
        layer = Qwen3_5GatedDeltaNet(text, 0)
    modules = {"model.visual.": vision, "model.language_model.embed_tokens.": embed,
               "model.language_model.layers.0.input_layernorm.": norm,
               "model.language_model.layers.0.linear_attn.": layer}
    entries = {prefix + k: (module, k) for prefix, module in modules.items() for k in module.state_dict()}
    weights = {m: {} for m in modules.values()}
    for shard in sorted({index[name] for name in entries}):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("Selected checkpoint shard mismatch")
        with safe_open(path / shard, framework="pt", device="cpu") as handle:
            for name, (module, k) in entries.items():
                if index[name] == shard:
                    dtype = torch.float32 if k in {"dt_bias", "A_log"} else torch.bfloat16
                    weights[module][k] = handle.get_tensor(name).to(dtype)
    for module, tensors in weights.items():
        module.load_state_dict(tensors, strict=True, assign=True)
        module.eval()
    return config, vision, embed, norm, layer


def differences(reference, candidate, *, token_axis=True):
    """Describe a CPU discrepancy without treating any tolerance as a pass."""
    import math
    import torch

    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        raise ValueError("Different tensor shapes or dtypes")
    if reference.dtype not in (torch.bfloat16, torch.float32) or reference.shape[0] != 1:
        raise ValueError("Expected a single BF16 or FP32 replay")
    integer = torch.int16 if reference.dtype == torch.bfloat16 else torch.int32
    bits = numeric = 0
    first = None
    squared = norm = peak = 0.0
    for start in range(0, reference.shape[1], 64):
        left, right = (x[:, start:start + 64].contiguous() for x in (reference, candidate))
        changed = left.view(integer) != right.view(integer)
        bits += int(changed.sum())
        numeric += int((left != right).sum())
        if token_axis and first is None and changed.any():
            rows = changed.flatten(2).any(-1)[0]
            first = start + int(rows.nonzero()[0, 0])
        delta = left.double() - right.double()
        if not torch.isfinite(delta).all():
            raise ValueError("Nonfinite replay discrepancy")
        squared += float(delta.square().sum())
        norm += float(left.double().square().sum())
        peak = max(peak, float(delta.abs().max()))
    report = dict(elements=reference.numel(), dtype=str(reference.dtype),
                  bitwise_different_elements=bits, numerically_different_elements=numeric,
                  max_abs_error=peak, relative_l2_error=math.sqrt(squared / norm) if norm else None)
    if token_axis:
        report["first_bitwise_difference_token_zero_based"] = first
    return report


def norm_check(x):
    """Compare the stock normalization on the whole tensor and each actual slice."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    parts = []

    def observe(query, key, value, *args, **kwargs):
        parts.append(l2norm(query, dim=-1, eps=1e-6))
        return value, torch.empty(0, dtype=torch.float32)

    # Use the actual adapter boundaries. Nothing here feeds the measured forward pass.
    stub = x[:, :, :1, :1]
    bounded_rule(observe, x, stub, stub, stub, stub)
    return differences(l2norm(x, dim=-1, eps=1e-6), torch.cat(parts, dim=1))


def compare(path, inputs, *, diagnose=False):
    import torch
    from transformers import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    config, vision, embed, norm, layer = load_prefix(path)
    if layer.chunk_gated_delta_rule is not torch_chunk_gated_delta_rule:
        raise RuntimeError("Expected the pinned PyTorch fallback")
    ids = inputs["input_ids"]
    mask = ids == config.video_token_id
    if not inputs["attention_mask"].eq(1).all():
        raise ValueError("Replay requires an unpadded input")
    features = vision(inputs["pixel_values_videos"].to(vision.dtype),
                      grid_thw=inputs["video_grid_thw"], return_dict=True).pooler_output
    if int(mask.sum()) != len(features):
        raise ValueError("Visual feature count mismatch")
    hidden = norm(embed(ids).masked_scatter(mask.unsqueeze(-1), features))
    results = {}
    diagnostic = dict(rule_inputs={}, differences={})
    reference = {}
    variants = ("stock", "stock_repeat", "bounded") if diagnose else ("stock", "bounded")
    for variant in variants:
        cache = DynamicCache(config=config.text_config)
        evidence = {}

        def measure(*args, **kwargs):
            rule = torch_chunk_gated_delta_rule
            if diagnose:
                query, key, value = args
                if (kwargs["initial_state"] is not None or not kwargs["output_final_state"]
                        or not kwargs["use_qk_l2norm_in_kernel"]):
                    raise ValueError("Unexpected prefill options")
                tensors = dict(query=query, key=key, value=value, g=kwargs["g"], beta=kwargs["beta"])
                diagnostic["rule_inputs"][variant] = {k: tensor_hash(t) for k, t in tensors.items()}
                if variant == "stock":
                    diagnostic["normalization"] = dict(query=norm_check(query), key=norm_check(key))
            if variant == "bounded":
                out, state = bounded_rule(rule, *args, **kwargs)
            else:
                out, state = rule(*args, **kwargs)
            if not torch.isfinite(out).all() or not torch.isfinite(state).all():
                raise ValueError("Nonfinite GDN result")
            if diagnose:
                if variant == "stock":
                    reference.update(output=out.clone(), state=state.clone())
                else:
                    diagnostic["differences"][variant] = dict(
                        rule_output=differences(reference["output"], out),
                        state=differences(reference["state"], state, token_axis=False))
            evidence.update(rule_output=tensor_hash(out), state=tensor_hash(state))
            return out, state

        with patch.object(layer, "chunk_gated_delta_rule", measure):
            result = layer(hidden, cache_params=cache)
        if "state" not in evidence or not torch.isfinite(result).all():
            raise ValueError("First GDN was not executed successfully")
        evidence.update(projected_output=tensor_hash(result))
        results[variant] = evidence
        if diagnose:
            if variant == "stock":
                reference["projection"] = result.clone()
            else:
                diagnostic["differences"][variant]["projected_output"] = differences(
                    reference["projection"], result)
    detail = dict(tokens=ids.shape[1], video_tokens=len(features), layer_input_sha256=tensor_hash(hidden),
                sha256=results, exact_match=results["stock"] == results["bounded"])
    if diagnose:
        diagnostic["same_rule_inputs"] = all(
            v == diagnostic["rule_inputs"]["stock"] for v in diagnostic["rule_inputs"].values())
        diagnostic["stock_repeat_exact"] = results["stock"] == results["stock_repeat"]
        diagnostic["cpu_threads"] = torch.get_num_threads()
        diagnostic["cpu_capability"] = torch.backends.cpu.get_cpu_capability()
        detail["diagnostic"] = diagnostic
    return detail


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnose", action="store_true",
                        help="Repeat the stock layer and quantify differences. Keep exact acceptance.")
    args = parser.parse_args()
    reject_restarted_execution()
    if args.output.exists():
        parser.error("Use a fresh report path")
    import torch
    import transformers
    if transformers.__version__ != "5.8.1" or torch.__version__.split("+")[0] != "2.11.0":
        raise RuntimeError("Use the pinned Transformers 5.8.1 and PyTorch 2.11.0")
    backend = NativeBackend(args.source)
    path = args.checkpoint
    try:
        if digest(path / "SOURCE_MANIFEST.sha256") != MANIFEST:
            raise ValueError("Wrong checkpoint manifest")
        backend.models.validate_manifest(path)
        with torch.inference_mode():
            inputs = first_input(backend, args.root, path)
            print("Matched original transfer-cube processor tensors", flush=True)
            detail = compare(path, inputs, diagnose=args.diagnose)
    finally:
        backend.close()
    report = dict(schema="bir.field.gdn-replay.v1", device="cpu", torch=torch.__version__,
                  transformers=transformers.__version__, window_tokens=WINDOW_TOKENS,
                  captioner_revision=MODEL_REVISIONS["captioner"], manifest_sha256=MANIFEST,
                  episode="transfer_cube/act/000003", caption_ordinal=0, input_tensor_digest=FIRST_INPUT,
                  scope="Vision tower, token embedding, input norm and first GDN only. No generation.",
                  **detail)
    with args.output.open("x") as out:
        print(json.dumps(report, indent=2), file=out)
    if args.diagnose and not (detail["diagnostic"]["same_rule_inputs"]
                              and detail["diagnostic"]["stock_repeat_exact"]):
        raise SystemExit("Different rule inputs or unstable stock replay")
    if not detail["exact_match"]:
        raise SystemExit("Different first-layer results")


if __name__ == "__main__":
    main()
