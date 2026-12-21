"""Limit FP32 workspace in the pinned Captioner's PyTorch Gated DeltaNet.

Only the rule after projection and convolution is partitioned. Its existing
64-token scan can start from the previous window's final FP32 state. A cut
within a scan group would insert padding and change the recurrence.
"""
from functools import partial

WINDOW_TOKENS = 2048
GROUP = 64
LAYERS = 48


def bounded_rule(rule, query, key, value, g, beta, chunk_size=GROUP,
                 initial_state=None, output_final_state=False,
                 use_qk_l2norm_in_kernel=False, *, audit=None, layer=None):
    import torch

    if torch.is_grad_enabled():
        raise RuntimeError("Bounded GDN is inference only")
    if chunk_size != GROUP or WINDOW_TOKENS % GROUP:
        raise ValueError("Unsupported GDN scan size")
    length = query.shape[1]
    inputs = query, key, value, g, beta
    if not length or any(x.shape[:2] != query.shape[:2] for x in inputs):
        raise ValueError("Inconsistent GDN batch or token counts")

    state = initial_state
    result = None
    start = 0
    while start < length:
        stop = min(start + WINDOW_TOKENS, length)
        # Avoid a separate short tail. A single-token slice produced
        # different BF16 results on Linux. Shift a whole scan group
        # so that only the last call pads, as in the stock rule.
        if 0 < length - stop < GROUP:
            stop -= GROUP
        need_state = stop < length or output_final_state
        part, state = rule(
            *(x[:, start:stop] for x in inputs),
            chunk_size=GROUP, initial_state=state, output_final_state=need_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if need_state and (state is None or state.dtype != torch.float32):
            raise RuntimeError("GDN continuation needs the original FP32 state")
        if part.dtype != query.dtype or part.shape != value[:, start:stop].shape:
            raise RuntimeError("Unexpected GDN output shape or dtype")
        if length <= WINDOW_TOKENS:
            result = part
        else:
            if result is None:
                result = part.new_empty(value.shape)
            result[:, start:stop].copy_(part)
            del part
        start = stop
    if audit is not None:
        audit["calls"][layer] += 1
        audit["windows"][layer] += (length + WINDOW_TOKENS - 1) // WINDOW_TOKENS
        audit["tokens"][layer] += length
    return result, state


def install(model):
    """Bind per-instance callables. Never patch global functions or weight hooks."""
    import transformers
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5GatedDeltaNet, torch_chunk_gated_delta_rule,
    )

    if transformers.__version__ != "5.8.1":
        raise RuntimeError("Bounded GDN requires Transformers 5.8.1")
    config = model.config.text_config
    indices = [i for i, kind in enumerate(config.layer_types) if kind == "linear_attention"]
    layers = [m for m in model.modules() if isinstance(m, Qwen3_5GatedDeltaNet)]
    if (config.model_type != "qwen3_5_text" or len(config.layer_types) != 64
            or len(indices) != LAYERS or [m.layer_idx for m in layers] != indices
            or any(m.training or (m.num_v_heads, m.head_k_dim, m.head_v_dim) != (48, 128, 128)
                   or m.chunk_gated_delta_rule is not torch_chunk_gated_delta_rule for m in layers)):
        raise RuntimeError("Expected the pinned 48 Captioner GDN layers in eval mode with the PyTorch fallback")
    audit = dict(version=1, window_tokens=WINDOW_TOKENS, group_tokens=GROUP, layers=indices,
                 calls=[0] * LAYERS, windows=[0] * LAYERS, tokens=[0] * LAYERS)
    for index, module in enumerate(layers):
        module.chunk_gated_delta_rule = partial(
            bounded_rule, torch_chunk_gated_delta_rule, audit=audit, layer=index,
        )
    return audit
