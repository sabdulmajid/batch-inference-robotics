"""Exercise the real fallback when the optional inference stack is installed."""
import pytest

from bir.bounded_gdn import WINDOW_TOKENS, bounded_rule, install

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.8.1":
    pytest.skip("Uses the pinned PyTorch implementation", allow_module_level=True)
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet, torch_chunk_gated_delta_rule,
)


@pytest.fixture
def limited_threads():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("length,with_state,return_state,normalize", [
    (63, False, False, False), (2048, True, True, True),
    (2049, False, True, True), (2111, False, True, True), (2112, False, True, True),
    (4096, True, False, False), (4097, True, True, True), (4161, True, True, True),
])
@torch.inference_mode()
def test_matches_torch_recurrence(limited_threads, length, with_state, return_state, normalize):
    rng = torch.Generator().manual_seed(16)
    shape = (2, length, 2)
    q, k, v = (torch.randn(*shape, d, generator=rng, dtype=torch.bfloat16) * .1
               for d in (8, 8, 12))
    g = -torch.rand(*shape, generator=rng)
    beta = torch.rand(*shape, generator=rng).bfloat16()
    state = torch.randn(2, 2, 8, 12, generator=rng) if with_state else None
    opts = dict(initial_state=state, output_final_state=return_state,
                use_qk_l2norm_in_kernel=normalize)
    inputs = q, k, v, g, beta
    expected, final = torch_chunk_gated_delta_rule(*inputs, **opts)
    sizes = []

    def checked(*xs, **kwargs):
        sizes.append(xs[0].shape[1])
        return torch_chunk_gated_delta_rule(*xs, **kwargs)

    result, last = bounded_rule(checked, *inputs, **opts)
    assert torch.equal(result, expected) and torch.isfinite(result).all()
    assert result.dtype == expected.dtype
    assert sum(sizes) == length and max(sizes) <= WINDOW_TOKENS
    assert all(size % 64 == 0 for size in sizes[:-1])
    if length > WINDOW_TOKENS:
        assert sizes[-1] >= 64
        assert len(sizes) == (length + WINDOW_TOKENS - 1) // WINDOW_TOKENS
    if return_state:
        assert last.dtype == torch.float32 and torch.equal(last, final)
    else:
        assert last is final is None


def test_unsupported_modes_fail_closed():
    with pytest.raises(RuntimeError, match="inference only"):
        bounded_rule(None, *([None] * 5))
    with torch.inference_mode(), pytest.raises(ValueError, match="scan size"):
        bounded_rule(None, *([None] * 5), chunk_size=32)


def test_only_pinned_fallback_instances_patched():
    config = transformers.Qwen3_5Config()
    text = config.text_config
    text.num_hidden_layers = 64
    text.layer_types = ["linear_attention" if i % 4 != 3 else "full_attention" for i in range(64)]
    text.linear_num_value_heads = 48
    text.linear_key_head_dim = text.linear_value_head_dim = 128
    with torch.device("meta"):
        model = torch.nn.ModuleList(Qwen3_5GatedDeltaNet(text, i) for i in range(64) if i % 4 != 3)
    model.config = config
    model.eval()
    model[-1].chunk_gated_delta_rule = None
    with pytest.raises(RuntimeError, match="expected|Expected"):
        install(model)
    assert model[0].chunk_gated_delta_rule is torch_chunk_gated_delta_rule
    model[-1].chunk_gated_delta_rule = torch_chunk_gated_delta_rule
    original = model[0].forward
    audit = install(model)
    assert model[0].forward == original
    assert audit["calls"] == [0] * 48
    assert all(m.chunk_gated_delta_rule.func is bounded_rule for m in model)
    with pytest.raises(RuntimeError):
        install(model)
