"""Guard the evidence from the real CPU replay and the optional diagnostics."""
from pathlib import Path
import json
import math

import pytest

from scripts import field_gdn_replay as replay


def test_linux_replay_preserves_failed_exact_agreement():
    reports = Path(__file__).resolve().parents[1] / "reports"

    def load(name):
        return json.loads((reports / name).read_text())

    result = load("field-gdn-replay.json")
    pilot = load("field-gdn-pilot.json")
    assert pilot["ordered_inputs"]["caption"][0][:2] == [result["input_tensor_digest"], result["tokens"]]
    assert result["input_tensor_digest"] == replay.FIRST_INPUT
    assert result["manifest_sha256"] == replay.MANIFEST
    assert result["captioner_revision"] == pilot["fresh"]["model_revisions"]["captioner"]
    assert result["tokens"] == 11426 and result["video_tokens"] == 10296
    assert result["exact_match"] is False
    for part in ("rule_output", "state", "projected_output"):
        assert result["sha256"]["stock"][part] != result["sha256"]["bounded"][part]
    linux, mac = (load(f"field-reuse-{system}.json") for system in ("linux", "macos"))
    for field in ("manifest_sha256", "captions_sha256", "tempseg", "captioner"):
        assert linux[field] == mac[field]
    assert linux["caption_scales"] != mac["caption_scales"]


def test_diagnostic_reproduces_original_replay_and_localizes_differences():
    reports = Path(__file__).resolve().parents[1] / "reports"
    original = json.loads((reports / "field-gdn-replay.json").read_text())
    repeat = json.loads((reports / "field-gdn-diagnostic.json").read_text())
    diag = repeat.pop("diagnostic")
    stock_repeat = repeat["sha256"].pop("stock_repeat")
    assert stock_repeat == original["sha256"]["stock"]
    assert repeat == original
    assert diag["stock_repeat_exact"] and diag["same_rule_inputs"]
    inputs = diag["rule_inputs"]
    assert set(inputs["stock"]) == {"query", "key", "value", "g", "beta"}
    assert inputs["stock"] == inputs["stock_repeat"] == inputs["bounded"]
    for item in diag["differences"]["stock_repeat"].values():
        assert item["bitwise_different_elements"] == item["numerically_different_elements"] == 0
        assert item["max_abs_error"] == item["relative_l2_error"] == 0
    changed = diag["differences"]["bounded"] | diag["normalization"]
    for name, count in {"rule_output": 22201, "state": 270335, "projected_output": 193104,
                        "query": 2698, "key": 3771}.items():
        item = changed[name]
        assert item["bitwise_different_elements"] == item["numerically_different_elements"] == count
        assert 0 < item["relative_l2_error"] < math.inf
        assert 0 < item["max_abs_error"] < math.inf
        if name != "state":
            assert item["first_bitwise_difference_token_zero_based"] == 2856


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_difference_counts_keep_signed_zero_and_token_offsets(dtype):
    torch = pytest.importorskip("torch")
    stock = torch.zeros((1, 68, 2), dtype=getattr(torch, dtype))
    stock[0, 0, 0] = 2
    other = stock.clone()
    other[0, 64, 1] = -0.0
    other[0, 66, 0] = 3
    other[0, 67, 0] = -4
    result = replay.differences(stock, other)
    assert result["first_bitwise_difference_token_zero_based"] == 64
    assert result["bitwise_different_elements"] == 3
    assert result["numerically_different_elements"] == 2
    assert result["max_abs_error"] == 4
    assert result["relative_l2_error"] == 2.5
    zero = torch.zeros_like(stock)
    equal = replay.differences(zero, zero, token_axis=False)
    assert equal["relative_l2_error"] is None
    assert equal["numerically_different_elements"] == 0
    assert "first_bitwise_difference_token_zero_based" not in equal
    other[0, 0, 0] = math.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        replay.differences(stock, other)


def test_compare_norm_windows_without_mutating_inputs():
    torch = pytest.importorskip("torch")
    if pytest.importorskip("transformers").__version__ != "5.8.1":
        pytest.skip("Requires the pinned FLORA environment")
    x = torch.ones(1, 2049, 2, 8, dtype=torch.bfloat16)
    with torch.inference_mode():
        result = replay.norm_check(x)
    assert result["elements"] == x.numel()
    assert result["bitwise_different_elements"] == 0
    assert torch.equal(x, torch.ones_like(x))
