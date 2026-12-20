from pathlib import Path
import json

import pytest

from scripts.field_results import motion, screen, spans, verify, windows


def row(t):
    return {"action": [t, 2], "observation.state": [0, 2]}


def test_starts_at_boundary_and_future_independence():
    rows = list(map(row, range(240)))
    labels = ["robot"]*78 + ["preintv"]*2 + ["intv"]*4 + ["robot"]*155 + ["intv"]
    assert list(spans(labels)) == [(80, 84), (239, 240)]
    chosen, = windows(42, rows, labels)
    assert chosen["frame"] == 0 and chosen["onsets"] == [80]
    assert (chosen["gap"], chosen["change"]) == motion(rows[:80])
    rows[80:] = [row(1e12)]*160
    assert list(windows(42, rows, labels)) == [chosen]
    assert not list(windows(42, rows[:159], labels[:159]))
    with pytest.raises(ValueError):
        list(windows(42, rows, labels[1:]))


def test_rounded_budget_ties_and_multiple_onsets():
    candidates = [dict(id=i, frame=0, gap=1, change=i, onsets=[81, 85] if i == 0 else [])
                  for i in reversed(range(6))]
    result = screen(candidates, 3)
    assert result["review_budget"] == 2
    assert result["gap"]["selected"] == [[0, 0], [1, 0]]
    assert result["gap"]["onsets"] == 2
    assert result["gap"]["hits"] == result["gap"]["missed_total"] == 1
    assert result["change"]["hits"] == 0
    assert result["random_hits"] == 2/6


def test_fail_closed_on_source_change(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(b"abc")
    with pytest.raises(ValueError, match="Source mismatch"):
        verify(path, dict(bytes=3, sha256="0"*64, path="file"))


def test_field_denominators_and_published_scores():
    root = Path(__file__).resolve().parents[1] / "reports"
    results = json.loads((root / "field-results.json").read_text())
    rack, folds = results["rack"], results["folding"]
    assert len(rack["episodes"]) == 30 and len(folds["attempts"]) == 28
    assert len(rack["scores"]) == rack["windows"] == 963
    assert rack["positive_windows"] == rack["onsets"] == 56
    assert rack["gap"]["hits"] + rack["gap"]["false_alerts"] == rack["review_budget"]
    assert len({e["id"] for e in folds["attempts"]}) == 28
    assert sum(folds["outcomes"].values()) == 28
    for key in ("gap", "shortest"):
        ids = folds[key]["ids"]
        assert len(set(ids)) == 7
        assert folds[key]["hits"] == sum(
            a["outcome"] == "successful" for a in folds["attempts"] if a["id"] in ids)
