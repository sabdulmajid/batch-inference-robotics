import json

import pytest

from bir.manifest import file_sha256
from scripts import field_sample as sample


def test_cost_panel_uses_pinned_order_and_all_three_cameras(tmp_path, monkeypatch):
    hashes, jobs = {}, []
    for episode in reversed(list(sample.cameras())):
        job = dict(id=episode)
        hashes[episode] = {}
        for role, key in (("main", "video"), ("left_wrist", "left_wrist"), ("right_wrist", "right_wrist")):
            path = tmp_path / (str(len(jobs)) + key)
            path.write_bytes((episode + role).encode())
            hashes[episode][role] = file_sha256(path)
            job[key] = str(path)
        jobs.append(job)
    order = list(sample.cameras())
    monkeypatch.setattr(sample, "cameras", lambda: {i: hashes[i] for i in order})
    monkeypatch.setattr(sample, "get_jobs", lambda root, download: jobs)
    target = tmp_path / "inputs.jsonl"
    assert sample.freeze(tmp_path, None, target, cost_panel=True) == order
    assert [json.loads(line)["source_sha256"] for line in target.read_text().splitlines()] == [
        hashes[i] for i in order]
    with pytest.raises(FileExistsError):
        sample.freeze(tmp_path, None, target, cost_panel=True)
    assert sample.freeze(tmp_path, 3, tmp_path / "legacy.jsonl") == sample.SAMPLE
    with pytest.raises(ValueError, match="complete manifest"):
        sample.freeze(tmp_path, 3, target, cost_panel=True)
    jobs.pop()
    with pytest.raises(ValueError, match="Incomplete cost panel"):
        sample.freeze(tmp_path, None, target, cost_panel=True)


def test_resume_exception_applies_only_to_both_fixed_deployments():
    from types import SimpleNamespace
    from scripts.verify_workflow_resume import verify_manifest
    jobs = [SimpleNamespace(id=name, source_sha256=hashes, profile="yam", instruction="", yam32=False)
            for name, hashes in sample.cameras().items()]
    verify_manifest(jobs, "robot-bounded", 4, True)
    verify_manifest(jobs, "robot-stream", 8, True)
    with pytest.raises(ValueError, match="one to three"):
        verify_manifest(jobs, "robot-bounded", 4, False)
    for rows, mode, headroom in [(jobs, "robot-stream", 4), (jobs, "optimized", 4),
                                 (jobs[:-1], "robot-bounded", 4), (jobs[::-1], "robot-bounded", 4)]:
        with pytest.raises(ValueError, match="pinned"):
            verify_manifest(rows, mode, headroom, True)
    jobs[-1].source_sha256["main"] = "0" * 64
    with pytest.raises(ValueError, match="pinned"):
        verify_manifest(jobs, "robot-bounded", 4, True)
