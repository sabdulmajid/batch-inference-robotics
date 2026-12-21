import pytest

from scripts.field_memory_check import SAMPLE, check_pair, report


def test_real_memory_pair_joins_labels_by_episode_and_interval():
    labels = report("labels")
    labels.reverse()
    candidate = check_pair(report("gdn-pair"), labels)
    assert candidate["captions"] == 5
    labels[0]["generated_caption"] += "!"
    with pytest.raises(ValueError, match="labels"):
        check_pair(report("gdn-pair"), labels)


@pytest.mark.parametrize(("path", "value"), [
    (("stock", "reached_inputs", SAMPLE[0], "caption"), []),
    (("ordered_inputs", SAMPLE[1], "segment", 0, 1), 1),
    (("stock", "allocator", "settings_sha256"), "0" * 64),
    (("stock", "captioner_device_map_available"), True),
    (("stock", "failed_caption_stages"), []),
    (("stock", "gpu_memory"), []),
    (("stock", "gpu_memory", 1, "total_bytes"), 32 * 1024**3),
    (("framework", "status"), "failed"),
    (("fresh", "candidate", "subprocess_seconds"), 1),
    (("fresh", "candidate", "episodes", 2, "placement_sha256"), "0" * 64),
    (("fresh", "candidate", "bounded_gdn", "layers"), 47),
    (("resume", "fresh_model_calls"), 1),
    (("allocation", "state"), "COMPLETED"),
    (("allocated_gpu_hours",), 0),
])
def test_reject_inconsistent_memory_evidence(path, value):
    pair = report("gdn-pair")
    item = pair
    for key in path[:-1]:
        item = item[key]
    item[path[-1]] = value
    with pytest.raises(ValueError):
        check_pair(pair, report("labels"))


def test_reject_offload_even_when_total_bytes_match():
    pair = report("gdn-pair")
    for row in pair["fresh"]["candidate"]["episodes"]:
        devices = row["parameter_bytes_by_device"]["captioner"]
        devices["cpu"] = devices.pop("cuda:0")
    with pytest.raises(ValueError, match="Placement"):
        check_pair(pair, report("labels"))
