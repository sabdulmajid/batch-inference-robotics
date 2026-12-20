from threading import Event
from unittest.mock import patch

from scripts.field_gpu_run import sample


def test_telemetry_scoped_to_visible_devices_and_ordered_by_cuda():
    done = Event()
    rows = [dict(samples=0, sample_errors=0, utilization_sum=0, max_used_mib=0) for _ in range(2)]

    def measure(command, **limits):
        assert "--id=GPU-b,GPU-a" in command
        assert limits["timeout"] == 8
        done.set()
        return "GPU-a, 42, 1400\nGPU-b, 23, 340\n"

    with patch("scripts.field_gpu_run.subprocess.check_output", measure):
        sample(["GPU-b", "GPU-a"], done, rows)
    assert [r["utilization_sum"] for r in rows] == [23, 42]
    assert [r["max_used_mib"] for r in rows] == [340, 1400]


def test_incomplete_device_telemetry_is_not_treated_as_idle():
    rows = [dict(sample_errors=0) for _ in range(2)]
    with patch("scripts.field_gpu_run.subprocess.check_output", return_value="GPU-b, 72, 901"):
        sample(["GPU-b", "GPU-a"], Event(), rows)
    assert rows == [dict(sample_errors=1), dict(sample_errors=1)]
