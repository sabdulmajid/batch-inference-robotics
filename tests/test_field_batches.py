"""CPU tests for LeRobot loading and for the CUDA stream handoff protocol."""
from unittest.mock import MagicMock, call, patch

import pytest

from bir.field_batches import _prefetch, check_device, iter_batches
from scripts.field_loader import action_bounds, check_batches, main


def test_reject_unbounded_batches_and_unavailable_cuda_before_io():
    for size in (0, True, 4097):
        with pytest.raises(ValueError, match="batch size"):
            check_device("cpu", size)
    with pytest.raises(ValueError, match="Choose cpu or cuda"):
        check_device("auto", 64)
    fake = MagicMock()
    fake.cuda.is_available.return_value = False
    with patch.dict("sys.modules", torch=fake), patch("sys.argv", [
        "field_loader", "--dataset", "missing", "--selection", "missing", "--device", "cuda"
    ]), patch("scripts.field_loader.validate_selection") as validate:
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 2
        fake.cuda.is_available.assert_called_once()
        validate.assert_not_called()


def test_copy_wait_order_and_early_close():
    ops = MagicMock()
    copies, consumer = ops.copies, ops.consumer
    ops.cuda.Stream.return_value = copies
    ops.cuda.current_stream.return_value = consumer
    host = [ops.first, ops.second, ops.third]
    batches = _prefetch(iter({"x": t} for t in host), ops.cuda, "selected")
    assert next(batches) == {"x": ops.first.to.return_value}
    assert ops.mock_calls.index(call.first.to("selected", non_blocking=True)) < (
        ops.mock_calls.index(call.consumer.wait_stream(copies))
    ) < ops.mock_calls.index(call.second.to("selected", non_blocking=True))
    ops.first.to.return_value.record_stream.assert_called_once_with(consumer)
    ops.third.to.assert_not_called()
    batches.close()
    copies.synchronize.assert_called_once()


def test_stream_drains_on_unpinned_input():
    cuda, host = MagicMock(), MagicMock()
    host.is_pinned.return_value = False
    with pytest.raises(RuntimeError, match="pinned"):
        next(_prefetch(iter([{"x": host}]), cuda, "selected"))
    host.to.assert_not_called()
    cuda.Stream.return_value.synchronize.assert_called_once()


def test_one_copy_ahead_and_bounded_outstanding_consumer_work():
    cuda = MagicMock()
    stream = cuda.current_stream.return_value
    rows = [MagicMock() for _ in range(4)]
    batches = _prefetch(iter({"x": r} for r in rows), cuda, "selected")
    for i, row in enumerate(rows):
        assert next(batches) == {"x": row.to.return_value}
        assert sum(t.to.call_count for t in rows) == min(len(rows), i + 2)
        assert stream.record_event.return_value.synchronize.call_count == max(0, i-1)
    assert next(batches, None) is None
    cuda.Stream.return_value.synchronize.assert_called_once()


def test_real_cpu_reader_order_extrema_and_partial_batch():
    torch = pytest.importorskip("torch")
    values = [[-1., 2.], [3., -1.], [0., 4.]]
    rows = [{"index": i, "action": torch.tensor(a, dtype=torch.float64)} for i, a in enumerate(values)]
    reference = [{"index": i, "action": a} for i, a in enumerate(values)]
    batches = list(iter_batches(rows, batch_size=2))
    assert [b["index"].tolist() for b in batches] == [[0, 1], [2]]
    assert all(b["action"].dtype == torch.float64 for b in batches)
    bounds = None
    for b in batches:
        bounds = action_bounds(b["action"], bounds)
    assert [t.tolist() for t in bounds] == [[-1., -1.], [3., 4.]]
    columns = ["index", "action"]
    assert check_batches(rows, iter(reference), columns, "cpu", 2) == {"checked_rows": 3}
    for bad in (reference[::-1], reference[:-1], reference + reference):
        with pytest.raises(ValueError):
            check_batches(rows, iter(bad), columns, "cpu", 2)
