"""Ordered LeRobot tensor batches for CPU or the current visible CUDA device."""
from __future__ import annotations


def check_device(device, batch_size):
    """Fail before scanning a dataset or opening a training loop."""
    if device not in ("cpu", "cuda"):
        raise ValueError("Choose cpu or cuda")
    if type(batch_size) is not int or not 1 <= batch_size <= 4096:
        raise ValueError("Choose a batch size from 1 to 4096")
    if device == "cuda":
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("CUDA batches require a CUDA build of PyTorch") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available to PyTorch")
        if not torch.version.cuda:
            raise RuntimeError("Use a CUDA build of PyTorch for NVIDIA GPU batches")


def _prefetch(source, cuda, device):
    """Overlap one pinned host transfer with work on the consumer stream."""
    copies = cuda.Stream(device=device)

    def enqueue():
        host = next(source, None)
        if host is None:
            return None
        with cuda.stream(copies):
            if not all(t.is_pinned() for t in host.values()):
                raise RuntimeError("CUDA prefetch requires pinned CPU tensors")
            # The PyTorch pinned allocator protects these buffers through async DMA.
            return {key: t.to(device, non_blocking=True) for key, t in host.items()}

    previous = None
    try:
        pending = enqueue()
        while pending is not None:
            current = pending
            consumer = cuda.current_stream(device)
            consumer.wait_stream(copies)  # Wait only for the current batch.
            for tensor in current.values():
                tensor.record_stream(consumer)
            pending = enqueue()
            yield current
            # Bound outstanding work even when the consumer queues kernels faster
            # than they complete. The current batch can run during this wait.
            completed = consumer.record_event()
            del current
            if previous is not None:
                previous.synchronize()
            previous = completed
    finally:
        copies.synchronize()


def iter_batches(rows, *, device="cpu", batch_size=64):
    """Yield batches of numeric tensors, preserving row order, dtype and tail.

    Supply the filtered LeRobot dataset with hf_transform_to_torch installed.
    Use each CUDA batch on the stream current at next(). Iterate in a single
    process. Close the iterator on early exit to drain pending copies.
    """
    check_device(device, batch_size)
    import torch
    from torch.utils.data import DataLoader

    source = iter(DataLoader(rows, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=device == "cuda"))
    if device == "cpu":
        yield from source
    else:
        target = torch.device("cuda", torch.cuda.current_device())
        yield from _prefetch(source, torch.cuda, target)
