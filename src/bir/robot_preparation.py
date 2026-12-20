"""Supply initial YAM TempSeg windows while the native worker runs inference."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Condition
from time import perf_counter
from unittest.mock import patch

from . import field_media


class _StopScan(Exception):
    """Release the streaming decoder without interrupting the native caller."""


@contextmanager
def robot_windows(backend, prepared):
    """Call inside NativeBackend._execution, around the pinned segment call.

    FLORA has a single consumer. Only the producer decodes the initial scan.
    It waits for each handoff *before* building the next window. The stream's
    payload limit excludes the window already handed to FLORA and codec buffers.
    """
    plan = field_media.initial_window_indices(backend, prepared)
    source = dict(prepared.videos)
    original = backend.pipeline.frames_for
    stats = dict(planned_windows=len(plan), prepared_windows=0, hits=0,
                 fallbacks=0, wait_s=0.0, peak_rgb_bytes=None)
    ready = Condition()
    pending = None
    stopped = False

    def handoff(indices, images):
        nonlocal pending
        with ready:
            if stopped:
                raise _StopScan
            if indices != plan[stats["prepared_windows"]]:
                raise RuntimeError("Streaming decoder changed the frame plan")
            pending = dict(zip(indices, images, strict=True))
            stats["prepared_windows"] += 1
            ready.notify_all()
            ready.wait_for(lambda: pending is None or stopped)
            if pending is not None:
                pending = None
                raise _StopScan

    def produce():
        try:
            stats["peak_rgb_bytes"] = field_media._stream(
                source, plan, handoff, field_media.DEFAULT_RGB_BYTES)
        except _StopScan:
            pass

    def finished(_):
        # A decoder failure can arrive before any handoff.
        with ready:
            ready.notify_all()

    def stop():
        nonlocal stopped
        with ready:
            stopped = True
            ready.notify_all()

    def frames_for(videos, wanted, mosaic="YAM"):
        nonlocal pending
        ordinal = stats["hits"]
        if (stopped or ordinal >= len(plan) or mosaic != "YAM"
                or videos is not prepared.videos or videos.keys() != source.keys()
                or any(videos[k] is not v for k, v in source.items())
                or not isinstance(wanted, (set, frozenset))
                or any(type(i) is not int for i in wanted)
                or wanted != set(plan[ordinal])):
            # Adaptive repairs and reordered requests must use native decoding.
            # Close speculative readers before opening another set of decoders.
            stop()
            worker.result()
            stats["fallbacks"] += 1
            return original(videos, wanted, mosaic=mosaic)

        start = perf_counter()
        with ready:
            ready.wait_for(lambda: pending is not None or worker.done())
            stats["wait_s"] += perf_counter() - start
            if pending is None:
                worker.result()
                raise RuntimeError("Streaming decoder ended before the requested window")
            images, pending = pending, None
            stats["hits"] += 1
            ready.notify_all()
            return images

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="bir-yam") as executor:
        worker = executor.submit(produce)
        worker.add_done_callback(finished)
        try:
            # Patch only the pinned segmenter's imported function. A Mock would
            # retain every call and its arguments for the whole episode.
            with patch.object(backend.pipeline, "frames_for", frames_for):
                yield stats
        finally:
            stop()
        worker.result()
