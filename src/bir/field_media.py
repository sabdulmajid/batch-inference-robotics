"""CPU preparation of the pinned FLORA three-camera YAM initial TempSeg scan.

The callback consumes one ordered window at a time. No model, tokenizer, GPU,
or network is required. The production inference path remains independent.
"""
from collections import Counter
from contextlib import ExitStack
from fractions import Fraction

ROLES = ("main", "left_wrist", "right_wrist")
DEFAULT_RGB_BYTES = 128 * 1024**2


def initial_window_indices(backend, episode):
    """Use FLORA's own scheduler and clock selection, including padded slots."""
    from flora_runtime.video_segmentation.fine_temporal import window_from_scope
    from flora_runtime.video_segmentation.scope_scheduler import schedule_fine_scopes

    if (episode.profile != "YAM" or set(episode.videos) != set(ROLES)
            or episode.job.get("yam32")):
        raise ValueError("Requires three synchronized cameras and the 16 s YAM profile")
    backend.media.check_synchronized(episode.videos)
    main = episode.videos["main"]
    adapter = backend.pipeline.a
    scopes = schedule_fine_scopes(
        source_id="upload_" + main.sha256[:24],
        duration_s=main.duration_s,
        window_profile_id=adapter.PROFILES["yam"],
    )
    return [
        tuple(adapter.temporal_frame_plan(window_from_scope(s), list(main.pts_us))
              ["source_frame_indices"])
        for s in scopes
    ]


def _selected(video, wanted):
    """Forward-only equivalent of native media.decode_selected(canonical=True)."""
    import av
    from canonical_rgb import canonical_rgb

    with av.open(str(video.path), options={"err_detect": "explode"}) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        origin = None
        for i, frame in enumerate(container.decode(stream)):
            if i == 0:
                origin = frame.pts
            if i not in wanted:
                continue
            if origin is None or frame.pts is None or (
                Fraction(frame.pts - origin) * stream.time_base * 1_000_000 != video.pts_us[i]
            ):
                raise ValueError("Source timestamps changed during decoding")
            if (frame.width, frame.height) != video.size:
                raise ValueError("Source dimensions changed during decoding")
            # Use the pinned integer conversion under exactly the native
            # conditions. Odd canvas sizes and other formats use PyAV.
            if (frame.format.name == "yuv420p" and frame.width % 16 == 0
                    and frame.height % 2 == 0 and int(frame.colorspace) in (2, 5, 6)
                    and int(frame.color_range) in (0, 1)):
                yield i, canonical_rgb(frame)
            else:
                yield i, frame.to_image().convert("RGB")


def _stream(videos, windows, consume, max_rgb_bytes):
    from PIL import Image
    from composers import (CAPTION_MOSAIC_HEIGHT, CAPTION_MOSAIC_WIDTH,
                           compose_top_dominant_mosaic)

    size = (CAPTION_MOSAIC_WIDTH, CAPTION_MOSAIC_HEIGHT)
    frame_bytes = size[0] * size[1] * 3
    # Remember future uses by index, without retaining source images.
    remaining = Counter(i for window in windows for i in set(window))
    if not remaining or min(remaining) < 0 or max(remaining) >= len(videos["main"].pts_us):
        raise ValueError("Invalid source frame plan")
    overlap = {}
    peak = 0
    with ExitStack() as stack:
        readers = [_selected(videos[role], remaining) for role in ROLES]
        for reader in readers:
            stack.callback(reader.close)
        for indices in windows:
            wanted = sorted(set(indices))
            # Bound current window and carry-over RGB payloads. Pillow storage,
            # scratch space, and source decoder surfaces are separate.
            extra = sum(remaining[i] > 1 for i in wanted)
            required = (len(wanted) + len(overlap.keys() - set(wanted)) + extra) * frame_bytes
            if required > max_rgb_bytes:
                raise MemoryError("Window and retained mosaics exceed RGB payload cap")
            peak = max(peak, required)
            current = {}
            for i in wanted:
                if i in overlap:
                    current[i] = Image.frombytes("RGB", size, overlap.pop(i))
                else:
                    views = []
                    for reader in readers:
                        index, image = next(reader, (None, None))
                        if index != i:
                            raise ValueError("Missing frame or out-of-order window")
                        views.append(image)
                    current[i] = compose_top_dominant_mosaic(*views)
                    del views, image
                remaining[i] -= 1
                if remaining[i]:
                    # A callback may mutate a PIL image. Keep an isolated copy
                    # only for the overlapping indices of subsequent windows.
                    overlap[i] = current[i].tobytes()
            consume(indices, tuple(current[i] for i in indices))
            del current
    return peak


def prepare_windows(backend, episode, consume, *, method="stream",
                    max_rgb_bytes=DEFAULT_RGB_BYTES):
    """Call consume(indices, images) for each initial window in order.

    Use NativeBackend.prepare() and release all image references before the
    callback returns. The stream cap covers assembled RGB payloads only. The
    cache method uses the supplied backend's decoded frame cache instead.
    """
    windows = initial_window_indices(backend, episode)
    if method == "stream":
        peak = _stream(episode.videos, windows, consume, max_rgb_bytes)
    elif method == "cache":
        peak = None
        with backend._execution():
            for indices in windows:
                current = backend.media.frames_for(episode.videos, set(indices), mosaic="YAM")
                consume(indices, tuple(current[i] for i in indices))
                del current
    else:
        raise ValueError("Unknown window preparation method")
    return dict(windows=len(windows), slots=sum(map(len, windows)),
                unique_frames=len(set().union(*windows)), stream_peak_rgb_bytes=peak)
