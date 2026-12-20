"""CPU tests for the field benchmark. Synthetic videos exercise errors only here."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from bir.field_media import DEFAULT_RGB_BYTES, initial_window_indices, prepare_windows
from bir.native import NativeBackend
from scripts.field_media import BASELINE_BYTES, ORDER, compare

SOURCE = Path(__file__).resolve().parents[1] / "third_party" / "Flora"


class ComparisonTests(unittest.TestCase):
    def test_require_full_workload_and_ordered_digest_before_timing(self):
        jobs = [{"id": "example"}]
        calls = []

        def worker(method, check):
            calls.append((method, check))
            episode = dict(id="example", duration_s=2, slots=64, unique_frames=8,
                           windows=1, wall_s=1, stream_peak_rgb_bytes=4)
            if check:
                episode["mosaic_sha256"] = "example"
            return dict(method=method, wall_s=1, peak_rss_mib=1, episodes=[episode])

        result = compare(jobs, worker)
        self.assertFalse(result["meets_1_5x"])
        self.assertEqual(calls, [("cache", True), ("stream", True)]
                         + [(m, False) for m in ORDER])

        def bad_digest(method, check):
            self.assertTrue(check)
            row = worker(method, check)
            row["episodes"][0]["mosaic_sha256"] = method
            return row

        with self.assertRaisesRegex(ValueError, "Mosaic"):
            compare(jobs, bad_digest)
        with self.assertRaisesRegex(ValueError, "identity"):
            compare(jobs * 2, worker)

        def short_run(method, check):
            row = worker(method, check)
            if not check:
                row["episodes"][0]["slots"] -= 1
            return row

        with self.assertRaisesRegex(ValueError, "Timed work"):
            compare(jobs, short_run)


@unittest.skipUnless((SOURCE / "captioner/batch_utils/models.json").is_file(),
                     "Requires the pinned FLORA checkout")
class WindowTests(unittest.TestCase):
    def test_order_overlap_padding_immutability_and_limits(self):
        import av
        import numpy as np

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        job = {"id": "example", "profile": "yam"}
        for j, role in enumerate(("video", "left_wrist", "right_wrist")):
            job[role] = str(Path(temp.name) / f"{role}.mp4")
            with av.open(job[role], "w") as video:
                stream = video.add_stream("mpeg4", rate=8)
                stream.codec_context.thread_count = 1
                # Exercise both the canonical path and the unaligned fallback.
                stream.width, stream.height = 64 + 2 * j, 48
                stream.pix_fmt = "yuv420p"
                for i in range(8 * 19):
                    pixels = np.zeros((48, stream.width, 3), dtype=np.uint8)
                    pixels[:, :, j] = i + 20
                    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    for packet in stream.encode(frame):
                        video.mux(packet)
                for packet in stream.encode():
                    video.mux(packet)

        backend = NativeBackend(SOURCE, frame_cache_bytes=BASELINE_BYTES)
        self.addCleanup(backend.close)
        ep = backend.prepare(job)
        plan = initial_window_indices(backend, ep)
        self.assertGreater(len(plan), 1)
        self.assertTrue(set(plan[0]).intersection(plan[1]))

        def capture(method):
            outputs = []

            def consume(indices, images):
                outputs.append((indices, [sha256(im.tobytes()).digest() for im in images]))
                if method == "stream":
                    for im in images:
                        im.paste("red", (0, 0, *im.size))

            stats = prepare_windows(backend, ep, consume, method=method)
            self.assertEqual([i for i, _ in outputs], plan)
            self.assertGreater(stats["slots"], stats["unique_frames"])
            return outputs, stats

        expected, _ = capture("cache")
        actual, stats = capture("stream")
        self.assertEqual(actual, expected)
        self.assertLessEqual(stats["stream_peak_rgb_bytes"], DEFAULT_RGB_BYTES)
        with self.assertRaises(MemoryError):
            prepare_windows(backend, ep, self.fail, max_rgb_bytes=1)
        with self.assertRaisesRegex(ValueError, "YAM"):
            prepare_windows(backend, replace(ep, profile="Human"), self.fail)
        wrist = ep.videos["right_wrist"]
        changed = replace(wrist, pts_us=wrist.pts_us[:-1])
        with self.assertRaisesRegex(ValueError, "timestamps"):
            prepare_windows(backend, replace(ep, videos={**ep.videos, "right_wrist": changed}),
                            self.fail)
        self.assertFalse(any(backend.session.load_counts.values()))
