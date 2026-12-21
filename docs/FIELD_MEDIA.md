# Prepare three-camera robot recordings on CPU

On 12 recorded ACT attempts, streaming reduced median preparation time from
**32.00 to 19.65 seconds**. Peak process memory fell from **558 to 239 MiB**.
Each method produced the same 2,752 ordered RGB images and relative timestamps.
The speed ratio of **1.63×** passed the [1.5× CPU target](FIELD_PROTOCOL.md).

This measures the work up to the first set of TempSeg image inputs. The
benchmark made zero model calls. See the separate [native GPU results](ROBOT_HARDWARE.md)
for the streaming reader with TempSeg and Captioner.

| Method | Pass 1 | Pass 2 | Median | Peak resident memory |
|---|---:|---:|---:|---:|
| Released decoded-frame cache, 256 MiB | 32.024 s | 31.983 s | 32.004 s | 558.23 MiB |
| Stream with bounded window reuse | 19.691 s | 19.616 s | 19.654 s | 238.67 MiB |

[Machine-readable report](../reports/field-media.json) ·
[Input hashes and IDs](../manifests/field-media.json) ·
[Benchmark script](../scripts/field_media.py)

## What changed

A long attempt can use the same frames in several overlapping windows.
The released path requests each window separately. Even with cached frames,
a cache miss can require another decode from the start of each file.

After source validation, the [streaming reader](../src/bir/field_media.py)
advances through the three videos together. It composes each selected frame
once. It saves a separate RGB copy only when another window needs the image.
This isolates later windows from edits by a consumer. It restores repeated
indices and the original window order before passing the images to the caller.

To use it on a different recording, supply three synchronized files and a
callback that finishes with each window before it returns.

```python
from bir.field_media import prepare_windows
from bir.native import NativeBackend

def inspect(indices, images):
    print(indices[0], indices[-1], len(images), images[0].size)

backend = NativeBackend("third_party/Flora")
try:
    episode = backend.prepare(dict(profile="yam", video="top.mp4",
                                   left_wrist="left.mp4", right_wrist="right.mp4"))
    print(prepare_windows(backend, episode, inspect))
finally:
    backend.close()
```

The reader supports FLORA's 16-second YAM camera layout and initial
forward scan only. It rejects mismatched clocks, missing requested frames,
unsupported layouts and plans that exceed the RGB limit. Keep inputs
unchanged during processing. The default 128 MiB limit covers active
mosaic RGB payloads and retained copies. The largest measured plan needed
119,439,360 bytes. Additional memory includes source frames, decoder and
Pillow buffers, object overhead and any images retained by the caller.

## Reproduce from the repository root

Use a clean checkout of [NVIDIA FLORA](https://github.com/NVIDIA/Flora/tree/129a2ada74c526ee4692f3d1b111bea6ca19d5b7).
Review its terms and the [ArmnetBench RoboMeter dataset](https://huggingface.co/datasets/armnet/armnetbench_v01_robometer/tree/v1.0)
before use. The downloads total 32.91 MB. The repository stores file hashes,
measurements and predictions. It excludes the original MP4s. Use curl with `--max-filesize` support
and a fresh output filename. Skip the Git setup if that exact upstream
revision is already installed under `third_party/Flora`.

```sh
git clone https://github.com/NVIDIA/Flora.git third_party/Flora
git -C third_party/Flora checkout --detach 129a2ada74c526ee4692f3d1b111bea6ca19d5b7
python3.13 -m venv .local/media-env
. .local/media-env/bin/activate
python -m pip install av==16.0.1 Pillow==12.3.0 numpy==2.5.4 PyYAML==6.0.3
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B scripts/field_media.py --root .local/field-media/media --download-only
python -B scripts/field_media.py --root .local/field-media/media --output .local/field-media/repeat.json
```

## Prepare a GPU annotation run

First use the pinned FLORA checkout and the 32.91 MB download above.
Use the [field environment](OTHER_STUDIES.md#choose-training-data-on-cpu) for these
CPU checks. Start in the repository root. Choose unused output paths.

```sh
python scripts/field_media.py --root .local/field-media/media --download-only
python scripts/field_stream_check.py --local-reference --output .local/stream-check.json --manifest .local/robot.jsonl
bir inspect --source third_party/Flora --manifest .local/robot.jsonl
```

The [CPU check](../reports/field-stream-check.json) ran the pinned TempSeg
predictor up to the image processor. Test callbacks replaced processing
and generation. All 43 initial windows matched the reference across 12
recordings. We checked frame indices, timestamps and all 2,752 RGB images.
No window required fallback. A [second check on Linux](../reports/field-stream-linux.json)
matched all 2,752 images against native decoding on that host. None of the
12 full recording digests matched across the Mac and Linux machines.
The pinned source bytes, window counts, distinct frame counts and durations
were the same. This does not establish pixel identity across platforms.
Use the same host for paired comparisons. Omit `--local-reference` to
require the original Mac digest instead.

The command also creates a private manifest
for one cube transfer recording with top, left wrist and right wrist views.
It contains absolute paths and hashes. Generate it where the files reside.

**Verified on four RTX 3090s.** Inside an authorized allocation, follow
the [native environment and model checks](QUICKSTART.md#prepare-the-native-environment-and-hardware)
with this version of `bir`. Use four RTX 3090s for the
[robot check](ROBOT_HARDWARE.md). The earlier three-card setup ran out of
memory on the first cube transfer caption. For three cards, see the
[bounded rule and its limits](FLORA_MEMORY.md).

```sh
bir annotate --source "$FLORA_SOURCE" --manifest .local/robot.jsonl \
  --run-dir .local/robot-run --condition robot-stream --captioner-headroom-gib 8
bir status --run-dir .local/robot-run
bir export --run-dir .local/robot-run --output .local/robot-labels.jsonl
```

This mode requires the three-camera `yam` profile, 16-second windows
and batch size one. It preserves the native camera layout and source
clocks. It stages TempSeg and Captioner separately and reuses each model
across episodes. One CPU worker prepares the next TempSeg window while
the model processes the current one. The producer has a 128 MiB RGB
budget plus the active consumer window and decoder overhead. Unexpected
or adaptive requests use native decoding. Captioner and fallback decoding
use a 256 MiB decoded-frame cache.

Repeat the same annotation command to resume. Check both stages and
inspect `engine.residency` and `engine.robot_stream` in the saved annotation
JSON. The stream counters report hits, fallbacks, wait time and peak
producer RGB bytes. Compare with `--condition optimized` in a separate run
directory on the same inputs before making any speed or fidelity claim.
The local single-view review page cannot play a three-camera job.
The [recording viewer](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu)
shows the published robot labels and the original three views.

## Measurement limits

- The compact v1.0 files show two-arm attempts at cube transfer, towel
  folding, candle insertion and opening a lamp door. Each task used attempts
  3–5. Earlier attempts informed development. Each recording supplies a top
  camera and two wrist views at 426 × 240 and 20 Hz. The YAM profile selects
  FLORA's camera geometry. Matching file clocks cannot establish physical
  synchronization at capture.
- Across 448.4 seconds of recordings, 43 initial windows requested 1,799
  distinct source positions across episodes. Each window has 64 slots.
  Two separate checks compared a per-episode SHA-256 digest of window
  lengths, indices, relative timestamps and every 768 × 648 RGB byte.
  A missing attempt or a mismatch blocks timing.
- The four timed processes ran in cache, stream, stream, cache order on
  macOS arm64 with Python 3.13.7 and a warm file cache. Each timed pass
  processes all 12 attempts. Timers include source probes and hashing,
  scheduling, decoding, composition and ordering. They exclude downloads,
  preflight checks of manifest hashes, initial imports, backend setup, final
  shutdown and the separate pixel digests. Peak memory is the largest OS
  resident high-water mark across the two timed processes per method.
- Two repetitions describe this workload only. They cannot establish
  performance at other resolutions, in adaptive retries or with a model
  processor, segmentation, captioning or scoring.
