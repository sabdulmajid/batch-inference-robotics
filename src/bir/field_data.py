"""Local inspection and explicit episode selection for standard LeRobot v3 files."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from .manifest import canonical_json, file_sha256


def _digest(root, paths):
    h = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.relative_to(root).as_posix()):
        h.update(f"{path.relative_to(root).as_posix()}\0{file_sha256(path)}\n".encode())
    return h.hexdigest()


def _metadata(root):
    files = sorted(root.glob("meta/episodes/chunk-*/file-*.parquet"))
    if not files:
        raise ValueError("Missing LeRobot episode metadata under meta/episodes")
    return files


def dataset_id(dataset: str | Path) -> str:
    """Hash the info and episode metadata only, independent of local path."""
    root = Path(dataset)
    return _digest(root, [root / "meta/info.json", *_metadata(root)])


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key}")
        result[key] = value
    return result


def _json(path):
    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return obj


def _rows(path, required, optional=()):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Install the field extra for LeRobot inspection") from exc

    with pq.ParquetFile(path) as source:
        names = source.schema_arrow.names
        missing = set(required) - set(names)
        if missing or len(names) != len(set(names)):
            raise ValueError(f"{path.name} has duplicate or missing columns {sorted(missing)}")
        columns = [*required, *(k for k in optional if k in names)]
        for batch in source.iter_batches(batch_size=2048, use_threads=False, columns=columns):
            yield from batch.to_pylist()


def _int(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {name}, expected an integer >= {minimum}")
    return value


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _vector(value, width, name):
    if not isinstance(value, list) or len(value) != width or not all(map(_finite, value)):
        raise ValueError(f"Invalid {name}, expected {width} finite numbers")
    return value


def _stats_count(value, name):
    if value is None:
        return None
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return _int(value, name)


def _motion(episode, low, high, width):
    low = _vector(low, width, "action minima")
    high = _vector(high, width, "action maxima")
    span = [b - a for a, b in zip(low, high)]
    if any(v < 0 or not _finite(v) for v in span):
        raise ValueError(f"Invalid action extrema in episode {episode['episode_index']}")
    episode["action_range"] = span
    episode["constant_action_channels"] = [i for i, v in enumerate(span) if v == 0]


def _dimensions(features, key):
    shape = features.get(key, {}).get("shape")
    if not isinstance(shape, list) or len(shape) != 1:
        raise ValueError(f"Expected a one-dimensional {key} feature")
    return _int(shape[0], f"{key} width", 1)


def _check_splits(splits, count):
    if splits is None:
        return False
    if not isinstance(splits, dict) or not splits:
        raise ValueError("Invalid episode splits")
    ranges = []
    for spec in splits.values():
        if not isinstance(spec, str) or not re.fullmatch(r"\d+:\d+", spec):
            raise ValueError("Expected start:stop episode split ranges")
        start, end = map(int, spec.split(":"))
        if not start < end <= count:
            raise ValueError("Out-of-bounds episode split")
        ranges.append((start, end))
    last = 0
    for start, end in sorted(ranges):
        if start != last:
            raise ValueError("Episode splits overlap or have gaps")
        last = end
    if last != count:
        raise ValueError("Episode splits omit final episodes")
    return True


def _episodes(paths, cameras, fps, width):
    required = ["episode_index", "tasks", "length", "dataset_from_index", "dataset_to_index",
                "data/chunk_index", "data/file_index"]
    for camera in cameras:
        required.extend(f"videos/{camera}/{k}" for k in
                        ("chunk_index", "file_index", "from_timestamp", "to_timestamp"))
    optional = ("policy_type", "stats/action/count", "stats/observation.state/count",
                "stats/action/min", "stats/action/max")
    episodes, files, video_ends = [], defaultdict(list), {}
    offset = 0
    for path in paths:
        for row in _rows(path, required, optional):
            i = _int(row["episode_index"], "episode_index")
            length = _int(row["length"], "length", 1)
            if (i != len(episodes) or _int(row["dataset_from_index"], "start") != offset
                    or _int(row["dataset_to_index"], "stop") != offset + length):
                raise ValueError(f"Episode {i} has inconsistent ID, row bounds or length")
            tasks = row["tasks"]
            if (not isinstance(tasks, list) or not tasks
                    or any(not isinstance(t, str) or not t.strip() for t in tasks)
                    or len(set(tasks)) != len(tasks)):
                raise ValueError(f"Invalid tasks for episode {i}")
            policy = row.get("policy_type")
            if policy is not None and not isinstance(policy, str):
                raise ValueError(f"Invalid policy_type for episode {i}")
            duration = length / fps
            for camera in cameras:
                prefix = f"videos/{camera}/"
                key = (camera, _int(row[prefix + "chunk_index"], "video chunk"),
                       _int(row[prefix + "file_index"], "video file"))
                start, end = row[prefix + "from_timestamp"], row[prefix + "to_timestamp"]
                if (not _finite(start) or not _finite(end) or start < 0 or end <= start
                        or start < video_ends.get(key, 0) - 1e-6
                        or abs(end - start - duration) > min(0.001, 0.25 / fps)):
                    raise ValueError(f"Invalid {camera} clock at episode {i}")
                video_ends[key] = end
            ac = _stats_count(row.get("stats/action/count"), "action count")
            sc = _stats_count(row.get("stats/observation.state/count"), "state count")
            mismatch = any(c is not None and c != length for c in (ac, sc))
            ep = dict(episode_index=i, tasks=tasks, length=length, duration_s=duration,
                      policy_type=policy, action_stats_count=ac, state_stats_count=sc,
                      stats_count_mismatch=mismatch, action_range=None,
                      constant_action_channels=None, static_steps=None, longest_hold=None)
            if ac == length and not mismatch and row.get("stats/action/min") is not None:
                _motion(ep, row["stats/action/min"], row.get("stats/action/max"), width)
            chunk = _int(row["data/chunk_index"], "data chunk")
            file = _int(row["data/file_index"], "data file")
            files[f"data/chunk-{chunk:03d}/file-{file:03d}.parquet"].append((offset, ep))
            episodes.append(ep)
            offset += length
    return episodes, files, offset


def _task_table(path, count):
    names = {}
    for row in _rows(path, ("task_index",), ("task", "__index_level_0__")):
        i = _int(row["task_index"], "task_index")
        text = row.get("task", row.get("__index_level_0__"))
        if i in names or i >= count or not isinstance(text, str) or not text.strip():
            raise ValueError("Invalid task dictionary")
        names[i] = text
    if len(set(names.values())) != count:
        raise ValueError("Incomplete task dictionary")
    return names


def _verify_file(path, group, fps, width, state_width, task_names):
    columns = ("index", "episode_index", "frame_index", "timestamp", "action", "task_index")
    rows = _rows(path, (*columns, "observation.state") if state_width else columns)
    for offset, ep in group:
        i = ep["episode_index"]
        previous, repeated, seen = None, 0, set()
        start, longest = 0, 1
        for frame in range(ep["length"]):
            row = next(rows, None)
            if row is None or any(_int(row[k], k) != expected for k, expected in
                                  (("index", offset + frame), ("episode_index", i),
                                   ("frame_index", frame))):
                raise ValueError(f"Missing or misplaced row in episode {i} at frame {frame}")
            t = row["timestamp"]
            if not _finite(t) or abs(t - frame / fps) > min(0.001, 0.25 / fps):
                raise ValueError(f"Invalid timestamp in episode {i} at frame {frame}")
            task = task_names.get(_int(row["task_index"], "task_index"))
            if task not in ep["tasks"]:
                raise ValueError(f"Wrong task in episode {i} at frame {frame}")
            seen.add(task)
            if state_width:
                _vector(row["observation.state"], state_width, f"state at row {offset + frame}")
            action = _vector(row["action"], width, f"action at row {offset + frame}")
            if previous is None:
                low, high = action.copy(), action.copy()
            elif action == previous:
                repeated += 1
                if frame + 1 - start > longest:
                    longest = frame + 1 - start
                    ep["longest_hold"] = dict(start_frame=start, stop_frame=frame + 1)
            else:
                start = frame
                for j, value in enumerate(action):
                    low[j] = min(low[j], value)
                    high[j] = max(high[j], value)
            previous = action
        if seen != set(ep["tasks"]):
            raise ValueError(f"Missing task in episode {i}")
        ep["static_steps"] = repeated
        _motion(ep, low, high, width)
    if next(rows, None) is not None:
        raise ValueError(f"Extra data rows in {path.name}")


def _data_paths(root, files):
    paths = sorted(root.glob("data/chunk-*/file-*.parquet"))
    if {p.relative_to(root).as_posix() for p in paths} != set(files):
        raise ValueError("Full row verification requires exactly the declared data shards")
    return paths


def inspect_dataset(dataset: str | Path, *, verify_rows: bool = False) -> dict:
    root = Path(dataset).expanduser()
    identity = dataset_id(root)
    info = _json(root / "meta/info.json")
    if info.get("codebase_version") != "v3.0":
        raise ValueError("Expected LeRobot v3.0")
    template = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    if info.get("data_path", template) != template:
        raise ValueError("Expected standard LeRobot v3.0 data_path")
    fps, features = info.get("fps"), info.get("features")
    if not _finite(fps) or fps <= 0:
        raise ValueError("Invalid fps")
    if not isinstance(features, dict) or any(not isinstance(f, dict) for f in features.values()):
        raise ValueError("Invalid features")
    width = _dimensions(features, "action")
    state_width = _dimensions(features, "observation.state") if "observation.state" in features else 0
    cameras = sorted(k for k, spec in features.items() if spec.get("dtype") == "video")
    for camera in cameras:
        video_info = features[camera].get("info", {})
        if not isinstance(video_info, dict) or video_info.get("video.fps", fps) != fps:
            raise ValueError(f"Conflicting fps for {camera}")
    episodes, files, frames = _episodes(_metadata(root), cameras, fps, width)
    tasks = {t for ep in episodes for t in ep["tasks"]}
    if (_int(info.get("total_episodes"), "total_episodes", 1) != len(episodes)
            or _int(info.get("total_frames"), "total_frames", 1) != frames
            or _int(info.get("total_tasks"), "total_tasks", 1) != len(tasks)):
        raise ValueError("Episode, frame or task total disagrees with info.json")
    split_verified = _check_splits(info.get("splits"), len(episodes))
    rows_id = None
    if verify_rows:
        paths = _data_paths(root, files)
        task_path = root / "meta/tasks.parquet"
        rows_id = _digest(root, [task_path, *paths])
        names = _task_table(task_path, len(tasks))
        if set(names.values()) != tasks:
            raise ValueError("Task dictionary disagrees with episode metadata")
        for path in paths:
            _verify_file(path, files[path.relative_to(root).as_posix()], fps, width, state_width, names)
        if rows_id != _digest(root, [task_path, *_data_paths(root, files)]):
            raise ValueError("Data changed during row verification")
    if dataset_id(root) != identity:
        raise ValueError("Dataset metadata changed during inspection")
    return dict(schema="bir.inspection.v1", dataset_id=identity, fps=fps,
                episode_count=len(episodes), frame_count=frames, task_count=len(tasks),
                action_dim=width, camera_keys=cameras, split_verified=split_verified,
                verified_rows=frames if verify_rows else 0, rows_id=rows_id,
                stats_count_mismatches=sum(ep["stats_count_mismatch"] for ep in episodes),
                episodes=episodes)


def _destination(dataset, path):
    dest = Path(path).expanduser()
    if dest.resolve().is_relative_to(Path(dataset).expanduser().resolve()):
        raise ValueError("Select an output outside the source dataset")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Output already exists: {dest}")
    return dest


def _write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as temp:
        temp.write(canonical_json(document) + "\n")
        temp.flush()
        os.link(temp.name, path)  # Publish only a complete file, without replacing another output.


def curate(dataset: str | Path, selection_path: str | Path, output: str | Path) -> dict:
    output = _destination(dataset, output)
    selection = _json(Path(selection_path).expanduser())
    rows_id = selection.get("rows_id")
    if (set(selection) - {"rows_id"} != {"schema", "dataset_id", "episodes"}
            or selection["schema"] != "bir.selection.v1"):
        raise ValueError("Wrong selection format")
    if rows_id is not None and (not isinstance(rows_id, str)
                                or not re.fullmatch("[a-f0-9]{64}", rows_id)):
        raise ValueError("Invalid selection rows_id")
    report = inspect_dataset(dataset, verify_rows=rows_id is not None)
    if selection["dataset_id"] != report["dataset_id"]:
        raise ValueError("Wrong selection format or dataset identity")
    if rows_id != report["rows_id"]:
        raise ValueError("Selection rows_id does not match the verified task and data shards")
    rows = selection["episodes"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected one or more explicit episode decisions")
    seen, counts = set(), {"keep": 0, "exclude": 0, "review": 0}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"episode_index", "decision", "reason"}:
            raise ValueError("Invalid selection row")
        i = _int(row["episode_index"], "episode_index")
        if i >= report["episode_count"] or i in seen:
            raise ValueError(f"Unknown or duplicate episode {i}")
        if (not isinstance(row["decision"], str) or row["decision"] not in counts
                or not isinstance(row["reason"], str) or not row["reason"].strip()):
            raise ValueError(f"Episode {i} requires a valid decision and reason")
        seen.add(i)
        counts[row["decision"]] += 1
    rows.sort(key=lambda r: r["episode_index"])
    keep = [r["episode_index"] for r in rows if r["decision"] == "keep"]
    summary = dict(dataset_id=report["dataset_id"], rows_id=rows_id,
                   verified_rows=report["verified_rows"], episode_count=report["episode_count"],
                   unmentioned_count=report["episode_count"] - len(rows), counts=counts)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "selection.json"
    _write(path, dict(schema="bir.curated.v1", **summary, keep_indices=keep, episodes=rows))
    return dict(**summary, output=str(path))


def _inspect_command(args):
    path = _destination(args.dataset, args.output) if args.output is not None else None
    report = inspect_dataset(args.dataset, verify_rows=args.verify_rows)
    if path is not None:
        _write(path, report)
    return {k: v for k, v in report.items() if k != "episodes"}


def register(subparsers):
    inspect = subparsers.add_parser("dataset-inspect", help="Check local LeRobot v3 metadata or rows")
    inspect.add_argument("--dataset", required=True, type=Path)
    inspect.add_argument("--output", type=Path, help="New inspection JSON file outside the dataset")
    inspect.add_argument("--verify-rows", action="store_true", help="Check all state and action rows")
    inspect.set_defaults(field_handler=_inspect_command)
    select = subparsers.add_parser("curate", help="Select explicit LeRobot episode indices")
    select.add_argument("--dataset", required=True, type=Path)
    select.add_argument("--selection", required=True, type=Path)
    select.add_argument("--output", required=True, type=Path, help="New directory outside the dataset")
    select.set_defaults(field_handler=lambda args: curate(args.dataset, args.selection, args.output))
