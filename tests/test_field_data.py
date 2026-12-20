"""Small local fixtures for LeRobot clock, identity and selection failures."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from bir import field_data
from bir.field_data import curate, dataset_id, inspect_dataset, register


def write_table(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), path)


class FieldDataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / "snapshot"
        self.selection = root / "decisions.json"
        self.output = root / "output"
        self.metadata = self.source / "meta/episodes/chunk-000/file-000.parquet"
        self.info_file = self.source / "meta/info.json"
        self.shard = self.source / "data/chunk-000/file-000.parquet"
        self.info = dict(codebase_version="v3.0", fps=10, total_episodes=2, total_frames=4,
                         total_tasks=2, splits={"train": "0:1", "test": "1:2"},
                         features={"action": {"shape": [2]}, "observation.state": {"shape": [1]},
                                   "left": {"dtype": "video"}})
        self.meta = [{
            "episode_index": i, "tasks": [task], "length": 2,
            "dataset_from_index": 2 * i, "dataset_to_index": 2 * i + 2,
            "data/chunk_index": 0, "data/file_index": 0,
            "videos/left/chunk_index": 0, "videos/left/file_index": 0,
            "videos/left/from_timestamp": 0.5 * i, "videos/left/to_timestamp": 0.5 * i + 0.2,
            "stats/action/count": [2 + i], "stats/observation.state/count": [2 + i],
            "stats/action/min": [1.0, 2.0], "stats/action/max": [1.0, 2.0],
        } for i, task in enumerate(("push", "lift"))]
        self.rows = [{
            "episode_index": i // 2, "index": i, "frame_index": i % 2, "timestamp": 0.1 * (i % 2),
            "task_index": i // 2, "observation.state": [float(i)],
            "action": [1.0, 3.0 if i == 3 else 2.0],
        } for i in range(4)]
        write_table(self.metadata, self.meta)
        self.info_file.write_text(json.dumps(self.info))
        write_table(self.source / "meta/tasks.parquet", [
            {"task_index": i, "__index_level_0__": ep["tasks"][0]} for i, ep in enumerate(self.meta)
        ])
        write_table(self.shard, self.rows)
        self.choice = {"episode_index": 1, "decision": "keep", "reason": "Checked action rows"}
        self.decisions = {"schema": "bir.selection.v1", "dataset_id": dataset_id(self.source),
                          "episodes": [self.choice]}

    def cli(self, *cmd):
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers())
        args = parser.parse_args([str(v) for v in cmd])
        return args.field_handler(args)

    def test_metadata_only_identifies_stale_statistics_without_using_them(self):
        self.shard.unlink()
        out = self.output / "report.json"
        summary = self.cli("dataset-inspect", "--dataset", self.source, "--output", out)
        self.assertNotIn("episodes", summary)
        report = json.loads(out.read_text())
        self.assertEqual(summary["verified_rows"], 0)
        self.assertTrue(summary["split_verified"])
        self.assertEqual(report["stats_count_mismatches"], 1)
        first, second = report["episodes"]
        self.assertEqual(first["constant_action_channels"], [0, 1])
        self.assertIsNone(first["static_steps"])
        self.assertIsNone(second["action_range"])
        self.assertEqual(second["action_stats_count"], 3)
        with self.assertRaises(FileExistsError):
            self.cli("dataset-inspect", "--dataset", self.source, "--output", out)
        with self.assertRaisesRegex(ValueError, "data shards"):
            inspect_dataset(self.source, verify_rows=True)

    def test_verify_recomputes_motion_and_does_not_bridge_episodes(self):
        report = inspect_dataset(self.source, verify_rows=True)
        first, second = report["episodes"]
        self.assertEqual(report["verified_rows"], 4)
        self.assertEqual(first["static_steps"], 1)
        self.assertEqual(first["longest_hold"], dict(start_frame=0, stop_frame=2))
        self.assertEqual(second["static_steps"], 0)
        self.assertIsNone(second["longest_hold"])
        self.assertEqual(second["action_range"], [0, 1])
        self.assertEqual(second["constant_action_channels"], [0])
        self.assertTrue(second["stats_count_mismatch"])
        self.rows[3]["action"][1] += 1
        write_table(self.shard, self.rows)
        newer = inspect_dataset(self.source, verify_rows=True)
        self.assertNotEqual(report["rows_id"], newer["rows_id"])
        self.assertEqual(report["dataset_id"], newer["dataset_id"])

    def test_episode_metadata_rejects_overlap_bad_lengths_and_tasks(self):
        for key, value in (("videos/left/from_timestamp", 0.1), ("videos/left/to_timestamp", 0.69),
                           ("episode_index", 0), ("dataset_from_index", 1), ("length", 4),
                           ("tasks", [""]), ("tasks", ["push"])):
            with self.subTest(key=key, value=value):
                write_table(self.metadata, [self.meta[0], {**self.meta[1], key: value}])
                with self.assertRaises(ValueError):
                    inspect_dataset(self.source)

    def test_info_rejects_partial_splits_or_wrong_totals(self):
        for key, value in (("splits", {"train": "0:1"}), ("splits", []), ("total_frames", 3),
                           ("total_tasks", 1), ("fps", -10), ("codebase_version", "v2.1")):
            self.info_file.write_text(json.dumps({**self.info, key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                inspect_dataset(self.source)

    def test_bad_data_rows_and_shards(self):
        for key, value in (("timestamp", 0.2), ("task_index", 0), ("frame_index", 3),
                           ("index", 2), ("episode_index", 0), ("action", [0.0]),
                           ("action", [float("nan"), 1.0]), ("observation.state", [float("inf")])):
            write_table(self.shard, [*self.rows[:3], {**self.rows[3], key: value}])
            with self.subTest(key=key), self.assertRaises(ValueError):
                inspect_dataset(self.source, verify_rows=True)
        for rows in [self.rows[:-1], self.rows + self.rows]:
            write_table(self.shard, rows)
            with self.assertRaises(ValueError):
                inspect_dataset(self.source, verify_rows=True)

    def test_curate_subset_keeps_source_indices_and_refuses_overwrite(self):
        identity = hashlib.sha256()
        for p in (self.metadata, self.info_file):
            identity.update((p.relative_to(self.source).as_posix() + "\0" +
                             hashlib.sha256(p.read_bytes()).hexdigest() + "\n").encode())
        self.selection.write_text(json.dumps(self.decisions))
        result = self.cli("curate", "--dataset", self.source, "--selection", self.selection,
                          "--output", self.output)
        self.assertEqual(result["unmentioned_count"], 1)
        exported = json.loads((self.output / "selection.json").read_text())
        self.assertEqual(exported["keep_indices"], [1])
        self.assertEqual(exported["episodes"], [self.choice])
        self.assertEqual(exported["dataset_id"], identity.hexdigest())
        self.assertIsNone(exported["rows_id"])
        self.assertEqual(exported["verified_rows"], 0)
        self.assertEqual(dataset_id(self.source), identity.hexdigest())
        with self.assertRaises(FileExistsError):
            curate(self.source, self.selection, self.output)
        with self.assertRaisesRegex(ValueError, "outside"):
            curate(self.source, self.selection, self.source / "output")

    def test_review_and_exclude_never_enter_keep(self):
        self.decisions["rows_id"] = None
        self.decisions["episodes"] = [dict(self.choice, episode_index=i, decision=decision)
                                      for i, decision in [(1, "review"), (0, "exclude")]]
        self.selection.write_text(json.dumps(self.decisions))
        curate(self.source, self.selection, self.output)
        exported = json.loads((self.output / "selection.json").read_text())
        self.assertEqual(exported["keep_indices"], [])
        self.assertEqual([ep["decision"] for ep in exported["episodes"]], ["exclude", "review"])

    def test_curation_with_row_identity_detects_changed_actions(self):
        identity = inspect_dataset(self.source, verify_rows=True)["rows_id"]
        self.decisions["rows_id"] = identity
        self.selection.write_text(json.dumps(self.decisions))
        curate(self.source, self.selection, self.output)
        result = json.loads((self.output / "selection.json").read_text())
        self.assertEqual(result["rows_id"], identity)
        self.assertEqual(result["verified_rows"], 4)
        self.rows[2]["action"][0] = -5.0
        write_table(self.shard, self.rows)
        with self.assertRaisesRegex(ValueError, "rows_id"):
            curate(self.source, self.selection, self.output.with_name("stale"))

    def test_mid_scan_data_change_fails(self):
        verify = field_data._verify_file

        def change_after_read(*args):
            verify(*args)
            self.rows[0]["action"][0] = 7.0
            write_table(self.shard, self.rows)

        with patch.object(field_data, "_verify_file", change_after_read):
            with self.assertRaisesRegex(ValueError, "changed during"):
                inspect_dataset(self.source, verify_rows=True)

    def test_invalid_selection_never_publishes(self):
        for decisions in [[], [self.choice, self.choice], [dict(self.choice, episode_index=True)],
                          [dict(self.choice, episode_index=2)], [dict(self.choice, decision="ignore")],
                          [dict(self.choice, reason=" ")]]:
            self.selection.write_text(json.dumps(dict(self.decisions, episodes=decisions)))
            with self.assertRaises(ValueError):
                curate(self.source, self.selection, self.output)
        self.selection.write_text('{"episodes":[],"episodes":[]}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            curate(self.source, self.selection, self.output)
        self.selection.write_text(json.dumps(self.decisions))
        self.info_file.write_text(json.dumps(self.info, indent=2))
        with self.assertRaisesRegex(ValueError, "dataset identity"):
            curate(self.source, self.selection, self.output)
        self.assertFalse(self.output.exists())
