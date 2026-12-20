"""Network-free checks for RoboArena pair selection, outcomes and privacy."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import field_arena as arena


def source(a="red", b="blue", preference="A", ratings=(0.5, 0.25)):
    return {
        "language_instruction": "private instruction",
        "longform_feedback": "private feedback",
        "evaluator_name": "private name",
        "evaluation_location": "private location",
        "preference": preference,
        "policies": {
            k: dict(policy_name=name, binary_success=int(value == 1),
                    partial_success=value, debug="private")
            for k, name, value in zip("AB", (a, b), ratings)
        },
    }


def cleaned(data, sid="id"):
    return arena.clean_pair(dict(status="paired", session_id=sid), data, {"red", "blue"})


class ArenaTests(unittest.TestCase):
    def test_matchup_reversals_ties_and_no_private_metadata(self):
        report = arena.summarize([
            cleaned(source()),
            cleaned(source("blue", "red", "B", (1, 0.5)), "id2"),
            cleaned(source(preference="Tie", ratings=(1, 1)), "id3"),
            cleaned(source(preference="B", ratings=(0, 0)), "id4"),
        ])
        self.assertNotIn("private", json.dumps(report))
        self.assertEqual(report["binary_counts"], dict(neither=2, one=1, both=1))
        self.assertEqual(report["binary_tied_decisive"], 2)
        self.assertEqual(report["partial_vs_preference"],
                         dict(agree=1, conflict=1, tied_scores=1, tied_preference=1))
        self.assertEqual(report["comparisons"], [
            dict(policy_a="blue", policy_b="red", a_wins=1, b_wins=2, ties=1, sessions=4)
        ])
        self.assertEqual(report["policies"][0], dict(policy="blue", attempts=4, wins=1,
                         losses=2, ties=1, successes=2, mean_partial=0.5625))

    def test_invalid_record_is_not_a_loss(self):
        for bad in (source(a="other"), source(b="red"), source(preference="none"),
                    source(ratings=(float("nan"), 1)), source(ratings=(-0.1, 0)),
                    source(ratings=(True, 0))):
            with self.assertRaises(ValueError):
                cleaned(bad)
        data = source()
        data["policies"]["B"]["binary_success"] = 2
        with self.assertRaises(ValueError):
            cleaned(data)

    def test_strict_selection(self):
        skip = dict(status="skip_non_pair")
        data = source()
        with self.assertRaises(ValueError):
            arena.clean_pair(skip, data, set())
        data["policies"]["C"] = {}
        self.assertIsNone(arena.clean_pair(skip, data, set()))
        with self.assertRaises(ValueError):
            cleaned(data)

    def test_unchanged_frozen_prefix(self):
        plan = arena.read_plan()
        ids = [row["session_id"] for row in plan["prefix"]]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertFalse(set(plan["excluded_prior"]).intersection(ids))
        self.assertEqual(plan["attempts"], 30)
        self.assertEqual(sum(row["status"] == "paired" for row in plan["prefix"]), 15)
        self.assertEqual(plan["prefix"][-1]["status"], "paired")

    def test_public_report_recomputes_with_no_feedback(self):
        path = arena.ROOT / "reports/field-arena.json"
        report = json.loads(path.read_bytes())
        self.assertEqual(report["manifest_sha256"], arena.PLAN_SHA256)
        selected = [x["session_id"] for x in arena.read_plan()["prefix"]
                    if x["status"] == "paired"]
        self.assertEqual([row["session_id"] for row in report["rows"]], selected)
        for row in report["rows"]:
            self.assertEqual(set(row), {"session_id", "preference", "A", "B"})
            for key in ("A", "B"):
                self.assertEqual(set(row[key]), {"policy", "binary", "partial"})
        for key, value in arena.summarize(report["rows"]).items():
            self.assertEqual(report[key], value)

    def test_missing_and_mismatched_metadata(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            args = (cache, "https://example.org", "row.yaml", sha256(b"ok").hexdigest())
            with self.assertRaises(FileNotFoundError):
                arena.load_metadata(*args, False)
            with patch.object(arena.subprocess, "run") as run:
                run.return_value.stdout = b"bad"
                with self.assertRaises(ValueError):
                    arena.load_metadata(*args, True)
                self.assertFalse((cache / "row.yaml").exists())
                run.return_value.stdout = b"ok"
                self.assertEqual(arena.load_metadata(*args, True), "ok")
            (cache / "row.yaml").write_bytes(b"edited")
            with self.assertRaises(ValueError):
                arena.load_metadata(*args, False)
