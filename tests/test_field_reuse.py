"""Only repeats from earlier requests can count as cross-request reuse."""
import unittest

from scripts.field_reuse import overlap


class ReuseTests(unittest.TestCase):
    def test_padding_and_same_request_repetition(self):
        block = [(1, "a"), (1, "a")]
        stats = overlap([[block, block], [block]])
        self.assertEqual(stats["frames"], 6)
        self.assertEqual(stats["repeated_indices"], 2)
        self.assertEqual(stats["repeated_frames"], 2)
        self.assertEqual(stats["repeated_pairs"], 1)
        self.assertEqual(stats["repeated_blocks"], 1)
        self.assertEqual(overlap([[block]])["repeated_pairs"], 0)

    def test_source_index_and_rgb_identity_can_differ(self):
        stats = overlap([[[(1, "a"), (2, "b")]], [[(1, "resized"), (3, "a")]]])
        self.assertEqual(stats["repeated_indices"], 1)
        self.assertEqual(stats["repeated_frames"], 1)
        self.assertEqual(stats["repeated_pairs"], 0)

    def test_pair_order_and_block_boundaries(self):
        a, b, c, d = enumerate("abcd")
        stats = overlap([[[a, b], [c, d]], [[b, c, d, c]], [[c, d, a, b]]])
        self.assertEqual(stats["repeated_frames"], 8)
        self.assertEqual(stats["repeated_pairs"], 2)
        self.assertEqual(stats["repeated_blocks"], 0)
        with self.assertRaisesRegex(ValueError, "two-frame"):
            overlap([[[a], [b]]])
        with self.assertRaisesRegex(ValueError, "Missing"):
            overlap([[]])
