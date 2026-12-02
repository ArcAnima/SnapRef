"""Mix: which blocks and which batch rows read a picture, and with what bias (mix_rules.py, no torch)."""
import math
import unittest

from test_model_reload import load_snapref

rules = load_snapref()._mix_rules


class FirstBlockTests(unittest.TestCase):
    def test_a_style_picture_is_read_from_block_10_of_28(self):
        self.assertEqual(rules.first_block("style", 28), 10)

    def test_a_style_picture_keeps_its_depth_on_a_40_block_model(self):
        self.assertEqual(rules.first_block("style", 40), 14)

    def test_character_pictures_are_read_in_every_block(self):
        for mode in ("char", "cs"):
            self.assertEqual(rules.first_block(mode, 28), 0)


class RoleTests(unittest.TestCase):
    def test_without_roles_the_first_picture_is_the_character_and_the_others_the_style(self):
        self.assertEqual(rules.parse_roles("", 4), ["char", "style", "style", "style"])
        self.assertEqual(rules.parse_roles(None, 2), ["char", "style"])

    def test_roles_are_read_per_slot(self):
        self.assertEqual(rules.parse_roles("style,cs,char", 4), ["style", "cs", "char", "style"])
        self.assertEqual(rules.parse_roles(" char , style ", 2), ["char", "style"])

    def test_an_unknown_entry_falls_back_to_the_slot_default(self):
        # a workflow saved before Mix carries the upload widget's value ("image") where the roles now sit
        self.assertEqual(rules.parse_roles("image", 3), ["char", "style", "style"])
        self.assertEqual(rules.parse_roles("style,,pose", 3), ["style", "style", "style"])


class PictureTests(unittest.TestCase):
    def test_a_picture_with_strength_zero_is_left_out(self):
        self.assertEqual(rules.pictures([("a", "char", 1.0), ("b", "style", 0.0)]), [("a", "char", 1.0)])

    def test_an_unknown_mode_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "mode"):
            rules.pictures([("a", "pose", 1.0)])

    def test_more_than_eight_pictures_is_an_error(self):
        self.assertEqual(len(rules.pictures([(str(i), "style", 1.0) for i in range(8)])), 8)
        with self.assertRaisesRegex(ValueError, "at most 8"):
            rules.pictures([(str(i), "style", 1.0) for i in range(9)])


class RowClassTests(unittest.TestCase):
    def test_positive_rows_read_every_picture_and_negative_rows_none(self):
        self.assertEqual(rules.row_classes([1.0, 1.0], [0, 1], 1), [([0], [(0, 0.0), (1, 0.0)]), ([1], [])])

    def test_the_bias_of_a_picture_is_the_log_of_its_strength(self):
        (rows, groups), _ = rules.row_classes([2.0, 0.85], [0, 1], 1)
        self.assertEqual(rows, [0])
        self.assertAlmostEqual(groups[0][1], math.log(2.0))
        self.assertAlmostEqual(groups[1][1], math.log(0.85))

    def test_below_fidelity_one_the_negative_rows_read_the_pictures_weaker(self):
        pos, neg = rules.row_classes([1.0, 0.5], [0, 1], 1, negative=0.25)
        self.assertEqual(pos[0], [0])
        self.assertEqual(neg[0], [1])
        self.assertAlmostEqual(neg[1][0][1], math.log(0.25))
        self.assertAlmostEqual(neg[1][1][1], math.log(0.5) + math.log(0.25))

    def test_rows_that_read_the_same_form_one_class(self):
        self.assertEqual(rules.row_classes([1.0], [0, 1], 2, negative=1.0), [([0, 1, 2, 3], [(0, 0.0)])])

    def test_rows_follow_the_order_of_the_cond_flags(self):
        self.assertEqual(rules.row_classes([1.0], [1, 0], 2), [([2, 3], [(0, 0.0)]), ([0, 1], [])])

    def test_a_call_without_a_positive_row_reads_nothing(self):
        self.assertEqual(rules.row_classes([1.0], [1], 1), [([0], [])])

    def test_a_call_marked_reference_free_reads_nothing(self):
        self.assertEqual(rules.row_classes([1.0], [0, 1], 1, off=True), [([0, 1], [])])


if __name__ == "__main__":
    unittest.main()
