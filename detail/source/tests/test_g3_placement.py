"""TEST_ONLY threshold checks for the recorded Expert placement contract."""
import math
import unittest

from sim.g3_placement import compare, valid


class Placement(unittest.TestCase):
    def test_exact_boundaries(self):
        good = dict(floor=True, max_xy=.04, bottom=.009, top=.05,
                    opening=.05, linear=0., angular=0.)
        self.assertTrue(valid(good, [0., 0.]))
        self.assertFalse(valid(dict(good, floor=False), [0., 0.]))
        for field, limit, direction in (("max_xy", .10, -1), ("top", .09, -1),
                                        ("linear", .01, -1), ("angular", .1, -1),
                                        ("opening", .045, 1)):
            with self.subTest(field=field):
                self.assertFalse(valid({**good, field: limit}, [0., 0.]))
                inside = math.nextafter(limit, direction)
                self.assertTrue(valid({**good, field: inside}, [0., 0.]))
        self.assertFalse(valid(dict(good, bottom=math.nextafter(.009, 0)), [0., 0.]))
        for side in (0, 1):
            support = [0., 0.]
            support[side] = math.nextafter(0., 1)
            self.assertFalse(valid(good, support))

    def test_strict_counter_and_boolean_types(self):
        for actual, expected in [(True, 1), (250., 250), (1, True), (False, 0), (math.nan, .01)]:
            with self.assertRaises(ValueError):
                compare("TEST_ONLY", "field", actual, expected)
