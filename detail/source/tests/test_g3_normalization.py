"""TEST_ONLY normalization contracts, independent of the export accumulator."""
import copy
import hashlib
import math
from pathlib import Path
import unittest

import numpy as np

from sim.g3_audit import IndependentStats, normalization_scale, verify_feature


def reference(rows):
    mean = np.mean(rows, axis=0)
    std = np.std(rows, axis=0)
    return dict(count=len(rows), mean=mean.tolist(), std=std.tolist(),
                constant=(std <= 1e-10).tolist(), processor_std=np.where(std <= 1e-10, 1., std).tolist())


class NormalizationTest(unittest.TestCase):
    def check_rows(self, values, rgb=False):
        acc = IndependentStats()
        key = "observation.images.inspect" if rgb else "action"
        identities = hashlib.sha256()
        for i, value in enumerate(values):
            acc.add(str(i), {key: value})
            identities.update(f"{i}\n".encode())
        rows = np.array(values, np.float64)
        if rgb:
            rows = rows.reshape(-1, 3) / 255
        feature = reference(rows)
        proof = dict(inputs_sha256=identities.hexdigest(), features={key: feature})
        acc.check(proof, "A", "pilot", "TEST_ONLY", Path(__file__))

    def test_vectors(self):
        x = np.array([0, 2**40, 1024., 1, 1e-10, 1e-8, 1], np.float32)
        self.check_rows([x])
        y = x.copy()
        y[2] = np.nextafter(x[2], np.float32(np.inf))
        y[3:] *= -1
        self.check_rows([x, y])
        self.check_rows([x, x])

    def test_rgb(self):
        image = np.full((256, 256, 3), 255, np.uint8)
        self.check_rows([image], rgb=True)
        image[5, 6, 1] -= 1
        self.check_rows([image], rgb=True)
        acc = IndependentStats()
        key = "observation.images.inspect"
        acc.add("one", {key: image})
        n, sums, squares, scale = acc.aggregate[key]
        repeats = 2**17
        acc.aggregate[key] = (n*repeats, [x*repeats for x in sums], [x*repeats for x in squares], scale)
        feature = reference(image.reshape(-1, 3).astype(float)/255)
        feature["count"] *= repeats
        acc.check(dict(inputs_sha256=acc.identities.hexdigest(), features={key: feature}),
                  "B", "pilot", "TEST_ONLY", Path(__file__))

    def test_threshold(self):
        for std, flag in [(0., True), (np.nextafter(1e-10, 0.).item(), True), (1e-10, True),
                          (np.nextafter(1e-10, 1.).item(), False), (1e-8, False), (1., False)]:
            self.assertEqual(normalization_scale(std), (flag, 1. if flag else std))
            feature = reference(np.array([[std], [-std]]))
            verify_feature(feature, 2, [0.], [std], "TEST_ONLY")
            feature["constant"][0] = not flag
            with self.assertRaises(ValueError):
                verify_feature(feature, 2, [0.], [std], "TEST_ONLY")
        for invalid in [-1., math.nan, math.inf, -math.inf]:
            with self.assertRaises(ValueError):
                normalization_scale(invalid)

    def test_small_divisor(self):
        for factor in [0, .5, 2]:
            feature = reference(np.array([[1e-8], [-1e-8]]))
            feature["std"][0] *= factor
            feature["processor_std"][0] *= factor
            with self.assertRaises(ValueError):
                verify_feature(feature, 2, [0.], [1e-8], "TEST_ONLY")

    def test_malformed(self):
        base = reference(np.array([[1., 0.], [-1., 0.]]))

        def rejects(key, value=None):
            bad = copy.deepcopy(base)
            if value is None:
                del bad[key]
            else:
                bad[key] = value
            with self.assertRaises(ValueError, msg=str(bad)):
                verify_feature(bad, 2, base["mean"], base["std"], "TEST_ONLY")

        for key in base:
            rejects(key)
            for bad in [True, 2., "2", -1] if key == "count" else [0., [], [0], [[0], [0]], [None, None]]:
                rejects(key, bad)
        for key in ["mean", "std", "processor_std"]:
            for bad in [math.inf, -math.inf, math.nan, "1", True, False, None]:
                rejects(key, [bad, base[key][1]])
        for bad in [[0, 1], [False, 1], [True, True], [False, False]]:
            rejects("constant", bad)
        for bad in [[1., 0.], [1., 1.00000001], [1.00000001, 1.]]:
            rejects("processor_std", bad)
        rejects("std", [1., -1e-12])
        rejects("std", [1., 1.01e-10])

    def test_empty_and_nonfinite(self):
        acc = IndependentStats()
        with self.assertRaises(ValueError):
            acc.check(dict(inputs_sha256=acc.identities.hexdigest(), features={}),
                      "A", "pilot", "TEST_ONLY", Path(__file__))
        for bad in [[], [np.inf], [np.nan]]:
            with self.assertRaises(ValueError):
                acc.add("invalid", {"action": np.array(bad, np.float32)})
