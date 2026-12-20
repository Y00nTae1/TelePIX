"""Small TEST_ONLY checks for masking and raw/policy input separation."""
import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from sim.g3_dataset import b_sample, chunk_targets, state_vector
from sim.g3_raw import check_clock, open_image


class DatasetContracts(unittest.TestCase):
    def test_target_mask_stops_at_each_residual_length(self):
        actions = np.arange(30 * 7, dtype=np.float32).reshape(30, 7)
        for residual in (1, 4, 19, 20, 21):
            with self.subTest(residual=residual):
                result, mask = chunk_targets(actions, 2, residual)
                valid = min(20, residual)
                np.testing.assert_array_equal(result[:valid], actions[2:2 + valid])
                np.testing.assert_array_equal(result[valid:], np.repeat(actions[1 + valid:2 + valid], 20 - valid, axis=0))
                np.testing.assert_array_equal(mask, np.arange(20) >= valid)
        for invalid in (-1, 0, 31):
            with self.assertRaises(ValueError):
                chunk_targets(actions, 0, invalid)

    def test_gt_and_phase_do_not_change_state_but_command_changes_last_two(self):
        first = {"q": [0, .3, 1.65, 0, 1.19, 1.57], "gap": .085,
                 "pose": [0, 0, 0], "phase": "rotate", "path": "old", "class": 1}
        second = {**first, "pose": [9, 9, 9], "phase": "wrong", "path": "false", "class": 0}
        np.testing.assert_array_equal(state_vector(first, "A"), state_vector(second, "A"))
        a, b = state_vector(first, "C", 0), state_vector(second, "C", 1)
        np.testing.assert_array_equal(a[:7], b[:7])
        np.testing.assert_array_equal(a[7:], [1, 0])
        np.testing.assert_array_equal(b[7:], [0, 1])
        with self.assertRaises(ValueError):
            state_vector(first, "A", 0)

    def test_partial_b_masks_and_missing_corrupt_or_wrong_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "frames.zip"
            with ZipFile(archive, "x") as output:
                output.writestr("invalid.png", b"TEST_ONLY: invalid PNG")
            empty = {"slots": [None, None], "mask": [False, False], "attempt": "."}
            result, mask = b_sample(root, empty)
            self.assertFalse(result.any() or mask.any())
            contradicted = {**empty, "mask": [False, True]}
            with self.assertRaisesRegex(ValueError, "mask"):
                b_sample(root, contradicted)
            with ZipFile(archive) as zipped:
                with self.assertRaises(OSError):
                    open_image(zipped, "invalid.png")
                with self.assertRaises(KeyError):
                    open_image(zipped, "missing.png")

    def test_raw_time_or_action_id_shift_rejected(self):
        observation = {"frame_id": "x_00000", "step": 0, "sim_time": 0.,
                       "phase": "settle", "q": [0.] * 6, "velocity": [0.] * 6, "gap": .1,
                       "source": "LIVE", "policy_mode": "EXPERT"}
        final = {**observation, "frame_id": "x_00025", "step": 25, "sim_time": .05}
        meta = {"episode": "x", "status": "DONE", "ticks": 25}
        action = {"frame_id": "x_00000", "phase": "settle", "step": 0, "next_step": 25,
                  "action_id": "x_0", "action": [0.] * 7, "ctrl_before": [0.] * 7}
        transition = {"action_id": "x_0", "step": 25, "applied_steps": 25, "next_frame_id": "x_00025"}
        control = {"action_id": "x_0", "step": 25, "start_step": 0, "controls": [[0.] * 7] * 25}
        evaluation = {"ctrl_after": [0.] * 7}
        check_clock(meta, [observation, final], [action], [transition], [control], [evaluation])
        for key, value in (("step", 24), ("sim_time", .1), ("frame_id", "x_00000")):
            wrong = {**final, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_clock(meta, [observation, wrong], [action], [transition], [control], [evaluation])
        wrong_control = copy.deepcopy(control)
        wrong_control["controls"][15][1] = .05
        with self.assertRaises(AssertionError):
            check_clock(meta, [observation, final], [action], [transition], [wrong_control], [evaluation])


if __name__ == "__main__":
    unittest.main()
