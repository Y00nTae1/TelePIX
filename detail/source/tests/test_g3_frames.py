"""TEST_ONLY isolated camera identity checks."""
from pathlib import Path
import unittest
from unittest.mock import patch

from sim.g3_audit import audit_frames
from sim.g3_raw import check_observation_files


class FrameIdentity(unittest.TestCase):
    def test_swapped_images_have_the_right_set_but_wrong_clock(self):
        meta = dict(case="pilot", attempt="sample", episode="a" * 32)
        path = Path("pilot/sample")
        for role in ("work", "inspect"):
            rows = []
            for tick in (0, 25):
                fid = f"{meta['episode']}_{tick:05d}"
                rows.append(dict(step=tick, sim_time=tick / 500, frame_id=fid,
                                 inspect=fid + "_inspect.png", work=fid + "_work.png"))
            with patch("sim.g3_audit.ledger", side_effect=lambda p, k: rows if k == "observations" else []):
                check_observation_files(meta, rows)
                self.assertEqual(len(audit_frames(path, {"id": "pilot"}, meta)), 4)
                rows[0][role], rows[1][role] = rows[1][role], rows[0][role]
                with self.assertRaisesRegex(ValueError, "raw frame " + role):
                    check_observation_files(meta, rows)
                with self.assertRaisesRegex(ValueError, "independent frame " + role):
                    audit_frames(path, {"id": "pilot"}, meta)
