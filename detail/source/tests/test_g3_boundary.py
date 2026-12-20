"""TEST_ONLY G3-R2 export/audit regressions, no MuJoCo or external data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sim.g3_audit import audit_assignments, expected_ids
from sim.g3_dataset import references
from sim.g3_raw import marker


class Boundary(unittest.TestCase):
    def test_early_late_and_float_cuts_fail_before_export_or_reload(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "raw" / "pilot" / "attempt"
            path.mkdir(parents=True)
            for name, data in [("command.jsonl", {"step": 125}), ("result.json", {"status": "DONE"}),
                               ("actions.jsonl", {"phase": "sort", "step": 125})]:
                (path / name).write_text(json.dumps(data))
            for cut in (100, 150, 125.0):
                (path / "COMMITTED.json").write_text(json.dumps({"summary": {"command_step": cut}}))
                for module, fn in [("sim.g3_dataset", references), ("sim.g3_audit", audit_assignments)]:
                    with self.subTest(cut=cut, module=module), patch(
                            module + ".load_placements", return_value=[{"id": "pilot"}]):
                        with self.assertRaisesRegex(ValueError, "command_step mismatch measured=125"):
                            fn(root, "pilot")

    def test_staging_marker_never_qualifies(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "staging" / "pilot" / "attempt"
            path.mkdir(parents=True)
            (path / "COMMITTED.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "staging"):
                marker(path)

    def test_first_eligible_group_representative(self):
        records = {i: (dict(id=i, split="pilot", group=i // 3), None, dict(eligible=i > 0))
                   for i in range(4)}
        self.assertEqual(expected_ids(records, "A", "pilot"), [1, 3])
        self.assertEqual(expected_ids(records, "B"), [1, 3])
        self.assertEqual(expected_ids(records, "C", "pilot"), [1, 2, 3])
