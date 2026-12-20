"""Negative controls for the G3 split using no independent Test execution."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim.g3_split import load_placements, make_plan, read_json, validate_executable, validate_rows


class SplitContract(unittest.TestCase):
    def test_reproducible_allocation_and_closed_execution(self):
        config = Path("configs/g3.json")
        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / name for name in ("first", "second"))
            make_plan(config, first)
            make_plan(config, second)
            self.assertEqual(read_json(first / "plan-hashes.json"), read_json(second / "plan-hashes.json"))
            self.assertEqual(len(load_placements(first, "pilot")), 20)
            self.assertEqual(len(load_placements(first, "development")), 250)
            for block in ("test", "test-reserved", "extended", "all"):
                with self.subTest(block=block), self.assertRaises(ValueError):
                    load_placements(first, block)

            rows = read_json(first / "placements.json") + read_json(first / "test-reservation.json")
            with self.assertRaisesRegex(ValueError, "development"):
                validate_executable(rows[-1])
            spec = read_json(first / "config.json")
            summary = validate_rows(rows, spec)
            self.assertEqual(summary["unique_placements"], 360)
            self.assertEqual(summary["cross_split_duplicates"], 0)
            for key, value in (("x_mm", 651), ("x_mm", float("nan")), ("seed", 340000),
                               ("group", "invalid"), ("goal", True), ("split", "test")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    modified = copy.deepcopy(rows)
                    modified[0][key] = value
                    validate_rows(modified, spec)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                validate_rows(rows + rows[:1], spec)

            with (first / "placements.json").open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                load_placements(first, "pilot")


if __name__ == "__main__":
    unittest.main()
