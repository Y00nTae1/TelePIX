"""TEST_ONLY checks for the isolated Pilot reproducibility boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim.g3_record import reproduction_scope
from sim.g3_split import make_plan


class PilotReproductionContract(unittest.TestCase):
    def test_cannot_switch_modes_or_extend_the_subset(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "isolated"
            make_plan(Path("configs/g3.json"), root)
            selected = (2, 4)
            self.assertEqual(reproduction_scope(root, "pilot-first", True, selected, initialize=True), {2, 4})
            self.assertEqual(reproduction_scope(root, "pilot-paired", True, selected), {2, 4})
            with self.assertRaisesRegex(ValueError, "scope changed"):
                reproduction_scope(root, "pilot-paired", True, (2, 4, 7))
            with self.assertRaisesRegex(ValueError, "Pilot blocks only"):
                reproduction_scope(root, "initial50", True, selected)
            with self.assertRaisesRegex(ValueError, "distinct"):
                reproduction_scope(root, "initial50", False, ())

    def test_reproduction_rejects_existing_collection_root(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "existing"
            make_plan(Path("configs/g3.json"), root)
            (root / "raw").mkdir()
            with self.assertRaisesRegex(ValueError, "fresh prepared root"):
                reproduction_scope(root, "pilot-first", True, (), initialize=True)
            self.assertFalse((root / "pilot-reproduction.json").exists())


if __name__ == "__main__":
    unittest.main()
