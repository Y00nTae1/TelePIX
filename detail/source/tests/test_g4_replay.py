"""TEST_ONLY regression for the error renderer."""
import unittest
from pathlib import Path
import tempfile
from importlib.util import find_spec
from unittest.mock import patch

from PIL import Image, ImageFont


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "ML environment only")
@unittest.skipUnless(Path("C:/Windows/Fonts/malgun.ttf").is_file(), "Windows Malgun Gothic required")
class ErrorTests(unittest.TestCase):
    def test_korean_path(self):
        from tools.replay_g4 import error_lines, render
        font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 18)
        self.assertNotEqual(bytes(font.getmask("태")), bytes(font.getmask("원")))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as context:
                (Path(tmp) / ("미확정 파일" * 17 + ".json")).read_bytes()
            reason = str(context.exception)
            lines = error_lines(reason, font, 984)
            self.assertEqual("".join(lines), reason)
            self.assertGreater(len(lines), 1)
            for line in lines:
                self.assertLessEqual(font.getbbox(line)[2], 984)
            row = dict(decision_id="N/A", condition="--", mask=[False, False],
                       status="ERROR", reason=reason*14)
            png = Path(tmp) / "error.png"
            render(png, row, None, None)
            with Image.open(png) as image:
                self.assertGreater(image.height, 650)
            original = ImageFont.truetype

            def unavailable(name, *args, **kwargs):
                if name == "C:/Windows/Fonts/malgun.ttf":
                    raise OSError("font unavailable")
                return original(name, *args, **kwargs)

            with patch("tools.replay_g4.ImageFont.truetype", side_effect=unavailable):
                with self.assertRaises(RuntimeError) as error:
                    render(Path(tmp) / "missing.png", row, None, None)
                self.assertIn(reason, str(error.exception))
                self.assertIn("font unavailable", str(error.exception))
