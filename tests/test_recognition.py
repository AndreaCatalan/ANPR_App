import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend.models import Models
from backend.pipeline import read_plate


class RecognitionTests(unittest.TestCase):
    def recognize(self, count, legacy):
        crop = np.zeros((20, 10, 3), dtype=np.uint8)
        with (
            patch("backend.pipeline.LEGACY", legacy),
            patch(
                "backend.pipeline.segment_characters",
                return_value=[(crop, (1, 2, 3, 4))] * count,
            ),
            patch("backend.pipeline.recognize_character", return_value=("A", 0.85)),
        ):
            return read_plate(
                Image.new("RGB", (100, 40)), Models(None, None, None, "cpu")
            )

    def test_final_short_read(self):
        result = self.recognize(3, False)
        self.assertEqual(result["plate_text"], "AAA")
        self.assertEqual(result["ocr_confidence"], 0)
        self.assertFalse(result["is_readable"])

    def test_legacy_short_read(self):
        self.assertEqual(self.recognize(3, True)["ocr_confidence"], 0.85)

    def test_four_characters(self):
        self.assertTrue(self.recognize(4, False)["is_readable"])

    def test_blank(self):
        self.assertEqual(self.recognize(0, False)["plate_text"], "UNREADABLE")
