"""Run with .venv/bin/python -m unittest discover -s tests in a desktop session."""

import base64
import io
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from license_plate_app import PlateApp


class DesktopTest(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        engine = Mock()
        with patch("license_plate_app.load_engine", return_value=engine):
            self.app = PlateApp(self.root)
            self.addCleanup(self.app.close)
            self.app.job.result(timeout=3)
            self.root.after(150, self.root.quit)
            self.root.mainloop()
        self.root.geometry("860x580")
        self.root.update()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "sample.png"
        image = Image.new("RGB", (160, 80), "white")
        image.save(path)
        self.app.set_files([path, path])
        data = io.BytesIO()
        image.save(data, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
        self.plate = dict(plate_text="ABC1234", ocr_method="VGG19", is_readable=True, num_characters=7,
                          confidence=.9, ocr_confidence=.8, plate_image=uri,
                          bbox=dict(x1=10, y1=10, x2=50, y2=30),
                          character_details=[dict(character=c, image=uri, confidence=.8)
                                             for c in "ABC1234"])

    def test_review_and_change_image(self):
        self.app.show_results([self.plate, self.plate])
        self.app.select_plate(1)
        self.assertEqual(self.app.rows.current(), 1)
        self.root.update_idletasks()
        panel = self.app.details
        self.assertEqual(len(panel.images), 8)
        self.assertLessEqual(panel.bbox("all")[3], panel.winfo_height()+1)
        self.app.select_image(1)
        self.assertFalse(self.app.plates)
        self.assertTrue(self.app.copy.instate(["disabled"]))
        self.assertFalse(panel.images)

    def test_ignore_results_for_previous_image(self):
        self.app.engine.process_image.return_value = {"detections": [self.plate]}
        self.app.detect()
        self.app.select_image(1)
        self.app.job.result(timeout=3)
        self.root.after(150, self.root.quit)
        self.root.mainloop()
        self.assertFalse(self.app.plates)
        self.assertIsNone(self.app.job)
        self.assertTrue(self.app.enabled)
