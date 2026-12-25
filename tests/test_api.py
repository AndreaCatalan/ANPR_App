import unittest
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from backend.api import app
from backend.models import Models


class ApiTests(unittest.TestCase):
    def setUp(self):
        fake = Models(object(), object(), object(), "cpu")
        self.enterContext(patch("backend.api.load_models", return_value=fake))
        self.process = self.enterContext(
            patch(
                "backend.api.process_image",
                return_value={"success": True, "detections": []},
            )
        )
        self.client = self.enterContext(TestClient(app))
        buf = BytesIO()
        Image.new("L", (32, 16)).save(buf, "PNG")
        self.file = ("test.png", buf.getvalue(), "image/png")

    def test_health(self):
        state = self.client.get("/health").json()
        self.assertTrue(state["vgg19_loaded"])
        self.assertFalse(state["trocr_loaded"])

    def test_rgb_and_ocr_options(self):
        response = self.client.post(
            "/detect?confidence=0.7&ocr_method=TROCR", files={"file": self.file}
        )
        self.assertEqual(response.status_code, 200)
        image, _, threshold, method = self.process.call_args.args
        self.assertEqual((image.mode, threshold, method), ("RGB", 0.7, "TROCR"))

    def test_bad_inputs(self):
        for file in [("x", b"bad", "image/jpeg"), ("x", b"bad", "text/plain")]:
            self.assertEqual(
                self.client.post("/detect", files={"file": file}).status_code, 400
            )
        self.process.assert_not_called()

    def test_query_validation(self):
        for path, key in [("/detect", "file"), ("/detect/batch", "files")]:
            for query in ("confidence=-1", "confidence=1.1", "ocr_method=bad"):
                self.assertEqual(
                    self.client.post(
                        path + "?" + query, files={key: self.file}
                    ).status_code,
                    422,
                )
        self.process.assert_not_called()

    def test_partial_batch(self):
        response = self.client.post(
            "/detect/batch",
            files=[("files", self.file), ("files", ("z", b"bad", "image/jpeg"))],
        )
        self.assertEqual(
            [item["success"] for item in response.json()["results"]], [True, False]
        )

    def test_batch_limit(self):
        self.assertEqual(
            self.client.post(
                "/detect/batch", files=[("files", self.file)] * 11
            ).status_code,
            400,
        )
        self.process.assert_not_called()

    def test_internal_error_is_private(self):
        self.process.side_effect = RuntimeError("secret path")
        with self.assertLogs("backend.api", level="ERROR"):
            result = self.client.post("/detect", files={"file": self.file})
        self.assertEqual(result.status_code, 500)
        self.assertNotIn("secret", result.text)
