# tests/test_model.py
import importlib.util
import json
import os
import unittest
from pathlib import Path

import numpy as np

from ml_detect import detector

MODULE_DIR = Path(__file__).resolve().parent.parent
MODEL = Path(os.environ.get("TL_MODEL", str(MODULE_DIR / "model" / "best_segment.pt")))
SAMPLE = Path(os.environ.get("TL_TEST_IMAGE", str(MODULE_DIR / "test_images" / "sample (1).jpg")))
HAS_MODEL = MODEL.exists()
HAS_ULTRA = importlib.util.find_spec("ultralytics") is not None


def make_test_img():
    if SAMPLE.exists():
        return detector.load_image(SAMPLE)
    return np.full((720, 1280, 3), 40, np.uint8)  # пустой кадр: проверяем структуру


@unittest.skipUnless(HAS_MODEL and HAS_ULTRA, "нужны best_segment.pt и ultralytics")
class TestDetect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = make_test_img()
        cls.dets = detector.detect(cls.img, model_path=MODEL)

    def test_structure(self):
        h, w = self.img.shape[:2]
        self.assertIsInstance(self.dets, list)
        for d in self.dets:
            self.assertEqual(set(d), {"id", "box", "conf", "cls", "name", "polygon"})
            x1, y1, x2, y2 = d["box"]
            self.assertTrue(0 <= x1 < x2 <= w)
            self.assertTrue(0 <= y1 < y2 <= h)
            self.assertTrue(0.0 <= d["conf"] <= 1.0)

    def test_ids_sequential_and_sorted(self):
        self.assertEqual([d["id"] for d in self.dets],
                         list(range(1, len(self.dets) + 1)))
        xs = [d["box"][0] for d in self.dets]
        self.assertEqual(xs, sorted(xs))

    def test_json_serializable(self):
        json.dumps(self.dets, ensure_ascii=False)  # polygon должен быть list, не ndarray

    def test_detect_reference_tuple(self):
        vis, dets = detector.detect_reference(self.img, model_path=MODEL)
        self.assertEqual(vis.shape, self.img.shape)
        self.assertEqual(len(dets), len(self.dets))

    def test_model_cached(self):
        detector.detect(self.img, model_path=MODEL)
        self.assertIsNotNone(detector._model)

    @unittest.skipUnless(SAMPLE.exists(), "положите реальный кадр в tests/sample (1).jpg")
    def test_finds_objects_on_real_frame(self):
        self.assertGreaterEqual(len(self.dets), 1,
                                "на реальном кадре модель не нашла ни одного светофора")


if __name__ == "__main__":
    unittest.main()