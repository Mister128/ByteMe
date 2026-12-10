# tests/test_io.py
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ml_detect import detector


def make_img(h=120, w=160):
    img = np.full((h, w, 3), 60, np.uint8)
    cv2.rectangle(img, (20, 20), (60, 100), (0, 0, 200), -1)
    return img


class TestLoadImage(unittest.TestCase):
    def test_ndarray_passthrough(self):
        img = make_img()
        self.assertTrue(np.array_equal(detector.load_image(img), img))

    def test_grayscale_to_bgr(self):
        g = np.full((50, 80), 128, np.uint8)
        self.assertEqual(detector.load_image(g).shape, (50, 80, 3))

    def test_bytes(self):
        img = make_img()
        data = cv2.imencode(".jpg", img)[1].tobytes()
        self.assertEqual(detector.load_image(data).shape, img.shape)

    def test_path_with_cyrillic(self):
        img = make_img()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "Иван тест" / "кадр.jpg"
            p.parent.mkdir()
            cv2.imencode(".jpg", img)[1].tofile(str(p))
            self.assertEqual(detector.load_image(p).shape, img.shape)

    def test_bad_bytes_raises(self):
        with self.assertRaises(ValueError):
            detector.load_image(b"not an image")

    def test_bad_type_raises(self):
        with self.assertRaises(TypeError):
            detector.load_image(12345)


class TestToJpeg(unittest.TestCase):
    def test_jpeg_magic(self):
        self.assertTrue(detector.to_jpeg(make_img()).startswith(b"\xff\xd8"))

    def test_roundtrip_shape(self):
        img = make_img()
        back = cv2.imdecode(np.frombuffer(detector.to_jpeg(img), np.uint8),
                            cv2.IMREAD_COLOR)
        self.assertEqual(back.shape, img.shape)


class TestAnnotate(unittest.TestCase):
    def setUp(self):
        self.img = make_img()
        self.det = {"id": 1, "box": [10, 10, 50, 90], "conf": 0.9,
                    "cls": 0, "name": "автомобильный", "polygon": None}

    def test_shape_kept_pixels_changed(self):
        vis = detector.annotate(self.img, [self.det])
        self.assertEqual(vis.shape, self.img.shape)
        self.assertFalse(np.array_equal(vis, self.img))

    def test_input_not_mutated(self):
        before = self.img.copy()
        detector.annotate(self.img, [self.det])
        self.assertTrue(np.array_equal(self.img, before))

    def test_empty_detections(self):
        vis = detector.annotate(self.img, [])
        self.assertTrue(np.array_equal(vis, self.img))

    def test_polygon_branch(self):
        det = dict(self.det, polygon=[[10, 10], [50, 10], [50, 90], [10, 90]])
        vis = detector.annotate(self.img, [det])
        self.assertFalse(np.array_equal(vis, self.img))


if __name__ == "__main__":
    unittest.main()