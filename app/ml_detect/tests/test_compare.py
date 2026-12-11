# tests/test_compare.py
import json
import unittest
from unittest import mock

import cv2
import numpy as np

from ml_detect import comparator as C

IMG = np.full((480, 640, 3), 60, np.uint8)


def rect_poly(box):
    x1, y1, x2, y2 = box
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def obj(oid, box, mount="pole", k=None):
    o = {"id": oid, "box": list(box), "polygon": rect_poly(box), "mount": mount}
    if k is not None:
        o["k"] = k
    return o


def det(did, box):
    return {"id": did, "box": list(box), "conf": 0.9, "cls": 0,
            "name": "auto", "polygon": rect_poly(box)}


def ann(objects, ctype="static"):
    return {"camera_type": ctype, "objects": objects}


def run(objects, dets, ctype="static", ref=None, cur=None, **kw):
    with mock.patch.object(C, "detect", return_value=dets):
        return C.compare(IMG if ref is None else ref, ann(objects, ctype),
                         IMG if cur is None else cur, **kw)


class TestCompare(unittest.TestCase):
    def test_identical_ok(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [100, 100, 140, 220])])
        self.assertEqual(r["code"], "OK")
        self.assertEqual(r["objects"][0]["code"], "OK")
        self.assertIsNone(r["objects"][0]["subtype"])

    def test_moved_error(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [135, 100, 175, 220])])
        self.assertEqual(r["objects"][0]["subtype"], "MOVED")
        self.assertEqual(r["objects"][0]["code"], "ERROR")

    def test_susp_sway_warning(self):
        r = run([obj(1, [100, 100, 140, 220], "susp")], [det(1, [112, 100, 152, 220])])
        self.assertEqual(r["objects"][0]["subtype"], "WIND_SWAY")
        self.assertEqual(r["objects"][0]["code"], "WARNING")

    def test_susp_beyond_tol_error(self):
        r = run([obj(1, [100, 100, 140, 220], "susp")], [det(1, [124, 100, 164, 220])])
        self.assertEqual(r["objects"][0]["subtype"], "MOVED")
        self.assertEqual(r["objects"][0]["code"], "ERROR")

    def test_rotation_90(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [60, 140, 180, 180])])
        self.assertEqual(r["objects"][0]["subtype"], "ROTATION")

    def test_proportions_type_change(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [80, 100, 160, 220])])
        self.assertEqual(r["objects"][0]["subtype"], "TYPE_CHANGE")

    def test_shape_broken(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [110, 130, 130, 190])])
        self.assertEqual(r["objects"][0]["subtype"], "BROKEN")

    def test_not_found_error_with_reason(self):
        rng = np.random.default_rng(3)
        noise = cv2.cvtColor(rng.integers(0, 255, (480, 640), dtype=np.uint8),
                             cv2.COLOR_GRAY2BGR)
        r = run([obj(1, [100, 100, 140, 220])], [], cur=noise)
        o = r["objects"][0]
        self.assertEqual(o["subtype"], "NOT_FOUND")
        self.assertEqual(o["code"], "ERROR")
        self.assertTrue(o["reason"])

    def test_new_object(self):
        r = run([obj(1, [100, 100, 140, 220])],
                [det(1, [100, 100, 140, 220]), det(2, [400, 100, 440, 220])])
        self.assertEqual(r["objects"][1]["subtype"], "NEW_OBJECT")
        self.assertEqual(r["code"], "ERROR")

    def test_static_camera_shift_warning(self):
        objs = [obj(1, [100, 100, 140, 220]), obj(2, [300, 100, 340, 220])]
        dets = [det(1, [115, 110, 155, 230]), det(2, [315, 110, 355, 230])]
        r = run(objs, dets, "static")
        self.assertEqual(r["camera"]["subtype"], "CAMERA_SHIFT")
        self.assertEqual(r["camera"]["code"], "WARNING")
        self.assertEqual(r["camera"]["source"], "consensus")
        self.assertTrue(all(o["code"] == "OK" for o in r["objects"]))
        self.assertEqual(r["code"], "WARNING")

    def test_susp_camera_shift_ok(self):
        objs = [obj(1, [100, 100, 140, 220]), obj(2, [300, 100, 340, 220])]
        dets = [det(1, [115, 110, 155, 230]), det(2, [315, 110, 355, 230])]
        r = run(objs, dets, "suspended")
        self.assertEqual(r["camera"]["code"], "OK")
        self.assertEqual(r["code"], "OK")

    def test_single_object_background_shift(self):
        rng = np.random.default_rng(7)
        g = rng.integers(0, 255, (480, 640), dtype=np.uint8)
        ref = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        M = np.float32([[1, 0, 12], [0, 1, -8]])
        cur = cv2.warpAffine(ref, M, (640, 480), borderMode=cv2.BORDER_REPLICATE)
        # камера уехала на (12,-8), объект в кадре сместился вместе с ней
        r = run([obj(1, [300, 200, 340, 320])], [det(1, [312, 192, 352, 312])],
                "suspended", ref=ref, cur=cur)
        self.assertEqual(r["camera"]["source"], "background")
        self.assertAlmostEqual(r["camera"]["shift"][0], 12, delta=2)
        self.assertAlmostEqual(r["camera"]["shift"][1], -8, delta=2)
        self.assertEqual(r["objects"][0]["code"], "OK")

    def test_thresholds_override(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [110, 100, 150, 220])],
                thresholds={"shift_alert": 0.1})
        self.assertEqual(r["objects"][0]["subtype"], "MOVED")

    def test_registry_flip_not_found(self):
        old = C.CODES["NOT_FOUND"]["code"]
        C.CODES["NOT_FOUND"]["code"] = "WARNING"
        try:
            r = run([obj(1, [100, 100, 140, 220])], [])
            self.assertEqual(r["objects"][0]["code"], "WARNING")
        finally:
            C.CODES["NOT_FOUND"]["code"] = old

    def test_json_serializable(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [135, 100, 175, 220])])
        json.dumps(r, ensure_ascii=False)

    def test_empty_annotation(self):
        r = run([], [])
        self.assertEqual(r["code"], "OK")
        self.assertEqual(r["objects"], [])


class TestDraw(unittest.TestCase):
    def test_draw_changes_and_keeps_input(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [135, 100, 175, 220])])
        before = IMG.copy()
        vis = C.draw_result(IMG, r)
        self.assertEqual(vis.shape, IMG.shape)
        self.assertFalse(np.array_equal(vis, IMG))
        self.assertTrue(np.array_equal(IMG, before))


class TestIgnored(unittest.TestCase):
    def _run(self, objs, dets, ignored, ctype="static"):
        a = {"camera_type": ctype, "objects": objs,
             "ignored": [{"box": b} for b in ignored]}
        with mock.patch.object(C, "detect", return_value=dets):
            return C.compare(IMG, a, IMG)

    def test_phantom_suppressed(self):
        r = self._run([obj(1, [100, 100, 140, 220])],
                      [det(1, [100, 100, 140, 220]), det(2, [400, 100, 440, 220])],
                      [[400, 100, 440, 220]])
        self.assertEqual(r["code"], "OK")
        self.assertEqual(len(r["objects"]), 1)

    def test_phantom_near_real_does_not_steal(self):
        r = self._run([obj(1, [100, 100, 140, 220])],
                      [det(1, [100, 100, 140, 220]), det(2, [150, 100, 190, 220])],
                      [[150, 100, 190, 220]])
        self.assertEqual(r["objects"][0]["code"], "OK")
        self.assertEqual(len(r["objects"]), 1)

    def test_phantom_with_camera_shift(self):
        r = self._run(
            [obj(1, [100, 100, 140, 220]), obj(2, [250, 100, 290, 220])],
            [det(1, [118, 88, 158, 208]), det(2, [268, 88, 308, 208]),
             det(3, [418, 88, 458, 208])],
            [[400, 100, 440, 220]], ctype="suspended")
        self.assertEqual(r["code"], "OK")

    def test_real_new_object_still_flagged(self):
        r = self._run([obj(1, [100, 100, 140, 220])],
                      [det(1, [100, 100, 140, 220]), det(2, [600, 100, 640, 220])],
                      [[400, 100, 440, 220]])
        self.assertEqual(r["code"], "ERROR")
        self.assertEqual(r["objects"][1]["subtype"], "NEW_OBJECT")

class TestNewDefects(unittest.TestCase):
    def test_yaw_profile(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [110, 100, 130, 220])])
        self.assertEqual(r["objects"][0]["subtype"], "YAW")

    def test_door_open(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [88, 100, 140, 220])])
        self.assertEqual(r["objects"][0]["subtype"], "DOOR_OPEN")

    def test_replaced_same_shape(self):
        rng = np.random.default_rng(11)
        ref, cur = IMG.copy(), IMG.copy()
        ref[100:220, 100:140] = rng.integers(0, 255, (120, 40, 3), dtype=np.uint8)
        cur[100:220, 100:140] = rng.integers(0, 255, (120, 40, 3), dtype=np.uint8)
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [100, 100, 140, 220])],
                ref=ref, cur=cur)
        self.assertEqual(r["objects"][0]["subtype"], "REPLACED")

    def test_flat_crop_not_replaced(self):
        r = run([obj(1, [100, 100, 140, 220])], [det(1, [100, 100, 140, 220])])
        self.assertEqual(r["objects"][0]["code"], "OK")

if __name__ == "__main__":
    unittest.main()