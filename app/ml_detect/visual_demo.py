"""Искусственные артефакты на реальном кадре: проверка кодов сравнения.

Вход:  ml_detect/test_images/solo (эталон = первый кадр или --image)
Выход: ml_detect/out/artifacts_imitation

Запуск из папки app:
  py -m ml_detect.visual_demo
  py -m ml_detect.visual_demo --image путь_к_эталону.jpg --mount susp
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .detector import detect_reference, load_image, to_jpeg, MODEL_PATH
from .comparator import compare, draw_result

HERE = Path(__file__).resolve().parent
SOLO_IN = HERE / "test_images" / "solo"
OUT = HERE / "out" / "artifacts_imitation"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def save(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_jpeg(img))


def show(title, result):
    cam = result["camera"]
    print(f"\n=== {title}: общий код {result['code']}, "
          f"камера {cam['code']} {cam['subtype'] or ''} ===")
    for o in result["objects"]:
        print(f"  #{o['id']} {o['code']:8s} {o['subtype'] or '-':12s} {o['reason']}")


def run_scenes(ref_path, out, conf, imgsz, mount="pole"):
    ref = load_image(ref_path)
    H, W = ref.shape[:2]
    _, dets = detect_reference(ref, model_path=MODEL_PATH, conf=conf, imgsz=imgsz)
    if not dets:
        print("На эталоне нет детекций. --conf 0.1 --imgsz 1536")
        return

    def make_ann(ctype, mnt):
        return {"camera_type": ctype,
                "objects": [{"id": d["id"], "box": d["box"],
                             "polygon": d["polygon"], "mount": mnt} for d in dets]}

    ann = make_ann("static", mount)
    ann_susp = make_ann("suspended", "susp")

    def run(name, cur, expected, camera_type=None, annotation=None):
        a = annotation or ann
        res = compare(ref, a, cur, model_path=MODEL_PATH, conf=conf,
                      imgsz=imgsz, camera_type=camera_type)
        save(out / f"compare_{name}.jpg", draw_result(cur, res, a))
        (out / f"compare_{name}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        show(f"{name} (ожидаем {expected})", res)

    save(out / "compare_00_reference.jpg",
         draw_result(ref, compare(ref, ann, ref.copy(), model_path=MODEL_PATH,
                                  conf=conf, imgsz=imgsz), ann))

    run("01_identical", ref.copy(), "OK")

    M = np.float32([[1, 0, 18], [0, 1, -12]])
    shifted = cv2.warpAffine(ref, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    run("02_camera_shift_static", shifted, "WARNING CAMERA_SHIFT", "static")
    run("03_camera_shift_susp", shifted, "OK", "suspended", ann_susp)

    cars = [d for d in dets if "car" in d["name"]]
    tgt = max(cars or dets,
              key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
    x1, y1, x2, y2 = tgt["box"]
    w, h = x2 - x1, y2 - y1
    crop = ref[y1:y2, x1:x2].copy()
    ring = ref[max(0, y1 - 8):min(H, y2 + 8), max(0, x1 - 8):min(W, x2 + 8)]
    color = np.median(ring.reshape(-1, 3), axis=0).astype(np.uint8)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

    def erase(img):
        img[y1:y2, x1:x2] = color

    def paste_center(img, patch):
        ph, pw = patch.shape[:2]
        ny, nx = cy - ph // 2, cx - pw // 2
        ay, ax = max(0, ny), max(0, nx)
        by, bx = min(H, ny + ph), min(W, nx + pw)
        img[ay:by, ax:bx] = patch[ay - ny:by - ny, ax - nx:bx - nx]

    side = int(math.hypot(w, h)) + 8
    canvas = np.full((side, side, 3), color, np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = crop
    Mr = cv2.getRotationMatrix2D((side / 2, side / 2), 25, 1.0)
    rot25 = cv2.warpAffine(canvas, Mr, (side, side),
                           borderMode=cv2.BORDER_CONSTANT, borderValue=color.tolist())
    cur = ref.copy(); erase(cur); paste_center(cur, rot25)
    run("04_tilt", cur, "ERROR TILT")

    cur = ref.copy(); erase(cur)
    paste_center(cur, cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE))
    run("05_rotation", cur, "ERROR ROTATION")

    cur = ref.copy(); erase(cur)
    run("06_removed", cur, "ERROR NOT_FOUND")

    if x2 + 40 + w < W:
        cur = ref.copy()
        cur[y1:y2, x2 + 40:x2 + 40 + w] = crop
        run("07_new_object", cur, "ERROR NEW_OBJECT")
    else:
        print("\n(для new_object не нашлось места справа, пропущено)")

    dx_sway, dx_out = int(0.4 * w), int(0.8 * w)
    if x2 + dx_out < W:
        cur = ref.copy(); erase(cur)
        cur[y1:y2, x1 + dx_sway:x2 + dx_sway] = crop
        run("08_susp_sway", cur, "WARNING WIND_SWAY", "suspended", ann_susp)
        cur = ref.copy(); erase(cur)
        cur[y1:y2, x1 + dx_out:x2 + dx_out] = crop
        run("09_susp_out_of_tol", cur, "ERROR MOVED", "suspended", ann_susp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="эталон, по умолчанию первый кадр из test_images/solo")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--mount", default="pole", choices=["pole", "susp"])
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    ref_path = Path(a.image) if a.image else None
    if ref_path is None:
        imgs = sorted(p for p in SOLO_IN.iterdir()
                      if p.suffix.lower() in IMG_EXT) if SOLO_IN.is_dir() else []
        if not imgs:
            raise SystemExit(f"Нет картинок в {SOLO_IN}. Положите кадр или укажите --image")
        ref_path = imgs[0]
    print("Эталон:", ref_path)
    run_scenes(ref_path, Path(a.out), a.conf, a.imgsz, a.mount)
    print(f"\nВсе файлы: {a.out}")


if __name__ == "__main__":
    main()