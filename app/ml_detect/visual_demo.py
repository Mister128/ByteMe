# visual_demo.py
# Визуальная проверка: детекция на всех картинках + коды на синтетических сценах.
import argparse
from pathlib import Path

import cv2
import numpy as np

from .detector import detect_reference, load_image, to_jpeg, MODEL_PATH
from .comparator import compare, draw_result

HERE = Path(__file__).resolve().parent


def save(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_jpeg(img))


def show(title, result):
    cam = result["camera"]
    print(f"\n=== {title}: общий код {result['code']}, "
          f"камера {cam['code']} {cam['subtype'] or ''} ===")
    for o in result["objects"]:
        print(f"  #{o['id']} {o['code']:8s} {o['subtype'] or '-':12s} {o['reason']}")


def part_detect(images, out, conf, imgsz):
    print("ЧАСТЬ 1. Детекция светофоров (detect_reference)")
    for p in images:
        vis, dets = detect_reference(p, model_path=MODEL_PATH, conf=conf, imgsz=imgsz)
        name = out / f"detect_{p.stem}.jpg"
        save(name, vis)
        print(f"  {p.name}: найдено {len(dets)} -> {name.name}")
        for d in dets:
            print(f"    #{d['id']} {d['name']} conf={d['conf']} box={d['box']}")


def part_compare(ref_path, out, conf, imgsz):
    print("\nЧАСТЬ 2. Коды сравнения (compare + draw_result)")
    ref = load_image(ref_path)
    H, W = ref.shape[:2]
    _, dets = detect_reference(ref, model_path=MODEL_PATH, conf=conf, imgsz=imgsz)
    if not dets:
        print("  На эталоне нет детекций, сравнение пропущено. "
              "Попробуйте --conf 0.1 --imgsz 1536")
        return
    ann = {"camera_type": "static",
           "objects": [{"id": d["id"], "box": d["box"],
                        "polygon": d["polygon"], "mount": "pole"} for d in dets]}
    save(out / "compare_00_reference.jpg",
         draw_result(ref, compare(ref, ann, ref.copy(), model_path=MODEL_PATH,
                                  conf=conf, imgsz=imgsz)))

    def run(name, cur, expected, camera_type=None):
        res = compare(ref, ann, cur, model_path=MODEL_PATH, conf=conf,
                      imgsz=imgsz, camera_type=camera_type)
        save(out / f"compare_{name}.jpg", draw_result(cur, res))
        show(f"{name} (ожидаем {expected})", res)

    # 1. идентичный кадр
    run("01_identical", ref.copy(), "OK")

    # 2. сдвиг всей камеры на (25, -15)
    M = np.float32([[1, 0, 25], [0, 1, -15]])
    shifted = cv2.warpAffine(ref, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    run("02_camera_shift_static", shifted, "WARNING CAMERA_SHIFT", "static")
    run("03_camera_shift_susp", shifted, "OK, сдвиг компенсирован", "suspended")

    x1, y1, x2, y2 = dets[0]["box"]
    w, h = x2 - x1, y2 - y1
    crop = ref[y1:y2, x1:x2].copy()

    # 3. наклон первой головки на 25 градусов
    cur = ref.copy()
    Mr = cv2.getRotationMatrix2D((w / 2, h / 2), 25, 1.0)
    cur[y1:y2, x1:x2] = cv2.warpAffine(crop, Mr, (w, h),
                                       borderMode=cv2.BORDER_REPLICATE)
    run("04_tilt", cur, "ERROR TILT")

    # 4. разворот на 90 градусов
    cur = ref.copy()
    rot = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    cur[y1:y2, x1:x2] = cv2.resize(rot, (w, h))
    run("05_rotation", cur, "ERROR ROTATION")

    # 5. демонтаж: закрашиваем головку цветом фона
    cur = ref.copy()
    ring = ref[max(0, y1 - 8):min(H, y2 + 8), max(0, x1 - 8):min(W, x2 + 8)]
    color = np.median(ring.reshape(-1, 3), axis=0).astype(np.uint8)
    cur[y1:y2, x1:x2] = np.full_like(crop, color)
    run("06_removed", cur, "ERROR NOT_FOUND")

    # 6. новый объект: копия головки рядом
    cur = ref.copy()
    nx1 = x1 + 3 * w + 40
    if nx1 + w < W:
        cur[y1:y2, nx1:nx1 + w] = crop
        run("07_new_object", cur, "ERROR NEW_OBJECT")
    else:
        print("\n  (для new_object не нашлось места справа, пропущено)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(HERE / "test_images" / "sample.jpg"),
                    help="эталон для части 2")
    ap.add_argument("--out", default=str(HERE / "out" / "demo"))
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    out = Path(a.out)
    images = sorted(p for p in (HERE / "test_images").iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    part_detect(images, out, a.conf, a.imgsz)
    part_compare(Path(a.image), out, a.conf, a.imgsz)
    print(f"\nВсе картинки: {out}")


if __name__ == "__main__":
    main()