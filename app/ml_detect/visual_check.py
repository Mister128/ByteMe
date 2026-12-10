"""Визуальная проверка на реальных картинках, без искусственных изменений.

Запуск из папки app:
  py -m ml_detect.visual_check
      solo: test_images/solo -> out/solo (детекция)
      пары: test_images/pairs -> out/pairs (сравнение)
  py -m ml_detect.visual_check --image файл_или_папка [...]
  py -m ml_detect.visual_check --ref эталон.jpg --cur кадр.jpg [--mount susp]
"""
import argparse
import json
from pathlib import Path

from .detector import detect_reference, load_image, to_jpeg, MODEL_PATH
from .comparator import compare, draw_result

HERE = Path(__file__).resolve().parent
SOLO_IN = HERE / "test_images" / "solo"
PAIRS_IN = HERE / "test_images" / "pairs"
SOLO_OUT = HERE / "out" / "solo"
PAIRS_OUT = HERE / "out" / "pairs"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(paths):
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
        elif p.suffix.lower() in IMG_EXT:
            out.append(p)
        else:
            print("Пропущено (не картинка):", p)
    return out


def find_pairs(root):
    pairs = []
    if not root.is_dir():
        return pairs
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        imgs = sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
        ref = next((f for f in imgs if f.stem.lower().startswith("ref")), None)
        cur = next((f for f in imgs if f.stem.lower().startswith("cur")), None)
        if ref and cur:
            pairs.append((d.name, ref, cur))
        elif len(imgs) == 2:
            print(f"{d.name}: нет ref/cur, беру по алфавиту: {imgs[0].name} = эталон")
            pairs.append((d.name, imgs[0], imgs[1]))
        else:
            print(f"{d.name}: пропущено, нужно ref.* и cur.*, найдено {len(imgs)}")
    return pairs


def save(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_jpeg(img))
    print("Сохранено:", path)


def check_single(paths, out, conf, imgsz):
    for p in paths:
        vis, dets = detect_reference(p, model_path=MODEL_PATH, conf=conf, imgsz=imgsz)
        save(out / f"detect_{p.stem}.jpg", vis)
        print(f"{p.name}: найдено {len(dets)}")
        for d in dets:
            print(f"  #{d['id']} {d['name']} conf={d['conf']} box={d['box']}")


def check_pair(ref_path, cur_path, out, conf, imgsz, camera_type,
               mount="pole", name="pair"):
    vis, dets = detect_reference(ref_path, model_path=MODEL_PATH, conf=conf, imgsz=imgsz)
    if not dets:
        print(f"[{name}] на эталоне нет светофоров. --conf 0.1 --imgsz 1536")
        return
    save(out / f"{name}_0_reference.jpg", vis)
    ann = {"camera_type": camera_type,
           "objects": [{"id": d["id"], "box": d["box"],
                        "polygon": d["polygon"], "mount": mount} for d in dets]}
    result = compare(ref_path, ann, cur_path, model_path=MODEL_PATH,
                     conf=conf, imgsz=imgsz, camera_type=camera_type)
    save(out / f"{name}_1_result.jpg", draw_result(load_image(cur_path), result, ann))
    (out / f"{name}_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    cam = result["camera"]
    print(f"\n[{name}] общий код {result['code']}, камера {cam['code']} "
          f"{cam['subtype'] or ''} shift={cam['shift']} source={cam['source']}")
    for o in result["objects"]:
        m = o.get("metrics") or {}
        nums = (f"disp={m.get('disp')} angle={m.get('angle')} iou={m.get('iou_centered')}"
                if m else "")
        tag = o["id"] if o["id"] is not None else "+"
        print(f"  #{tag} {o['code']:8s} {o['subtype'] or '-':12s} {o['reason']} {nums}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="+", help="файлы или папки: только детекция")
    ap.add_argument("--ref")
    ap.add_argument("--cur")
    ap.add_argument("--camera-type", default="static", choices=["static", "suspended"])
    ap.add_argument("--mount", default="pole", choices=["pole", "susp"])
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--solo-out", default=str(SOLO_OUT))
    ap.add_argument("--pairs-out", default=str(PAIRS_OUT))
    a = ap.parse_args()

    if a.ref and a.cur:
        check_pair(Path(a.ref), Path(a.cur), Path(a.pairs_out), a.conf, a.imgsz,
                   a.camera_type, a.mount, name=Path(a.cur).stem)
        return
    if a.image:
        images = collect_images(a.image)
        if not images:
            raise SystemExit("Картинок не найдено")
        print(f"Картинок: {len(images)}")
        check_single(images, Path(a.solo_out), a.conf, a.imgsz)
        return

    done = False
    solo = collect_images([SOLO_IN]) if SOLO_IN.is_dir() else []
    if solo:
        print(f"SOLO: {len(solo)} картинок из {SOLO_IN}")
        check_single(solo, Path(a.solo_out), a.conf, a.imgsz)
        done = True
    pairs = find_pairs(PAIRS_IN)
    if pairs:
        print(f"\nPAIRS: {len(pairs)} пар из {PAIRS_IN}")
        for name, ref, cur in pairs:
            check_pair(ref, cur, Path(a.pairs_out), a.conf, a.imgsz,
                       a.camera_type, a.mount, name=name)
        done = True
    if not done:
        raise SystemExit(f"Нет входных данных. Положите картинки в {SOLO_IN} "
                         f"или пары (подпапки с ref/cur) в {PAIRS_IN}")


if __name__ == "__main__":
    main()