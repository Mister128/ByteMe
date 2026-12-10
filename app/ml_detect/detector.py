"""Функции детекции светофорных объектов для сервера.

Публичный API:
    load_image(source)              -> BGR ndarray (bytes / путь / ndarray / PIL)
    to_jpeg(img, quality=90)        -> bytes
    detect(image, ...)              -> list[Detection], JSON-разметка кандидатов
    annotate(image, detections)     -> BGR ndarray, картинка с разметкой
    detect_reference(image, ...)    -> (annotated, detections), оба выхода сразу

Модуль ничего не печатает и не пишет файлы. Ошибки входа: TypeError/ValueError.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict, Union

import cv2
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from PIL import Image

# ---- Типы данных модуля ----
BGRImage: TypeAlias = NDArray[np.uint8]          # картинка HxWx3, порядок BGR
Box: TypeAlias = list[int]                       # [x1, y1, x2, y2] в пикселях
Polygon: TypeAlias = list[list[int]]             # [[x, y], ...] контур маски
ImageSource: TypeAlias = Union[
    bytes, bytearray, memoryview, str, Path, NDArray[Any], "Image.Image"
]


class Detection(TypedDict):
    """Один найденный светофор. Готов к json.dumps."""
    id: int                    # номер слева направо, совпадает с #n на картинке
    box: Box
    conf: float                # уверенность модели, 0..1
    cls: int                   # номер класса
    name: str                  # имя класса из модели
    polygon: Polygon | None    # None, если модель без сегментации


MODEL_PATH: str = str(Path(__file__).resolve().parent / "model" / "best_segment.pt")

_model = None
_model_loaded_from: str | None = None
_lock = threading.Lock()         # ultralytics не потокобезопасен, Django с потоками

CLASS_TAG: dict[str, str] = {
    "пешеходный": "ped", "автомобильный": "auto",
    "pedestrian": "ped", "vehicle": "auto", "traffic light": "TL",
    "traffic_light_pedestrian": "ped", "traffic_light_car": "auto",
}
PALETTE: list[tuple[int, int, int]] = [
    (255, 123, 61), (60, 220, 140), (32, 176, 255), (216, 77, 255)
]  # BGR


def load_image(source: ImageSource) -> BGRImage:
    """Декодирует вход в BGR ndarray. Кириллица в пути допустима."""
    if isinstance(source, np.ndarray):
        return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR) if source.ndim == 2 else source
    if isinstance(source, (bytes, bytearray, memoryview)):
        img = cv2.imdecode(np.frombuffer(bytes(source), np.uint8), cv2.IMREAD_COLOR)
    elif isinstance(source, (str, Path)):
        img = cv2.imdecode(np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_COLOR)
    elif hasattr(source, "convert"):  # PIL
        img = cv2.cvtColor(np.asarray(source.convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        raise TypeError("Ожидается путь, bytes, ndarray или PIL")
    if img is None:
        raise ValueError("Не удалось декодировать изображение")
    return img


def to_jpeg(img: BGRImage, quality: int = 90) -> bytes:
    """BGR ndarray -> JPEG-байты для HttpResponse."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def detect(image: ImageSource, model_path: str | Path = MODEL_PATH,
           conf: float = 0.20, imgsz: int = 1280) -> list[Detection]:
    """Находит светофоры, возвращает список кандидатов, готовый к json.dumps.

    Нумерация слева направо, id совпадает с номером на картинке из annotate.
    """
    img = load_image(image)
    h, w = img.shape[:2]
    with _lock:
        global _model, _model_loaded_from
        if _model is None or _model_loaded_from != str(model_path):
            from ultralytics import YOLO   # ленивый импорт: юнит-тесты живут без torch
            _model = YOLO(str(model_path))
            _model_loaded_from = str(model_path)
        names = _model.names
        # COCO-модель: только класс traffic light. Кастомная best_segment: все классы.
        tl_ids = [i for i, n in names.items() if "traffic" in str(n).lower()]
        r = _model.predict(img, conf=conf, imgsz=imgsz,
                           classes=tl_ids or None, verbose=False)[0]

    polys = r.masks.xy if r.masks is not None else []
    dets = []
    for i, b in enumerate(r.boxes):
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        cls = int(b.cls[0])
        poly = np.asarray(polys[i], np.int32) if i < len(polys) and len(polys[i]) else None
        dets.append({"box": [x1, y1, x2, y2],
                     "conf": round(float(b.conf[0]), 3),
                     "cls": cls, "name": str(names.get(cls, cls)),
                     "polygon": poly.tolist() if poly is not None else None})
    dets.sort(key=lambda d: (d["box"][0], d["box"][1]))
    for n, d in enumerate(dets, 1):
        d["id"] = n
    return dets


def annotate(image: ImageSource, detections: list[Detection]) -> BGRImage:
    """Рисует маски, рамки и номера поверх картинки. Вход не мутирует."""
    img = load_image(image)
    h, w = img.shape[:2]
    vis = img.copy()
    overlay = vis.copy()
    for d in detections:
        if d.get("polygon"):
            cv2.fillPoly(overlay, [np.asarray(d["polygon"], np.int32)],
                         PALETTE[d["cls"] % len(PALETTE)])
    vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)

    lw = max(2, round(min(h, w) / 450))
    fs = max(0.5, min(h, w) / 1100)
    for d in detections:
        color = PALETTE[d["cls"] % len(PALETTE)]
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, lw)
        # putText не умеет кириллицу, поэтому латинские теги
        tag = CLASS_TAG.get(d["name"].lower(), f"c{d['cls']}")
        label = f"#{d['id']} {tag} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, lw)
        ty = max(y1 - 6, th + 8)
        cv2.rectangle(vis, (x1, ty - th - 8), (x1 + tw + 10, ty + 4), color, -1)
        cv2.putText(vis, label, (x1 + 5, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (10, 14, 24), lw, cv2.LINE_AA)
    return vis


def detect_reference(image: ImageSource, model_path: str | Path = MODEL_PATH,
                     conf: float = 0.20, imgsz: int = 1280
                     ) -> tuple[BGRImage, list[Detection]]:
    """Шаг Программы 1: (размеченная картинка, JSON-разметка) одним вызовом."""
    img = load_image(image)
    dets = detect(img, model_path, conf, imgsz)
    return annotate(img, dets), dets