"""Программа 2: сравнение эталона с текущим кадром одной камеры.

API:
    compare(reference, annotation, frame, ...) -> CompareResult
    draw_result(frame, result, annotation=None) -> BGR ndarray

Коды и severity живут в CODES и меняются без правки логики.
Модуль ничего не печатает и не пишет файлы.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import TypeAlias, TypedDict

import cv2
import numpy as np
from numpy.typing import NDArray

from .detector import (load_image, detect, MODEL_PATH,
                       BGRImage, Box, Polygon, Detection, ImageSource)

# ---- Типы данных модуля ----
Mask: TypeAlias = NDArray[np.uint8]
Shift: TypeAlias = tuple[float, float]
Thresholds: TypeAlias = dict[str, float]


class _RefRequired(TypedDict):
    box: Box


class ReferenceObject(_RefRequired, total=False):
    """Объект эталонной разметки из базы Программы 1."""
    id: int | str
    polygon: Polygon | None
    mount: str        # "pole" | "susp"
    k: float          # допуск подвеса


class IgnoredZone(TypedDict):
    """Отклонённый оператором кандидат: детекции в этой зоне гасятся."""
    box: Box


class Annotation(TypedDict, total=False):
    """Вся эталонная разметка камеры."""
    camera_type: str                  # "static" | "suspended"
    objects: list[ReferenceObject]
    ignored: list[IgnoredZone]


class Metrics(TypedDict, total=False):
    dx: float
    dy: float
    disp: float
    frac: float
    angle: float
    prop: float
    iou: float
    iou_centered: float
    outside_ref: bool
    outside_tol: bool
    crop_corr: float
    w_ratio: float
    h_ratio: float
    door: float
    tex_corr: float | None


class ObjectResult(TypedDict):
    id: int | str | None
    det_id: int | None
    code: str            # OK | WARNING | ERROR
    subtype: str | None
    reason: str
    box: Box
    metrics: Metrics


class CameraInfo(TypedDict):
    type: str
    shift: list[float] | None
    source: str | None   # "consensus" | "background" | None
    code: str
    subtype: str | None


class CompareResult(TypedDict):
    code: str
    camera: CameraInfo
    objects: list[ObjectResult]


CODES: dict[str, dict[str, str]] = {
    "OK":           {"code": "OK",      "label": "Норма"},
    "WIND_SWAY":    {"code": "WARNING", "label": "Качание на ветру"},
    "TILT_MINOR":   {"code": "WARNING", "label": "Малый наклон"},
    "SHIFT_MINOR":  {"code": "WARNING", "label": "Небольшое смещение"},
    "CAMERA_SHIFT": {"code": "WARNING", "label": "Сдвиг камеры"},
    "NOT_DETECTED": {"code": "WARNING", "label": "Не распознан моделью"},
    "TILT":         {"code": "ERROR",   "label": "Наклон"},
    "ROTATION":     {"code": "ERROR",   "label": "Разворот"},
    "BROKEN":       {"code": "ERROR",   "label": "Сломан, изменение формы"},
    "TYPE_CHANGE":  {"code": "ERROR",   "label": "Изменение пропорций"},
    "MOVED":        {"code": "ERROR",   "label": "Перемещён"},
    "NOT_FOUND":    {"code": "ERROR",   "label": "Не найден"},
    "NEW_OBJECT":   {"code": "ERROR",   "label": "Новый светофор"},
    "YAW": {"code": "ERROR", "label": "Разворот вокруг оси"},
    "DOOR_OPEN": {"code": "ERROR", "label": "Открыта дверца"},
    "REPLACED": {"code": "ERROR", "label": "Заменён"},
}

THRESHOLDS: Thresholds = {
    "angle_warn": 8.0,
    "angle_alert": 18.0,
    "rotation_alert": 55.0,
    "sway_ignore": 15.0,
    "prop_thr": 35.0,
    "shift_warn": 0.35,
    "shift_alert": 0.70,
    "iou_broken": 0.60,
    "iou_broken_susp": 0.50,
    "k_def": 0.5,
    "consensus": 0.70,
    "edge_eps": 2.0,
    "match_min": 0.20,       # минимальная оценка связи эталон-детекция
    "miss_sim": 0.85,        # корреляция области выше = промах детектора, не поломка
    "ignore_margin": 24.0,   # px, запас игнор-зоны до оценки сдвига камеры
    "min_side_geom": 22.0,  # px, ниже этого мелкие объекты не судим по форме
    "yaw_h_tol": 0.20,  # высота сохранилась в пределах 20%
    "yaw_w_max": 0.65,  # ширина упала до 65% и меньше = ушёл в профиль
    "door_min": 0.04,  # доля площади выступающей панели, от
    "door_max": 0.45,  # до
    "replace_corr": 0.35,  # корреляция текстуры ниже = заменён
}

RANK: dict[str, int] = {"OK": 0, "WARNING": 1, "ERROR": 2}
SEV_COLOR: dict[str, tuple[int, int, int]] = {
    "OK": (140, 220, 60), "WARNING": (32, 176, 255), "ERROR": (61, 77, 255)
}


def _mask(obj: ReferenceObject | Detection, shape: tuple[int, ...]) -> Mask:
    m = np.zeros(shape[:2], np.uint8)
    poly = obj.get("polygon")
    if poly:
        cv2.fillPoly(m, [np.asarray(poly, np.int32)], 255)
    else:
        x1, y1, x2, y2 = map(int, obj["box"])
        cv2.rectangle(m, (x1, y1), (x2, y2), 255, -1)
    return m


def _center(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _box_iou(a: Box, b: Box) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def _mask_iou(a: Mask, b: Mask) -> float:
    inter = cv2.countNonZero(cv2.bitwise_and(a, b))
    union = cv2.countNonZero(cv2.bitwise_or(a, b))
    return inter / union if union else 1.0


def _angle_aspect(mask: Mask) -> tuple[float, float]:
    """(угол главной оси 0..180, отношение длинной стороны к короткой)."""
    pts = cv2.findNonZero(mask)
    if pts is None or len(pts) < 30:
        return 0.0, 1.0
    p = pts.reshape(-1, 2).astype(np.float32)
    if len(p) > 4000:
        p = p[np.random.default_rng(0).choice(len(p), 4000, replace=False)]
    _, vec = cv2.PCACompute(p, mean=None)
    ang = math.degrees(math.atan2(float(vec[0, 1]), float(vec[0, 0]))) % 180.0
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    w, h = cv2.minAreaRect(max(cnts, key=cv2.contourArea))[1]
    asp = max(w, h) / max(1e-6, min(w, h))
    return ang, asp


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _shift_mask(mask: Mask, dx: float, dy: float) -> Mask:
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(mask, m, (mask.shape[1], mask.shape[0]),
                          flags=cv2.INTER_NEAREST, borderValue=0)


def _tol_box(box: Box, k: float) -> list[float]:
    ex, ey = (box[2] - box[0]) * k, (box[3] - box[1]) * k
    return [box[0] - ex, box[1] - ey, box[2] + ex, box[3] + ey]


def _outside(inner: Box | list[float], outer: Box | list[float], eps: float) -> bool:
    return (inner[0] < outer[0] - eps or inner[1] < outer[1] - eps
            or inner[2] > outer[2] + eps or inner[3] > outer[3] + eps)


def _bg_shift(ref: BGRImage, cur: BGRImage, avoid: list[Box]) -> Shift | None:
    """Сдвиг камеры по неподвижному фону. None, если точек недостаточно."""
    g1 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
    m1 = np.full(g1.shape, 255, np.uint8)
    m2 = np.full(g2.shape, 255, np.uint8)
    for b in avoid:
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(m1, (x1 - 12, y1 - 12), (x2 + 12, y2 + 12), 0, -1)
        cv2.rectangle(m2, (x1 - 12, y1 - 12), (x2 + 12, y2 + 12), 0, -1)
    orb = cv2.ORB_create(1500)
    k1, d1 = orb.detectAndCompute(g1, m1)
    k2, d2 = orb.detectAndCompute(g2, m2)
    if d1 is None or d2 is None:
        return None
    mm = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d2, d1),
                key=lambda x: x.distance)[:80]
    if len(mm) < 8:
        return None
    p_cur = np.float32([k2[x.queryIdx].pt for x in mm]).reshape(-1, 1, 2)
    p_ref = np.float32([k1[x.trainIdx].pt for x in mm]).reshape(-1, 1, 2)
    M, inl = cv2.estimateAffinePartial2D(p_cur, p_ref, method=cv2.RANSAC,
                                         ransacReprojThreshold=3)
    if M is None or inl is None or int(inl.sum()) < 8:
        return None
    return (-float(M[0, 2]), -float(M[1, 2]))


def _consensus(pairs: list[tuple[ReferenceObject, Detection, int]],
               thr: Thresholds) -> Shift | None:
    """Медианный сдвиг, если сдвинулись почти все объекты. Это движение камеры."""
    if len(pairs) < 2:
        return None
    vs = []
    for r, d, _ in pairs:
        rc, dc = _center(r["box"]), _center(d["box"])
        vs.append((dc[0] - rc[0], dc[1] - rc[1]))
    med = (float(np.median([v[0] for v in vs])), float(np.median([v[1] for v in vs])))
    if math.hypot(*med) <= 3.0:
        return None
    min_side = min(min(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1])
                   for r, _, _ in pairs)
    tol = max(4.0, 0.15 * min_side)
    inl = sum(1 for v in vs if math.hypot(v[0] - med[0], v[1] - med[1]) <= tol)
    return med if inl / len(vs) >= thr["consensus"] else None


def _match(refs: list[ReferenceObject], dets: list[Detection], thr: Thresholds
           ) -> tuple[list[tuple[ReferenceObject, Detection, int]], set[int]]:
    """Глобальное сопоставление: сильные пары всего кадра занимают детекции первыми."""
    cands = []
    for ri, r in enumerate(refs):
        rc = _center(r["box"])
        rw = r["box"][2] - r["box"][0]
        rh = r["box"][3] - r["box"][1]
        diag = math.hypot(rw, rh)
        rad = 2.0 * diag
        if r.get("mount") == "susp":
            tb = _tol_box(r["box"], r.get("k", thr["k_def"]))
            rad = max(rad, math.hypot(tb[2] - tb[0], tb[3] - tb[1]))
        for di, d in enumerate(dets):
            dc = _center(d["box"])
            dist = math.hypot(dc[0] - rc[0], dc[1] - rc[1])
            if dist > rad:
                continue
            score = 2.0 * _box_iou(r["box"], d["box"]) + math.exp(-dist / max(1.0, diag))
            if score < thr["match_min"]:
                continue
            cands.append((score, ri, di))
    cands.sort(key=lambda c: -c[0])
    used_r: set[int] = set()
    used_d: set[int] = set()
    pairs: list[tuple[ReferenceObject, Detection, int]] = []
    for score, ri, di in cands:
        if ri in used_r or di in used_d:
            continue
        used_r.add(ri)
        used_d.add(di)
        pairs.append((refs[ri], dets[di], di))
    pairs.sort(key=lambda p: p[0]["box"][0])
    return pairs, used_d


def _reconcile(refs: list[ReferenceObject], dets: list[Detection],
               pairs: list[tuple[ReferenceObject, Detection, int]],
               used: set[int], thr: Thresholds, shift: Shift,
               shape: tuple[int, ...]
               ) -> tuple[list[tuple[ReferenceObject, Detection, int]], set[int]]:
    """NOT_FOUND + NEW_OBJECT рядом и с похожей формой = один переместившийся объект."""
    matched_r = {id(r) for r, _, _ in pairs}
    unmatched_r = [r for r in refs if id(r) not in matched_r]
    unmatched_d = [(i, d) for i, d in enumerate(dets) if i not in used]
    for r in unmatched_r:
        rc = _center(r["box"])
        diag = math.hypot(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1])
        best, best_score = None, -1.0
        for i, d in unmatched_d:
            dc = _center(d["box"])
            dist = math.hypot(dc[0] - shift[0] - rc[0], dc[1] - shift[1] - rc[1])
            if dist > 3.0 * diag:
                continue
            rm, dm = _mask(r, shape), _mask(d, shape)
            dm_c = _shift_mask(dm, round(rc[0] - dc[0]), round(rc[1] - dc[1]))
            iou_c = _mask_iou(rm, dm_c)
            rw, rh = r["box"][2] - r["box"][0], r["box"][3] - r["box"][1]
            dw, dh = d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]
            asp_r, asp_d = rw / max(rh, 1), dw / max(dh, 1)
            asp_sim = 1.0 - abs(asp_r - asp_d) / max(asp_r, asp_d, 1e-6)
            score = iou_c + 0.5 * asp_sim + math.exp(-dist / max(1.0, diag))
            if score > best_score:
                best, best_score = (i, d), score
        if best is not None and best_score > 0.8:
            i, d = best
            used.add(i)
            pairs.append((r, d, i))
            unmatched_d = [(j, dd) for j, dd in unmatched_d if j != i]
    return pairs, used


def _ignored_hit(det: Detection, ignored: list[IgnoredZone],
                 shift: Shift, margin: float) -> bool:
    """Детекция попадает в зону, которую оператор отклонил на эталоне."""
    cx, cy = _center(det["box"])
    for z in ignored:
        b = z["box"]
        x1, y1 = b[0] + shift[0], b[1] + shift[1]
        x2, y2 = b[2] + shift[0], b[3] + shift[1]
        m = margin + 0.5 * min(x2 - x1, y2 - y1)
        if x1 - m <= cx <= x2 + m and y1 - m <= cy <= y2 + m:
            return True
    return False


def _not_found_reason(r: ReferenceObject, dets: list[Detection], frame: BGRImage) -> str:
    rm = _mask(r, frame.shape)
    for d in dets:
        if _mask_iou(rm, _mask(d, frame.shape)) > 0.3:
            return "перекрыт другим объектом"
    x1, y1, x2, y2 = map(int, r["box"])
    crop = frame[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return "область вне кадра"
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(g.mean()) < 35:
        return "слишком темно"
    if float(cv2.Laplacian(g, cv2.CV_64F).var()) < 25:
        return "размыто"
    return "объект отсутствует на кадре"


def _wh(box: Box) -> tuple[float, float]:
    return float(box[2] - box[0]), float(box[3] - box[1])


def _door_panel(rm: Mask, dm_c: Mask, rbox: Box, thr: Thresholds) -> float:
    """Доля площади выступающей панели у края корпуса. 0, если на дверцу не похоже."""
    extra = cv2.bitwise_and(dm_c, cv2.bitwise_not(rm))
    n, _, stats, _ = cv2.connectedComponentsWithStats(extra, 8)
    if n <= 1:
        return 0.0
    rarea = max(1, cv2.countNonZero(rm))
    rw, rh = _wh(rbox)
    best = 0.0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        frac = area / rarea
        if not thr["door_min"] <= frac <= thr["door_max"]:
            continue
        touch = (x <= rbox[0] + 4) or (x + w >= rbox[2] - 4)
        if touch and h >= 0.25 * rh and w <= 0.8 * rw:
            best = max(best, frac)
    return best


def _pair_corr(ref: BGRImage, cur: BGRImage, rbox: Box, dbox: Box,
               size: tuple[int, int] = (48, 96)) -> float | None:
    """Корреляция текстуры двух кропов. None, если текстуры нет (плоская область)."""
    x1, y1, x2, y2 = map(int, rbox)
    a = ref[max(0, y1):y2, max(0, x1):x2]
    u1, v1, u2, v2 = map(int, dbox)
    b = cur[max(0, v1):v2, max(0, u1):u2]
    if a.size == 0 or b.size == 0:
        return None
    ga = cv2.cvtColor(cv2.resize(a, size), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(cv2.resize(b, size), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if float(ga.std()) < 6.0 or float(gb.std()) < 6.0:
        return None
    ga -= ga.mean()
    gb -= gb.mean()
    na, nb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
    if na < 1e-6 or nb < 1e-6:
        return None
    return float((ga * gb).sum() / (na * nb))


def _crop_sim(ref: BGRImage, cur: BGRImage, box: Box, shift: Shift) -> float:
    """Корреляция области эталона с текущим кадром после компенсации сдвига камеры."""
    x1, y1, x2, y2 = map(int, box)
    dx, dy = int(round(shift[0])), int(round(shift[1]))
    a = ref[max(0, y1):y2, max(0, x1):x2]
    H, W = cur.shape[:2]
    bx1, by1, bx2, by2 = x1 + dx, y1 + dy, x2 + dx, y2 + dy
    if a.size == 0 or bx1 < 0 or by1 < 0 or bx2 > W or by2 > H:
        return 0.0
    b = cur[by1:by2, bx1:bx2]
    if b.shape != a.shape:
        return 0.0
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ga -= ga.mean()
    gb -= gb.mean()
    na, nb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float((ga * gb).sum() / (na * nb))


def _decide(r: ReferenceObject, d: Detection, shape: tuple[int, ...],
            thr: Thresholds, shift: Shift,
            ref: BGRImage, cur: BGRImage) -> tuple[str, Metrics]:
    """(подтип события, метрики) для одной сопоставленной пары."""
    rm, dm = _mask(r, shape), _mask(d, shape)
    rc, dc = _center(r["box"]), _center(d["box"])
    dx, dy = dc[0] - rc[0] - shift[0], dc[1] - rc[1] - shift[1]
    disp = math.hypot(dx, dy)
    min_side = max(1.0, min(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1]))
    frac = disp / min_side
    dm_c = _shift_mask(dm, round(rc[0] - dc[0]), round(rc[1] - dc[1]))
    iou_c = _mask_iou(rm, dm_c)
    ra, rasp = _angle_aspect(rm)
    ca, casp = _angle_aspect(dm)
    ang = _angle_diff(ra, ca)
    prop = abs(rasp - casp) / max(rasp, 1e-6) * 100.0
    susp = r.get("mount") == "susp"
    adj = [d["box"][0] - shift[0], d["box"][1] - shift[1],
           d["box"][2] - shift[0], d["box"][3] - shift[1]]
    out_ref = _outside(adj, r["box"], thr["edge_eps"])
    out_tol = _outside(adj, _tol_box(r["box"], r.get("k", thr["k_def"])),
                       thr["edge_eps"]) if susp else out_ref
    iou_thr = thr["iou_broken_susp"] if susp else thr["iou_broken"]

    rw, rh = _wh(r["box"])
    dw, dh = _wh(d["box"])
    w_ratio = dw / max(rw, 1.0)
    h_ratio = dh / max(rh, 1.0)
    geom_ok = min_side >= thr["min_side_geom"]
    door = _door_panel(rm, dm_c, r["box"], thr) if geom_ok else 0.0
    kind_r = str(r.get("kind") or "").lower()
    kind_d = str(d.get("name") or "").lower()
    kind_change = bool(kind_r and kind_d and kind_r != kind_d)

    if ang >= thr["rotation_alert"]:
        sub = "ROTATION"
    elif ang >= thr["angle_alert"]:
        sub = "TILT"
    elif geom_ok and abs(h_ratio - 1.0) <= thr["yaw_h_tol"] and w_ratio <= thr["yaw_w_max"]:
        sub = "YAW"
    elif prop >= thr["prop_thr"] or kind_change:
        sub = "TYPE_CHANGE"
    elif door > 0:
        sub = "DOOR_OPEN"
    elif iou_c <= iou_thr:
        sub = "BROKEN"
    elif frac >= thr["shift_alert"]:
        sub = "MOVED"
    elif out_ref:
        if susp:
            if out_tol:
                sub = "MOVED"
            else:
                sub = "TILT_MINOR" if ang > thr["sway_ignore"] else "WIND_SWAY"
        elif frac >= thr["shift_warn"]:
            sub = "SHIFT_MINOR"
        elif ang >= thr["angle_warn"]:
            sub = "TILT_MINOR"
        else:
            sub = "OK"
    elif ang >= thr["angle_warn"]:
        sub = "TILT_MINOR"
    else:
        sub = "OK"

    corr = _pair_corr(ref, cur, r["box"], d["box"]) if geom_ok else None
    if sub == "OK" and corr is not None and corr < thr["replace_corr"]:
        sub = "REPLACED"

    metrics: Metrics = {
        "dx": round(float(dx), 1), "dy": round(float(dy), 1),
        "disp": round(float(disp), 1), "frac": round(float(frac), 3),
        "angle": round(float(ang), 1), "prop": round(float(prop), 1),
        "iou": round(float(_mask_iou(rm, dm)), 3),
        "iou_centered": round(float(iou_c), 3),
        "outside_ref": bool(out_ref), "outside_tol": bool(out_tol),
        "w_ratio": round(w_ratio, 3), "h_ratio": round(h_ratio, 3),
        "door": round(float(door), 3),
        "tex_corr": None if corr is None else round(corr, 3)}
    return sub, metrics


def compare(reference: ImageSource, annotation: Annotation, frame: ImageSource, *,
            model_path: str | Path = MODEL_PATH, conf: float = 0.20,
            imgsz: int = 1280, align: bool = True,
            thresholds: Thresholds | None = None,
            camera_type: str | None = None) -> CompareResult:
    """Сравнивает эталон и текущий кадр одной камеры.

    reference: картинка эталона, нужна для выравнивания по фону.
    annotation: разметка из базы Программы 1, включая ignored.
    frame: текущий кадр той же камеры.
    """
    thr = dict(THRESHOLDS)
    thr.update(thresholds or {})
    ref = load_image(reference)
    cur = load_image(frame)
    if cur.shape[:2] != ref.shape[:2]:
        cur = cv2.resize(cur, (ref.shape[1], ref.shape[0]))
    refs = annotation.get("objects", [])
    ignored = annotation.get("ignored", [])
    ctype = camera_type or annotation.get("camera_type", "static")

    dets = detect(cur, model_path=model_path, conf=conf, imgsz=imgsz) if refs else []
    # игнор-зоны, первый проход с запасом: сдвиг камеры ещё не оценён
    if ignored:
        dets = [d for d in dets
                if not _ignored_hit(d, ignored, (0.0, 0.0), thr["ignore_margin"])]
    pairs, used = _match(refs, dets, thr)

    shift = _consensus(pairs, thr)
    source = "consensus" if shift is not None else None
    if shift is None and align and len(pairs) < 2:
        shift = _bg_shift(ref, cur, [r["box"] for r in refs] + [d["box"] for d in dets])
        source = "background" if shift is not None else None
    sh = shift if shift is not None else (0.0, 0.0)

    # сдвиг известен: точная фильтрация игнор-зон, повторный матч если что-то убрали
    if ignored and shift is not None:
        kept = [d for d in dets if not _ignored_hit(d, ignored, sh, thr["edge_eps"])]
        if len(kept) != len(dets):
            dets = kept
            pairs, used = _match(refs, dets, thr)

    pairs, used = _reconcile(refs, dets, pairs, used, thr, sh, cur.shape)

    cam_sub, cam_code = None, "OK"
    if shift is not None and ctype == "static":
        cam_sub = "CAMERA_SHIFT"
        cam_code = CODES["CAMERA_SHIFT"]["code"]

    objects: list[ObjectResult] = []
    matched_ids = set()
    for r, d, di in pairs:
        matched_ids.add(id(r))
        sub, metrics = _decide(r, d, cur.shape, thr, sh, ref, cur)
        objects.append({"id": r.get("id"), "det_id": d["id"],
                        "code": CODES[sub]["code"],
                        "subtype": None if sub == "OK" else sub,
                        "reason": "", "box": d["box"], "metrics": metrics})
    for r in refs:
        if id(r) in matched_ids:
            continue
        sim = _crop_sim(ref, cur, r["box"], sh)
        if sim >= thr["miss_sim"]:
            objects.append({"id": r.get("id"), "det_id": None,
                            "code": CODES["NOT_DETECTED"]["code"],
                            "subtype": "NOT_DETECTED",
                            "reason": f"модель не распознала объект, область без изменений (corr {sim:.2f})",
                            "box": r["box"], "metrics": {"crop_corr": round(sim, 3)}})
        else:
            objects.append({"id": r.get("id"), "det_id": None,
                            "code": CODES["NOT_FOUND"]["code"], "subtype": "NOT_FOUND",
                            "reason": _not_found_reason(r, dets, cur),
                            "box": r["box"], "metrics": {"crop_corr": round(sim, 3)}})
    for i, d in enumerate(dets):
        if i in used:
            continue
        objects.append({"id": None, "det_id": d["id"],
                        "code": CODES["NEW_OBJECT"]["code"], "subtype": "NEW_OBJECT",
                        "reason": "детекция не сопоставлена с эталоном",
                        "box": d["box"], "metrics": {}})

    def _order(o: ObjectResult) -> tuple[int, float]:
        oid = o["id"]
        if oid is None:
            return (1, 0.0)          # новые объекты в конец
        try:
            return (0, float(oid))
        except (TypeError, ValueError):
            return (0, 0.0)

    objects.sort(key=_order)
    worst = max(["OK", cam_code] + [o["code"] for o in objects],
                key=lambda c: RANK.get(c, 0))
    return {"code": worst,
            "camera": {"type": ctype,
                       "shift": [round(sh[0], 1), round(sh[1], 1)] if shift is not None else None,
                       "source": source, "code": cam_code, "subtype": cam_sub},
            "objects": objects}


def draw_result(frame: ImageSource, result: CompareResult,
                annotation: Annotation | None = None) -> BGRImage:
    """Рисует разметку с кодами. Для подвесных объектов рисует рамку допуска."""
    img = load_image(frame).copy()
    tol_map: dict[int | str, list[float]] = {}
    if annotation:
        for o in annotation.get("objects", []):
            if o.get("mount") == "susp":
                tol_map[o.get("id")] = _tol_box(o["box"], o.get("k", THRESHOLDS["k_def"]))
    for o in result["objects"]:
        col = SEV_COLOR.get(o["code"], (200, 200, 200))
        x1, y1, x2, y2 = map(int, o["box"])
        tb = tol_map.get(o.get("id"))
        if tb:
            tx1, ty1, tx2, ty2 = map(int, tb)
            for t in range(tx1, tx2, 10):
                cv2.line(img, (t, ty1), (min(t + 5, tx2), ty1), (0, 200, 255), 1)
                cv2.line(img, (t, ty2), (min(t + 5, tx2), ty2), (0, 200, 255), 1)
            for t in range(ty1, ty2, 10):
                cv2.line(img, (tx1, t), (tx1, min(t + 5, ty2)), (0, 200, 255), 1)
                cv2.line(img, (tx2, t), (tx2, min(t + 5, ty2)), (0, 200, 255), 1)
        if o["subtype"] in ("NOT_FOUND", "NOT_DETECTED"):
            for t in range(x1, x2, 8):
                cv2.line(img, (t, y1), (min(t + 4, x2), y1), col, 2)
                cv2.line(img, (t, y2), (min(t + 4, x2), y2), col, 2)
            for t in range(y1, y2, 8):
                cv2.line(img, (x1, t), (x1, min(t + 4, y2)), col, 2)
                cv2.line(img, (x2, t), (x2, min(t + 4, y2)), col, 2)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        tag = "#" + (str(o["id"]) if o["id"] is not None else "+")
        label = tag + " " + o["code"] + (" " + o["subtype"] if o.get("subtype") else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(y1 - 6, th + 8)
        cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 10, ty + 4), col, -1)
        cv2.putText(img, label, (x1 + 5, ty - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 14, 24), 2, cv2.LINE_AA)
    cam = result.get("camera") or {}
    if cam.get("shift") and cam.get("code") != "OK":
        s = cam["shift"]
        cv2.putText(img, "CAMERA SHIFT %.0f %.0f" % (s[0], s[1]), (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, SEV_COLOR[cam["code"]], 2, cv2.LINE_AA)
    return img