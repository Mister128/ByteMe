import base64
import json
import logging
import math
import uuid
from pathlib import Path

import cv2
from django.conf import settings
from django.contrib import messages
from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import (
    Avg,
    Count,
    F,
    FloatField,
    IntegerField,
    Min,
    Max,
    Prefetch,
    Q,
    Value,
)
from django.db.models.functions import Cast
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from ml_detect.comparator import compare, draw_result
from ml_detect.detector import detect_reference, load_image, to_jpeg
from monitoring.models import Shot

from .forms import CameraForm, TrafficLightToleranceForm
from .models import Camera, TrafficLight

logger = logging.getLogger(__name__)


def _drafts(request):
    return request.session.get("camera_reference_drafts", {})


def _draft_key(camera_id):
    return str(camera_id)


def _clear_reference_draft(request, camera_id):
    drafts = _drafts(request)
    draft = drafts.pop(_draft_key(camera_id), None)
    if draft and draft.get("path") and default_storage.exists(draft["path"]):
        default_storage.delete(draft["path"])
    request.session["camera_reference_drafts"] = drafts
    request.session.modified = True


def _read_image_upload(upload):
    if upload.size > settings.TL_MAX_UPLOAD_BYTES:
        raise ValueError(
            f"Файл слишком большой. Максимальный размер: "
            f"{settings.TL_MAX_UPLOAD_BYTES // (1024 * 1024)} МБ."
        )

    data = upload.read()
    upload.seek(0)
    image = load_image(data)
    height, width = image.shape[:2]

    if width < 64 or height < 64:
        raise ValueError("Изображение слишком маленькое для анализа.")
    if max(width, height) > settings.TL_MAX_IMAGE_DIMENSION:
        raise ValueError(
            f"Размер изображения превышает допустимые "
            f"{settings.TL_MAX_IMAGE_DIMENSION} пикселей по стороне."
        )

    return data, image


def _store_reference_draft(request, camera, upload, image_bytes, detections):
    _clear_reference_draft(request, camera.pk)

    extension = Path(upload.name).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        extension = ".jpg"

    path = default_storage.save(
        f"camera_reference_drafts/{camera.pk}/{uuid.uuid4().hex}{extension}",
        ContentFile(image_bytes),
    )

    drafts = _drafts(request)
    drafts[_draft_key(camera.pk)] = {
        "path": path,
        "detections": detections,
        "created_at": timezone.now().isoformat(),
    }
    request.session["camera_reference_drafts"] = drafts
    request.session.modified = True


def _kind_for_detection(name):
    normalized = str(name).lower()
    if "ped" in normalized or "пешеход" in normalized:
        return TrafficLight.Kind.PEDESTRIAN
    return TrafficLight.Kind.CAR


def index(request):
    cameras = Camera.objects.prefetch_related(
        Prefetch(
            "traffic_lights",
            queryset=TrafficLight.objects.only("id", "camera_id"),
            to_attr="listed_traffic_lights",
        ),
        Prefetch(
            "shots",
            queryset=Shot.objects.order_by("-created_at")[:1],
            to_attr="recent_shots",
        ),
    )

    # Не рендерим все камеры сразу: это ограничивает размер HTML и число
    # карточек даже на установках с большим количеством камер.
    page_obj = Paginator(cameras, 24).get_page(request.GET.get("page"))
    for camera in page_obj.object_list:
        camera.latest_shot = camera.recent_shots[0] if camera.recent_shots else None
        camera.traffic_light_count = len(camera.listed_traffic_lights)

    return render(request, "cameras/index.html", {
        "page_obj": page_obj,
        "cameras": page_obj.object_list,
    })


def _parse_map_number(request, key, minimum, maximum):
    try:
        value = float(request.GET[key])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"Некорректный параметр карты: {key}.")

    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"Параметр карты {key} вне допустимого диапазона.")
    return value


@require_GET
def map_data(request):
    """Возвращает сводку или сгруппированные камеры для видимой области карты."""
    located = Camera.objects.filter(
        latitude__isnull=False,
        longitude__isnull=False,
    )

    if request.GET.get("summary") == "1":
        bounds = located.aggregate(
            south=Min("latitude"),
            north=Max("latitude"),
            west=Min("longitude"),
            east=Max("longitude"),
        )
        located_count = located.count()
        unlocated_count = Camera.objects.filter(
            Q(latitude__isnull=True) | Q(longitude__isnull=True)
        ).count()

        if located_count:
            bounds = {key: float(value) for key, value in bounds.items()}
        else:
            bounds = None

        return JsonResponse({
            "located_count": located_count,
            "unlocated_count": unlocated_count,
            "bounds": bounds,
        })

    try:
        south = _parse_map_number(request, "south", -90, 90)
        north = _parse_map_number(request, "north", -90, 90)
        west = _parse_map_number(request, "west", -180, 180)
        east = _parse_map_number(request, "east", -180, 180)
        zoom = int(request.GET.get("zoom", 0))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    if south >= north or west >= east:
        return JsonResponse({"error": "Некорректные границы области карты."}, status=400)

    # На одну загрузку возвращается не более 24 x 24 элементов. При низком
    # масштабе это кластеры, при увеличении масштаба они автоматически
    # распадаются на более мелкие группы и отдельные камеры.
    grid_columns = 24
    grid_rows = 24
    cell_width = max((east - west) / (grid_columns - 0.000001), 0.0000001)
    cell_height = max((north - south) / (grid_rows - 0.000001), 0.0000001)

    visible = located.filter(
        latitude__gte=south,
        latitude__lte=north,
        longitude__gte=west,
        longitude__lte=east,
    )

    groups = list(
        visible.annotate(
            _cell_x=Cast(
                (Cast("longitude", FloatField()) - Value(west)) / Value(cell_width),
                IntegerField(),
            ),
            _cell_y=Cast(
                (Cast("latitude", FloatField()) - Value(south)) / Value(cell_height),
                IntegerField(),
            ),
        )
        .values("_cell_x", "_cell_y")
        .annotate(
            camera_count=Count("id"),
            center_latitude=Avg("latitude"),
            center_longitude=Avg("longitude"),
            single_camera_id=Min("id"),
        )
        .order_by()
    )

    single_ids = [
        group["single_camera_id"]
        for group in groups
        if group["camera_count"] == 1
    ]
    single_cameras = {
        camera["id"]: camera
        for camera in Camera.objects.filter(pk__in=single_ids).values(
            "id", "address", "is_active", "latitude", "longitude",
        )
    }

    features = []
    for group in groups:
        count = group["camera_count"]
        latitude = float(group["center_latitude"])
        longitude = float(group["center_longitude"])

        if count == 1:
            camera = single_cameras[group["single_camera_id"]]
            features.append({
                "kind": "camera",
                "id": camera["id"],
                "address": camera["address"],
                "active": camera["is_active"],
                "latitude": float(camera["latitude"]),
                "longitude": float(camera["longitude"]),
                "detail_url": reverse("cameras:detail", args=[camera["id"]]),
            })
        else:
            features.append({
                "kind": "cluster",
                "count": count,
                "latitude": latitude,
                "longitude": longitude,
            })

    return JsonResponse({
        "features": features,
        "camera_count": sum(group["camera_count"] for group in groups),
        "zoom": max(0, min(zoom, 22)),
    })


def create(request):
    form = CameraForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        camera = form.save()
        messages.success(request, "Камера добавлена.")
        return redirect("cameras:detail", pk=camera.pk)

    return render(request, "cameras/form.html", {
        "form": form,
        "page_title": "Добавить камеру",
        "submit_label": "Добавить камеру",
    })


def edit(request, pk):
    camera = get_object_or_404(Camera, pk=pk)
    form = CameraForm(request.POST or None, instance=camera)

    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Настройки камеры сохранены.")
        return redirect("cameras:detail", pk=camera.pk)

    return render(request, "cameras/form.html", {
        "form": form,
        "camera": camera,
        "page_title": f"Настройки камеры №{camera.pk}",
        "submit_label": "Сохранить изменения",
    })


def detail(request, pk):
    camera = get_object_or_404(
        Camera.objects.prefetch_related("traffic_lights"),
        pk=pk,
    )
    return render(request, "cameras/detail.html", {
        "camera": camera,
        "traffic_lights": camera.traffic_lights.filter(is_active=True),
        "last_shots": camera.shots.order_by("-created_at")[:8],
        "has_reference": bool(camera.reference_image),
    })

def delete(request, pk):
    camera = get_object_or_404(Camera, pk=pk)
    
    if request.method == "POST":
        camera.delete()
        messages.success(request, "Камера успешно удалена.")
        return redirect('cameras:index')
        
    return render(request, 'cameras/camera_confirm_delete.html', {'camera': camera})


@require_POST
def update_tolerance(request, pk, light_pk):
    light = get_object_or_404(
        TrafficLight,
        pk=light_pk,
        camera_id=pk,
        is_active=True,
        mount=TrafficLight.Mount.SUSP,
    )
    form = TrafficLightToleranceForm(request.POST)

    if form.is_valid():
        light.tolerance_k = form.cleaned_data["tolerance_k"]
        light.save(update_fields=["tolerance_k"])
        messages.success(request, f"Допуск светофора #{light.number} сохранён.")
    else:
        messages.error(request, "Введите допуск качания от 0.05 до 2.0.")

    return redirect(reverse("cameras:detail", args=[pk]) + "#reference-lights")


@require_POST
def detect_reference_view(request, pk):
    """Распознаёт светофоры на загруженном эталонном кадре."""
    camera = get_object_or_404(Camera, pk=pk)
    upload = request.FILES.get("image")

    if upload is None:
        return JsonResponse({"error": "Выберите изображение."}, status=400)

    try:
        _clear_reference_draft(request, camera.pk)
        image_bytes, image = _read_image_upload(upload)
        annotated, detections = detect_reference(
            image,
            model_path=settings.TL_MODEL_PATH,
            conf=settings.TL_MODEL_CONF,
            imgsz=settings.TL_MODEL_IMGSZ,
        )

        if not detections:
            return JsonResponse({
                "error": (
                    "На изображении не обнаружены светофоры. "
                    "Попробуйте другой кадр или проверьте качество изображения."
                )
            }, status=422)

        _store_reference_draft(
            request, camera, upload, image_bytes, detections
        )

        return JsonResponse({
            "detections": detections,
            "image_base64": base64.b64encode(to_jpeg(annotated)).decode("ascii"),
        })

    except FileNotFoundError as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    except ModuleNotFoundError as exc:
        logger.exception("Не установлена зависимость модели компьютерного зрения")
        return JsonResponse({
            "error": (
                "Не установлен модуль компьютерного зрения. "
                "Установите зависимости из requirements.txt."
            )
        }, status=503)
    except (TypeError, ValueError) as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception:
        logger.exception("Ошибка распознавания эталонного кадра камеры %s", pk)
        return JsonResponse({
            "error": "Не удалось обработать изображение. Подробности находятся в журнале сервера."
        }, status=500)


@require_POST
def save_reference_view(request, pk):
    """Сохраняет подтверждённый эталон и выбранные светофоры."""
    camera = get_object_or_404(Camera, pk=pk)
    draft = _drafts(request).get(_draft_key(camera.pk))
    draft_path = draft.get("path") if isinstance(draft, dict) else None

    if not draft_path or not default_storage.exists(draft_path):
        return JsonResponse({
            "error": "Черновик эталона не найден. Загрузите изображение и выполните распознавание заново."
        }, status=410)

    try:
        selections = json.loads(request.POST.get("selected_objects", "[]"))
    except json.JSONDecodeError:
        return JsonResponse({"error": "Некорректный список выбранных светофоров."}, status=400)

    if not isinstance(selections, list) or not selections:
        return JsonResponse({
            "error": "Выберите хотя бы один светофор для эталона."
        }, status=400)

    detections = {
        int(item["id"]): item
        for item in draft.get("detections", [])
        if isinstance(item, dict) and "id" in item
    }

    selected_lights = []
    seen_ids = set()

    for item in selections:
        if not isinstance(item, dict):
            return JsonResponse({"error": "Некорректная запись светофора."}, status=400)

        try:
            detection_id = int(item.get("id"))
        except (TypeError, ValueError):
            return JsonResponse({"error": "Некорректный номер светофора."}, status=400)

        if detection_id in seen_ids or detection_id not in detections:
            return JsonResponse({
                "error": "Список содержит повторный или неизвестный объект."
            }, status=400)
        seen_ids.add(detection_id)

        mount = item.get("mount", TrafficLight.Mount.POLE)
        if mount not in TrafficLight.Mount.values:
            return JsonResponse({"error": "Неизвестный тип крепления светофора."}, status=400)

        try:
            tolerance = float(item.get("tolerance_k", 0.5))
        except (TypeError, ValueError):
            return JsonResponse({"error": "Некорректный допуск качания."}, status=400)

        if mount == TrafficLight.Mount.SUSP and not 0.05 <= tolerance <= 2.0:
            return JsonResponse({
                "error": "Допуск качания должен находиться в диапазоне от 0.05 до 2.0."
            }, status=400)

        detection = detections[detection_id]
        selected_lights.append(TrafficLight(
            camera=camera,
            number=detection_id,
            box=detection["box"],
            polygon=detection.get("polygon"),
            kind=_kind_for_detection(detection.get("name", "")),
            mount=mount,
            tolerance_k=tolerance if mount == TrafficLight.Mount.SUSP else 0.5,
            conf=detection.get("conf"),
        ))

    camera_type = request.POST.get("camera_type", camera.type)
    if camera_type not in Camera.CameraType.values:
        return JsonResponse({"error": "Неизвестный тип камеры."}, status=400)

    with default_storage.open(draft_path, "rb") as draft_file:
        reference_bytes = draft_file.read()

    old_reference_name = camera.reference_image.name if camera.reference_image else None
    extension = Path(draft_path).suffix or ".jpg"
    camera.reference_image.save(
        f"camera-{camera.pk}-reference{extension}",
        ContentFile(reference_bytes),
        save=False,
    )
    new_reference_name = camera.reference_image.name

    try:
        with transaction.atomic():
            camera.type = camera_type
            camera.reference_created_at = timezone.now()
            camera.save(update_fields=(
                "type",
                "reference_image",
                "reference_created_at",
            ))
            camera.traffic_lights.all().delete()
            TrafficLight.objects.bulk_create(selected_lights)
            rejected = [
                TrafficLight(
                    camera=camera,
                    number=det_id,
                    box=det["box"],
                    polygon=det.get("polygon"),
                    kind=_kind_for_detection(det.get("name", "")),
                    is_active=False,
                )
                for det_id, det in detections.items()
                if det_id not in seen_ids
            ]
        TrafficLight.objects.bulk_create(rejected)

    except Exception:
        if new_reference_name:
            default_storage.delete(new_reference_name)
        raise

    if old_reference_name and old_reference_name != new_reference_name:
        default_storage.delete(old_reference_name)

    _clear_reference_draft(request, camera.pk)

    return JsonResponse({
        "ok": True,
        "redirect_url": reverse("cameras:detail", kwargs={"pk": camera.pk}),
        "selected_count": len(selected_lights),
    })


@require_POST
def upload_shot_view(request, pk):
    """Сохраняет новый кадр, сравнивает его с эталоном и пишет результат в историю."""
    camera = get_object_or_404(Camera, pk=pk)
    upload = request.FILES.get("image")

    if upload is None:
        messages.error(request, "Выберите изображение для проверки.")
        return redirect("cameras:detail", pk=camera.pk)

    if not camera.is_active:
        messages.error(request, "Камера отключена. Включите её в настройках перед проверкой.")
        return redirect("cameras:detail", pk=camera.pk)

    if not camera.reference_image:
        messages.error(request, "Сначала необходимо сохранить эталонное изображение.")
        return redirect("cameras:detail", pk=camera.pk)

    if not camera.traffic_lights.filter(is_active=True).exists():
        messages.error(request, "В эталоне нет активных светофоров. Настройте эталон заново.")
        return redirect("cameras:detail", pk=camera.pk)

    try:
        frame_bytes, frame_image = _read_image_upload(upload)
    except (TypeError, ValueError) as exc:
        messages.error(request, str(exc))
        return redirect("cameras:detail", pk=camera.pk)

    upload.seek(0)
    shot = Shot.objects.create(
        camera=camera,
        image=upload,
        status=Shot.Status.PROCESSING,
    )

    try:
        with camera.reference_image.open("rb") as reference_file:
            reference_bytes = reference_file.read()

        reference_image = load_image(reference_bytes)
        if frame_image.shape[:2] != reference_image.shape[:2]:
            frame_image = cv2.resize(
                frame_image,
                (reference_image.shape[1], reference_image.shape[0]),
                interpolation=cv2.INTER_AREA,
            )

        normalized_frame = to_jpeg(frame_image)
        result = compare(
            reference_bytes,
            camera.annotation_for_compare(),
            normalized_frame,
            model_path=settings.TL_MODEL_PATH,
            conf=settings.TL_MODEL_CONF,
            imgsz=settings.TL_MODEL_IMGSZ,
        )

        annotated = draw_result(normalized_frame, result, camera.annotation_for_compare())
        shot.annotated_image.save(
            f"shot-{shot.pk}-annotated.jpg",
            ContentFile(to_jpeg(annotated)),
            save=False,
        )
        shot.apply_compare_result(result)

        messages.success(
            request,
            f"Кадр обработан. Результат: {shot.get_result_code_display()}.",
        )

    except FileNotFoundError as exc:
        shot.mark_failed(str(exc))
        messages.error(request, str(exc))
    except ModuleNotFoundError:
        logger.exception("Не установлена зависимость модели компьютерного зрения")
        error_text = (
            "Не установлен модуль компьютерного зрения. "
            "Установите зависимости из requirements.txt."
        )
        shot.mark_failed(error_text)
        messages.error(request, error_text)
    except Exception as exc:
        logger.exception("Ошибка обработки кадра %s камеры %s", shot.pk, camera.pk)
        error_text = str(exc) or "Неизвестная ошибка обработки кадра."
        shot.mark_failed(error_text)
        messages.error(request, f"Не удалось обработать кадр: {error_text}")

    return redirect("monitoring:detail", pk=shot.pk)
