from django.db.models import Count, Q
from django.shortcuts import get_object_or_404, render

from .models import Shot


SUBTYPE_LABELS = {
    "WIND_SWAY": "Качание на ветру",
    "TILT_MINOR": "Небольшой наклон",
    "SHIFT_MINOR": "Небольшое смещение",
    "CAMERA_SHIFT": "Смещение камеры",
    "TILT": "Наклон светофора",
    "ROTATION": "Разворот светофора",
    "BROKEN": "Возможное повреждение корпуса",
    "TYPE_CHANGE": "Изменение типа или пропорций",
    "MOVED": "Светофор перемещён",
    "NOT_FOUND": "Светофор не обнаружен",
    "NEW_OBJECT": "Обнаружен новый светофор",
    "NOT_DETECTED": "Не распознан моделью",
    "YAW": "Разворот вокруг оси",
    "DOOR_OPEN": "Открыта дверца",
    "REPLACED": "Светофор заменён",
}


def index(request):
    shots = Shot.objects.select_related("camera").order_by("-created_at")

    status_filter = request.GET.get("status", "").upper()
    if status_filter in Shot.ResultCode.values:
        shots = shots.filter(result_code=status_filter)
    elif status_filter == "FAILED":
        shots = shots.filter(status=Shot.Status.FAILED)

    camera_filter = request.GET.get("camera", "")
    if camera_filter.isdigit():
        shots = shots.filter(camera_id=int(camera_filter))

    stats = Shot.objects.aggregate(
        total=Count("id"),
        errors=Count("id", filter=Q(result_code=Shot.ResultCode.ERROR)),
        warnings=Count("id", filter=Q(result_code=Shot.ResultCode.WARNING)),
        failed=Count("id", filter=Q(status=Shot.Status.FAILED)),
    )

    return render(request, "monitoring/index.html", {
        "shots": shots[:100],
        "stats": stats,
        "status_filter": status_filter,
        "camera_filter": camera_filter,
    })


def detail(request, pk):
    shot = get_object_or_404(
        Shot.objects.select_related("camera"),
        pk=pk,
    )
    result = shot.result if isinstance(shot.result, dict) else {}
    camera_result = result.get("camera", {})
    if not isinstance(camera_result, dict):
        camera_result = {}

    objects = []
    for item in result.get("objects", []):
        if not isinstance(item, dict):
            continue
        item_copy = dict(item)
        item_copy["label"] = SUBTYPE_LABELS.get(
            item_copy.get("subtype"),
            "Норма" if item_copy.get("code") == "OK" else "Событие",
        )
        objects.append(item_copy)

    return render(request, "monitoring/detail.html", {
        "shot": shot,
        "camera_result": camera_result,
        "objects": objects,
    })
