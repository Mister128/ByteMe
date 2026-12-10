from django.http import Http404
from django.shortcuts import render


CAMERAS = [
    {
        "id": 1,
        "name": "Камера № 01",
        "address": "Перекрёсток № 1",
        "reference_image": None,
    },
    {
        "id": 2,
        "name": "Камера № 02",
        "address": "Перекрёсток № 2",
        "reference_image": None,
    },
    {
        "id": 3,
        "name": "Камера № 03",
        "address": "Перекрёсток № 3",
        "reference_image": None,
    },
]


def index(request):
    return render(request, "cameras/index.html", {
        "cameras": CAMERAS,
    })


def detail(request, pk):
    camera = next(
        (camera for camera in CAMERAS if camera["id"] == pk),
        None,
    )

    if camera is None:
        raise Http404("Camera not found")

    return render(request, "cameras/detail.html", {
        "camera": camera,
    })