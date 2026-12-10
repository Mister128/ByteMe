from django.http import Http404
from django.shortcuts import render


EVENTS = [
    {
        "id": 1,
        "status": "Err",
        "description": "Светофор повёрнут",
    },
    {
        "id": 2,
        "status": "Err",
        "description": "Светофор сломан",
    },
    {
        "id": 3,
        "status": "NOT_FOUND",
        "description": "Светофор не обнаружен",
    },
    {
        "id": 4,
        "status": "alert",
        "description": "Тестовое уведомление",
    },
    {
        "id": 5,
        "status": "warning",
        "description": "Тестовое предупреждение",
    },
]


def index(request):
    return render(request, "monitoring/index.html", {
        "events": EVENTS,
    })


def detail(request, pk):
    event = next(
        (event for event in EVENTS if event["id"] == pk),
        None,
    )

    if event is None:
        raise Http404("Event not found")

    return render(request, "monitoring/detail.html", {
        "event": event,
    })