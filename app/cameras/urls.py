from django.urls import path

from . import views

app_name = "cameras"

urlpatterns = [
    path("", views.index, name="index"),
    path("add/", views.create, name="create"),
    path("<int:pk>/", views.detail, name="detail"),
    path("<int:pk>/edit/", views.edit, name="edit"),
    path("<int:pk>/delete/", views.delete, name="delete"),  # <-- Новая строка
    path(
        "<int:pk>/lights/<int:light_pk>/tolerance/",
        views.update_tolerance,
        name="update_tolerance",
    ),
    path("<int:pk>/reference/detect/", views.detect_reference_view, name="detect_reference"),
    path("<int:pk>/reference/save/", views.save_reference_view, name="save_reference"),
    path("<int:pk>/shots/upload/", views.upload_shot_view, name="upload_shot"),
]
