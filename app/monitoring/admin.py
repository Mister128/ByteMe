from django.contrib import admin
from django.utils.html import format_html

from .models import Shot


@admin.register(Shot)
class ShotAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "camera",
        "status",
        "result_code",
        "taken_at",
        "created_at",
        "processed_at",
        "image_preview",
    )
    list_filter = (
        "status",
        "result_code",
        "camera",
    )
    search_fields = (
        "camera__address",
        "id",
    )

    fieldsets = (
        (
            "Кадр",
            {
                "fields": (
                    "camera",
                    "image",
                    "taken_at",
                    "image_preview",
                ),
            },
        ),
        (
            "Обработка",
            {
                "fields": (
                    "status",
                    "result_code",
                    "processed_at",
                    "error",
                ),
            },
        ),
        (
            "Результат сравнения",
            {
                "fields": (
                    "camera_shift",
                    "result",
                ),
            },
        ),
        (
            "Разметка",
            {
                "fields": (
                    "annotated_image",
                    "annotated_preview",
                ),
            },
        ),
    )

    readonly_fields = (
        "created_at",
        "processed_at",
        "image_preview",
        "annotated_preview",
    )

    def image_preview(self, obj: Shot):
        if obj.image:
            return format_html(
                '<img src="{}" style="max-height: 140px;" />',
                obj.image.url,
            )
        return "—"

    image_preview.short_description = "Исходный кадр"

    def annotated_preview(self, obj: Shot):
        if obj.annotated_image:
            return format_html(
                '<img src="{}" style="max-height: 140px;" />',
                obj.annotated_image.url,
            )
        return "—"

    annotated_preview.short_description = "Кадр с разметкой"
