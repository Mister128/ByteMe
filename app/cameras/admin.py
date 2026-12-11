from django.contrib import admin
from django.utils.html import format_html

from .models import Camera, TrafficLight


class TrafficLightInline(admin.TabularInline):
    model = TrafficLight
    extra = 0
    fields = (
        "number",
        "kind",
        "mount",
        "box",
        "polygon",
        "tolerance_k",
        "is_active",
        "conf",
    )


@admin.register(Camera)
class CameraAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "address",
        "latitude",
        "longitude",
        "type",
        "is_active",
        "reference_created_at",
        "created_at",
        "reference_preview",
    )
    list_filter = (
        "type",
        "is_active",
    )
    search_fields = ("address",)
    inlines = (TrafficLightInline,)

    fieldsets = (
        (
            "Основное",
            {
                "fields": (
                    "address",
                    "type",
                    "is_active",
                ),
            },
        ),
        (
            "Местоположение",
            {
                "fields": (
                    "latitude",
                    "longitude",
                ),
            },
        ),
        (
            "Эталон",
            {
                "fields": (
                    "reference_image",
                    "reference_created_at",
                    "reference_preview",
                ),
            },
        ),
    )

    readonly_fields = ("reference_preview",)

    def reference_preview(self, obj: Camera):
        if obj.reference_image:
            return format_html(
                '<img src="{}" style="max-height: 160px;" />',
                obj.reference_image.url,
            )
        return "—"

    reference_preview.short_description = "Превью эталона"


@admin.register(TrafficLight)
class TrafficLightAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "camera",
        "number",
        "kind",
        "mount",
        "is_active",
        "tolerance_k",
        "conf",
        "created_at",
    )
    list_filter = (
        "kind",
        "mount",
        "is_active",
        "camera",
    )
    search_fields = (
        "camera__address",
        "number",
    )
