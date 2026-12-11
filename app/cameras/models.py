import uuid
from pathlib import Path

from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.utils import timezone


def _get_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def camera_reference_path(instance, filename: str) -> str:
    """
    Путь для эталонного кадра камеры.

    Используется UUID, чтобы не зависеть от id до первого сохранения.
    При желании можно позже заменить на путь вида cameras/<id>/reference.*
    """
    ext = _get_extension(filename)
    return f"cameras/reference/{uuid.uuid4().hex}{ext}"


class Camera(models.Model):
    class CameraType(models.TextChoices):
        STATIC = "static", "Стационарная"
        SUSPENDED = "suspended", "Подвесная"

    address = models.CharField(
        "Адрес перекрёстка",
        max_length=255,
    )

    latitude = models.DecimalField(
        "Широта",
        max_digits=9,
        decimal_places=6,
        null=True,
        blank=True,
        validators=[MinValueValidator(-90), MaxValueValidator(90)],
        help_text="Координата точки установки камеры. Можно выбрать на карте.",
    )

    longitude = models.DecimalField(
        "Долгота",
        max_digits=9,
        decimal_places=6,
        null=True,
        blank=True,
        validators=[MinValueValidator(-180), MaxValueValidator(180)],
        help_text="Координата точки установки камеры. Можно выбрать на карте.",
    )

    type = models.CharField(
        "Тип камеры",
        max_length=20,
        choices=CameraType.choices,
        default=CameraType.STATIC,
    )

    reference_image = models.ImageField(
        "Эталонный кадр",
        upload_to=camera_reference_path,
        null=True,
        blank=True,
    )

    reference_created_at = models.DateTimeField(
        "Эталон сохранён",
        null=True,
        blank=True,
    )

    is_active = models.BooleanField(
        "Мониторится ли камера",
        default=True,
    )

    created_at = models.DateTimeField(
        "Создана",
        auto_now_add=True,
    )

    class Meta:
        db_table = "camera"
        verbose_name = "Камера"
        verbose_name_plural = "Камеры"
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["latitude", "longitude"], name="camera_lat_lon_idx"),
        ]

    def __str__(self) -> str:
        return self.address

    @property
    def has_location(self) -> bool:
        return self.latitude is not None and self.longitude is not None

    def save(self, *args, **kwargs):
        """
        Автоматически заполняет reference_created_at, если эталон появился.

        Если эталон удалён, очищает reference_created_at.
        Если эталон заменяется и нужно обновить время, можно перед сохранением
        вручную выставить reference_created_at=None.
        """
        if self.reference_image:
            if self.reference_created_at is None:
                self.reference_created_at = timezone.now()
        else:
            self.reference_created_at = None

        super().save(*args, **kwargs)

    def annotation_for_compare(self) -> dict:
        """
        Собирает annotation для compare().

        Важно:
        - используется camera.type как camera_type;
        - берутся только is_active=True объекты;
        - в objects[].id передаётся номер объекта на эталонном изображении.
        """
        objects = []

        traffic_lights = (
            self.traffic_lights
            .filter(is_active=True)
            .order_by("number")
        )

        for tl in traffic_lights:
            objects.append(
                {
                    "id": tl.number,
                    "number": tl.number,
                    "box": tl.box,
                    "polygon": tl.polygon,
                    "kind": tl.kind,
                    "mount": tl.mount,
                    "k": tl.tolerance_k,
                    "conf": tl.conf,
                }
            )

        return {
            "camera_id": self.id,
            "camera_type": self.type,
            "objects": objects,
            "ignored": [
                {"box": tl.box}
                for tl in self.traffic_lights.filter(is_active=False)
            ],
        }


class TrafficLight(models.Model):
    class Kind(models.TextChoices):
        CAR = "traffic_light_car", "Светофор для транспорта"
        PEDESTRIAN = "traffic_light_pedestrian", "Пешеходный светофор"

    class Mount(models.TextChoices):
        POLE = "pole", "Столб"
        SUSP = "susp", "Подвес"

    camera = models.ForeignKey(
        Camera,
        on_delete=models.CASCADE,
        related_name="traffic_lights",
        verbose_name="Камера",
    )

    number = models.PositiveIntegerField(
        "Номер объекта на эталонном кадре",
        help_text="Тот самый #n из detect.",
    )

    box = models.JSONField(
        "Box",
        default=list,
        help_text="Координаты в пикселях эталонного кадра: [x1, y1, x2, y2].",
    )

    polygon = models.JSONField(
        "Polygon",
        null=True,
        blank=True,
        help_text="Контур маски списком точек, если есть сегментация.",
    )

    kind = models.CharField(
        "Класс из модели",
        max_length=50,
        choices=Kind.choices,
    )

    mount = models.CharField(
        "Тип монтажа",
        max_length=10,
        choices=Mount.choices,
        default=Mount.POLE,
    )

    tolerance_k = models.FloatField(
        "Допуск качания",
        default=0.5,
        help_text="Для подвесных светофоров задаёт допустимое качание.",
    )

    is_active = models.BooleanField(
        "Включён в эталон",
        default=True,
        help_text="Если пользователь отклонил кандидата, можно выключить.",
    )

    conf = models.FloatField(
        "Уверенность модели при разметке",
        null=True,
        blank=True,
    )

    created_at = models.DateTimeField(
        "Создан",
        auto_now_add=True,
    )

    class Meta:
        db_table = "trafficlight"
        verbose_name = "Эталонный светофор"
        verbose_name_plural = "Эталонные светофоры"
        ordering = ["camera_id", "number"]
        constraints = [
            models.UniqueConstraint(
                fields=["camera", "number"],
                name="uniq_trafficlight_number_per_camera",
            ),
        ]

    def __str__(self) -> str:
        return f"Светофор #{self.number} камеры {self.camera_id}"
