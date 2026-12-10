import uuid
from pathlib import Path

from django.db import models
from django.utils import timezone

from cameras.models import Camera


def _get_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def shot_image_path(instance, filename: str) -> str:
    ext = _get_extension(filename)
    return f"shots/camera_{instance.camera_id}/{uuid.uuid4().hex}{ext}"


def shot_annotated_path(instance, filename: str) -> str:
    ext = _get_extension(filename)
    return f"shots/camera_{instance.camera_id}/annotated/{uuid.uuid4().hex}{ext}"


class Shot(models.Model):
    class Status(models.TextChoices):
        NEW = "new", "Новый"
        PROCESSING = "processing", "В обработке"
        DONE = "done", "Обработан"
        FAILED = "failed", "Ошибка"

    class ResultCode(models.TextChoices):
        OK = "OK", "OK"
        WARNING = "WARNING", "Warning"
        ERROR = "ERROR", "Error"

    CODE_PRIORITY = {
        ResultCode.OK: 0,
        ResultCode.WARNING: 1,
        ResultCode.ERROR: 2,
    }

    camera = models.ForeignKey(
        Camera,
        on_delete=models.CASCADE,
        related_name="shots",
        verbose_name="Камера",
    )

    image = models.ImageField(
        "Исходный кадр",
        upload_to=shot_image_path,
    )

    taken_at = models.DateTimeField(
        "Время съёмки",
        null=True,
        blank=True,
        help_text="Может быть взято из имени файла или из запроса.",
    )

    created_at = models.DateTimeField(
        "Поступил на сервер",
        auto_now_add=True,
    )

    status = models.CharField(
        "Статус обработки",
        max_length=20,
        choices=Status.choices,
        default=Status.NEW,
    )

    result_code = models.CharField(
        "Худший код по кадру",
        max_length=10,
        choices=ResultCode.choices,
        null=True,
        blank=True,
    )

    camera_shift = models.JSONField(
        "Сдвиг камеры",
        null=True,
        blank=True,
        help_text="Вектор сдвига камеры [dx, dy] в пикселях.",
    )

    result = models.JSONField(
        "Полный результат compare()",
        null=True,
        blank=True,
        help_text="objects с code, subtype, reason, box, metrics и т.д.",
    )

    annotated_image = models.ImageField(
        "Кадр с разметкой",
        upload_to=shot_annotated_path,
        null=True,
        blank=True,
        help_text="Результат draw_result().",
    )

    error = models.TextField(
        "Текст ошибки",
        null=True,
        blank=True,
    )

    processed_at = models.DateTimeField(
        "Обработка завершена",
        null=True,
        blank=True,
    )

    class Meta:
        db_table = "shots"
        verbose_name = "Кадр проверки"
        verbose_name_plural = "Кадры проверки"
        ordering = ["-created_at"]
        indexes = [
            models.Index(
                fields=["camera", "created_at"],
                name="idx_shots_camera_created_at",
            ),
            models.Index(
                fields=["result_code"],
                name="idx_shots_result_code",
            ),
        ]

    def __str__(self) -> str:
        return f"Кадр {self.id} камеры {self.camera_id}"

    @staticmethod
    def worst_result_code(result: dict | None) -> str | None:
        """
        Возвращает худший код по результату.

        Приоритет:
        OK < WARNING < ERROR

        Если compare() уже возвращает result_code, используется он.
        Иначе код вычисляется по objects[].code.
        """
        if not isinstance(result, dict):
            return None

        # comparator.compare() возвращает общий код в поле "code".
        # Старые/внешние интеграции могут передавать "result_code".
        direct_code = result.get("result_code") or result.get("code")
        if direct_code in Shot.CODE_PRIORITY:
            return direct_code

        codes = []
        camera_block = result.get("camera", {})
        if isinstance(camera_block, dict):
            camera_code = camera_block.get("code")
            if camera_code in Shot.CODE_PRIORITY:
                codes.append(camera_code)

        for obj in result.get("objects", []):
            if not isinstance(obj, dict):
                continue

            code = obj.get("code")
            if code in Shot.CODE_PRIORITY:
                codes.append(code)

        if not codes:
            return Shot.ResultCode.OK

        return max(
            codes,
            key=lambda code: Shot.CODE_PRIORITY[code],
        )

    def apply_compare_result(self, result: dict) -> None:
        """
        Сохраняет результат compare() в кадр.

        Ожидается, что результат содержит:
        - result_code или objects[].code;
        - camera.shift или camera_shift.
        """
        self.result = result
        self.status = Shot.Status.DONE
        self.error = None
        self.processed_at = timezone.now()
        self.result_code = self.worst_result_code(result)

        camera_block = result.get("camera", {}) if isinstance(result, dict) else {}
        if not isinstance(camera_block, dict):
            camera_block = {}

        shift = camera_block.get("shift")

        if shift is None and isinstance(result, dict):
            shift = result.get("camera_shift")

        self.camera_shift = shift
        self.save()

    def mark_failed(self, error_text: str) -> None:
        """
        Помечает кадр как упавший во время обработки.
        """
        self.status = Shot.Status.FAILED
        self.error = error_text
        self.processed_at = timezone.now()
        self.save()
