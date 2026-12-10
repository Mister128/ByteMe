from django.db import models


def camera_image_path(instance, filename):
    return f'img/camera_{instance.id}/{filename}'


class Camera(models.Model):
    image = models.ImageField(
        'Image',
        upload_to=camera_image_path,
    )
    traffic_lights = models.JSONField(
        default=dict,
        blank=True,
    )

    def save(self, *args, **kwargs):
        if self.pk is None and self.image:
            saved_image = self.image
            self.image = None
            super().save(*args, **kwargs)
            self.image = saved_image
            kwargs.pop('force_insert', None)
        super().save(*args, **kwargs)
