from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("monitoring", "0001_initial"),
    ]

    operations = [
        migrations.AlterField(
            model_name="shot",
            name="camera_shift",
            field=models.JSONField(
                blank=True,
                help_text="Вектор сдвига камеры [dx, dy] в пикселях.",
                null=True,
                verbose_name="Сдвиг камеры",
            ),
        ),
    ]
