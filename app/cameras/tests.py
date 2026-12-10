import json
import tempfile
from unittest.mock import patch

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from ml_detect.detector import to_jpeg

from .models import Camera, TrafficLight


def make_image():
    return np.full((160, 240, 3), 90, dtype=np.uint8)


class CameraWorkflowTests(TestCase):
    def setUp(self):
        self.camera = Camera.objects.create(
            address="Тестовый перекрёсток",
            type=Camera.CameraType.STATIC,
        )

    def test_camera_list_uses_database(self):
        response = self.client.get(reverse("cameras:index"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Тестовый перекрёсток")
        self.assertNotContains(response, "Перекрёсток № 2")

    def test_camera_can_be_created_from_interface(self):
        response = self.client.post(reverse("cameras:create"), {
            "address": "Новый перекрёсток",
            "type": Camera.CameraType.SUSPENDED,
            "is_active": "on",
        })

        self.assertEqual(response.status_code, 302)
        self.assertTrue(
            Camera.objects.filter(address="Новый перекрёсток").exists()
        )

    def test_annotation_uses_number_and_suspension_tolerance(self):
        TrafficLight.objects.create(
            camera=self.camera,
            number=4,
            box=[10, 20, 40, 90],
            polygon=[[10, 20], [40, 20], [40, 90], [10, 90]],
            kind=TrafficLight.Kind.PEDESTRIAN,
            mount=TrafficLight.Mount.SUSP,
            tolerance_k=0.8,
        )

        annotation = self.camera.annotation_for_compare()
        item = annotation["objects"][0]

        self.assertEqual(item["id"], 4)
        self.assertEqual(item["k"], 0.8)
        self.assertEqual(item["mount"], "susp")

    @override_settings(TL_MAX_UPLOAD_BYTES=5 * 1024 * 1024)
    def test_reference_detection_and_confirmation_save_real_data(self):
        image_bytes = to_jpeg(make_image())
        upload = SimpleUploadedFile(
            "reference.jpg", image_bytes, content_type="image/jpeg"
        )
        detections = [{
            "id": 1,
            "box": [20, 20, 60, 120],
            "conf": 0.91,
            "cls": 0,
            "name": "traffic_light_pedestrian",
            "polygon": [[20, 20], [60, 20], [60, 120], [20, 120]],
        }]

        with tempfile.TemporaryDirectory() as media_dir:
            with override_settings(MEDIA_ROOT=media_dir):
                with patch(
                    "cameras.views.detect_reference",
                    return_value=(make_image(), detections),
                ):
                    response = self.client.post(
                        reverse("cameras:detect_reference", args=[self.camera.pk]),
                        {"image": upload},
                    )

                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    response.json()["detections"][0]["id"],
                    1,
                )

                response = self.client.post(
                    reverse("cameras:save_reference", args=[self.camera.pk]),
                    {
                        "selected_objects": json.dumps([{
                            "id": 1,
                            "mount": "susp",
                            "tolerance_k": 0.75,
                        }]),
                        "camera_type": "static",
                    },
                )

                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json()["ok"])

                self.camera.refresh_from_db()
                light = self.camera.traffic_lights.get()

                self.assertTrue(self.camera.reference_image)
                self.assertEqual(self.camera.type, Camera.CameraType.STATIC)
                self.assertEqual(light.number, 1)
                self.assertEqual(light.kind, TrafficLight.Kind.PEDESTRIAN)
                self.assertEqual(light.mount, TrafficLight.Mount.SUSP)
                self.assertEqual(light.tolerance_k, 0.75)

    def test_new_frame_is_saved_with_comparison_result(self):
        image_bytes = to_jpeg(make_image())

        result = {
            "code": "WARNING",
            "camera": {
                "type": "static",
                "shift": [3.0, 1.0],
                "source": "consensus",
                "code": "WARNING",
                "subtype": "CAMERA_SHIFT",
            },
            "objects": [{
                "id": 1,
                "det_id": 1,
                "code": "OK",
                "subtype": None,
                "reason": "",
                "box": [20, 20, 60, 120],
                "metrics": {"disp": 0.0, "angle": 0.0},
            }],
        }

        with tempfile.TemporaryDirectory() as media_dir:
            with override_settings(MEDIA_ROOT=media_dir):
                self.camera.reference_image.save(
                    "reference.jpg",
                    SimpleUploadedFile(
                        "reference.jpg",
                        image_bytes,
                        content_type="image/jpeg",
                    ),
                )
                TrafficLight.objects.create(
                    camera=self.camera,
                    number=1,
                    box=[20, 20, 60, 120],
                    kind=TrafficLight.Kind.CAR,
                    mount=TrafficLight.Mount.POLE,
                )

                with patch("cameras.views.compare", return_value=result), patch(
                    "cameras.views.draw_result", return_value=make_image()
                ):
                    response = self.client.post(
                        reverse("cameras:upload_shot", args=[self.camera.pk]),
                        {"image": SimpleUploadedFile(
                            "current.jpg",
                            image_bytes,
                            content_type="image/jpeg",
                        )},
                    )

                self.assertEqual(response.status_code, 302)
                shot = self.camera.shots.get()
                self.assertEqual(shot.status, "done")
                self.assertEqual(shot.result_code, "WARNING")
                self.assertTrue(shot.annotated_image)
