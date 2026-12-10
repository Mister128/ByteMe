from django.test import SimpleTestCase

from .models import Shot


class ShotResultTests(SimpleTestCase):
    def test_top_level_comparator_code_is_used(self):
        result = {
            "code": "WARNING",
            "camera": {"code": "WARNING"},
            "objects": [{"code": "OK"}],
        }

        self.assertEqual(
            Shot.worst_result_code(result),
            Shot.ResultCode.WARNING,
        )

    def test_error_has_higher_priority_than_warning(self):
        result = {
            "camera": {"code": "WARNING"},
            "objects": [
                {"code": "OK"},
                {"code": "ERROR"},
            ],
        }

        self.assertEqual(
            Shot.worst_result_code(result),
            Shot.ResultCode.ERROR,
        )
