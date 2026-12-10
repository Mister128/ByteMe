from django import forms

from .models import Camera


class CameraForm(forms.ModelForm):
    class Meta:
        model = Camera
        fields = ("address", "type", "is_active")
        widgets = {
            "address": forms.TextInput(attrs={
                "class": "form-control",
                "placeholder": "Например: проспект Ленина — улица Мира",
                "autocomplete": "street-address",
            }),
            "type": forms.Select(attrs={"class": "form-control"}),
            "is_active": forms.CheckboxInput(attrs={"class": "form-checkbox"}),
        }
        labels = {
            "address": "Адрес перекрёстка",
            "type": "Тип камеры",
            "is_active": "Участвует в мониторинге",
        }
