from django import forms

from .models import Camera


class TrafficLightToleranceForm(forms.Form):
    tolerance_k = forms.FloatField(min_value=0.05, max_value=2.0)


class CameraForm(forms.ModelForm):
    class Meta:
        model = Camera
        fields = ("address", "latitude", "longitude", "type", "is_active")
        widgets = {
            "address": forms.TextInput(attrs={
                "class": "form-control",
                "placeholder": "Например: проспект Ленина — улица Мира",
                "autocomplete": "street-address",
            }),
            "latitude": forms.NumberInput(attrs={
                "class": "form-control",
                "step": "0.000001",
                "min": "-90",
                "max": "90",
                "placeholder": "Например, 55.751244",
                "inputmode": "decimal",
            }),
            "longitude": forms.NumberInput(attrs={
                "class": "form-control",
                "step": "0.000001",
                "min": "-180",
                "max": "180",
                "placeholder": "Например, 37.618423",
                "inputmode": "decimal",
            }),
            "type": forms.Select(attrs={"class": "form-control"}),
            "is_active": forms.CheckboxInput(attrs={"class": "form-checkbox"}),
        }
        labels = {
            "address": "Адрес перекрёстка",
            "latitude": "Широта",
            "longitude": "Долгота",
            "type": "Тип камеры",
            "is_active": "Участвует в мониторинге",
        }

    def clean(self):
        cleaned_data = super().clean()
        latitude = cleaned_data.get("latitude")
        longitude = cleaned_data.get("longitude")

        if latitude is not None and longitude is None:
            self.add_error("longitude", "Укажите долготу или выберите точку на карте.")
        elif longitude is not None and latitude is None:
            self.add_error("latitude", "Укажите широту или выберите точку на карте.")

        return cleaned_data
