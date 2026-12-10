# Модуль ml_detect: что умеет и как звать

Модуль делает две вещи:

1. **Находит светофоры на картинке.** Загружаешь фото перекрёстка, получаешь обратно это же фото с рамками и номерами, плюс список найденных объектов в JSON. Это нужно, чтобы пользователь выбрал, какие светофоры взять за эталон.
2. **Сравнивает новое фото с эталоном.** Загружаешь эталонное фото, сохранённую разметку и свежий кадр с той же камеры. Получаешь статус на каждый светофор: всё хорошо, подозрительно или поломка. Плюс можешь получить картинку, где проблемные светофоры обведены и подписаны.

Модуль ничего не сохраняет на диск, не печатает в консоль и не лезет в базу. Только функции: дал данные, получил результат. Хранение целиком на стороне сервера.

## Где лежит

```
app/ml_detect/
    detector.py      # поиск светофоров (шаг 1)
    comparator.py    # сравнение с эталоном (шаг 2)
    model/best_segment.pt   # файл модели, 125 МБ, в git не лежит
```

Веса модели нужно положить в `ml_detect/model/` вручную, файлом с флешки или из облака. Без него функции упадут при первом вызове.

## Шаг 1. Найти светофоры на эталонном фото

```python
from ml_detect.detector import detect_reference, to_jpeg

annotated, objects = detect_reference(image)
```

**Что передать в `image`:** байты файла (`request.FILES["image"].read()`), путь к файлу, или уже открытую картинку (numpy / PIL). Всё переваривает само.

**Что вернётся:**

- `annotated` — картинка с рамками, номерами и подписями. Чтобы отдать её по HTTP: `to_jpeg(annotated)` даст готовые JPEG-байты.
- `objects` — список словарей, готов для `JsonResponse`:

```json
[
  {
    "id": 1,
    "box": [812, 240, 846, 318],
    "conf": 0.87,
    "cls": 0,
    "name": "traffic_light_car",
    "polygon": [[812, 244], [815, 240], ...]
  }
]
```

| Поле | Простыми словами |
|---|---|
| `id` | номер объекта. Тот же номер нарисован на картинке, чтобы пользователь мог сказать «беру первый и третий» |
| `box` | прямоугольник объекта: x левого края, y верхнего, x правого, y нижнего, в пикселях |
| `conf` | насколько модель уверена, от 0 до 1 |
| `cls`, `name` | тип: автомобильный или пешеходный светофор |
| `polygon` | точный контур объекта списком точек. Нужен для шага 2, сохраняй его |

## Что сервер должен сохранить между шагами

Пользователь посмотрел картинку, отметил нужные номера, указал тип камеры и тип крепления каждого светофора. Сервер собирает из выбранных объектов JSON и кладёт в базу:

```json
{
  "camera_type": "static",
  "objects": [
    {
      "id": 1,
      "box": [812, 240, 846, 318],
      "polygon": [[812, 244], ...],
      "mount": "pole",
      "k": 0.5
    }
  ]
}
```

| Поле | Простыми словами |
|---|---|
| `camera_type` | `"static"` камера на жёсткой опоре, `"suspended"` подвесная, может качаться |
| `mount` | `"pole"` светофор на столбе, `"susp"` висит на тросе |
| `k` | запас на качание для подвесного. 0.5 значит «разрешаю смещаться на половину своего размера, это ветер, не поломка». Можно не передавать, будет 0.5 |

`id`, `box`, `polygon` берутся из ответа шага 1 без изменений. `mount` и `k` добавляет пользователь через интерфейс.

Само эталонное фото тоже храни (файлом или в BLOB), оно понадобится на шаге 2.

## Шаг 2. Сравнить свежий кадр с эталоном

```python
from ml_detect.comparator import compare, draw_result

result = compare(reference_photo, annotation_from_db, new_frame)
```

**Что передать:**

1. `reference_photo` — эталонное фото (байты, путь, что угодно). Нужно, чтобы модуль мог понять, сдвинулась ли камера.
2. `annotation_from_db` — тот самый JSON из базы.
3. `new_frame` — свежий кадр с той же камеры.

Важно: оба фото с одной камеры. Сравнивать кадры разных перекрёстков бессмысленно, модуль это не проверяет.

**Что вернётся:** словарь, готов для `JsonResponse`:

```json
{
  "code": "ERROR",
  "camera": {
    "type": "static",
    "shift": [15.0, 10.0],
    "source": "consensus",
    "code": "WARNING",
    "subtype": "CAMERA_SHIFT"
  },
  "objects": [
    {
      "id": 1,
      "det_id": 2,
      "code": "OK",
      "subtype": null,
      "reason": "",
      "box": [815, 242, 849, 320],
      "metrics": {"disp": 1.2, "angle": 0.5, "frac": 0.03, ...}
    },
    {
      "id": 2,
      "det_id": null,
      "code": "ERROR",
      "subtype": "NOT_FOUND",
      "reason": "объект отсутствует на кадре",
      "box": [1000, 240, 1040, 330],
      "metrics": {}
    }
  ]
}
```

### Как читать результат

`code` наверху — худший статус по всему кадру. Удобно для списка камер: горит красным, если хоть где-то ERROR.

`camera` — что произошло с камерой целиком. Если `shift` не null, камера сдвинулась. Для подвесной камеры это не тревога (модуль сам вычтет сдвиг и не будет поднимать ложные поломки). Для статичной это WARNING.

`objects` — по одной записи на каждый светофор:

| Поле | Простыми словами |
|---|---|
| `id` | номер из эталонной разметки. null значит «новый объект, которого в эталоне не было» |
| `code` | вердикт: `OK`, `WARNING` или `ERROR` |
| `subtype` | что именно случилось, машинный код (таблица ниже). null если всё хорошо |
| `reason` | человеческое объяснение, показывай пользователю как есть |
| `box` | где объект на новом кадре |
| `metrics` | числа для отладки и графиков: смещение в пикселях, угол наклона в градусах и прочее. Показывать не обязательно |

### Значение статусов

| Статус | Смысл | Действие |
|---|---|---|
| `OK` | всё в порядке | ничего |
| `WARNING` | отличие есть, но скорее естественное: качание на ветру, лёгкий наклон, сдвиг камеры | показать жёлтым, бригаду не слать |
| `ERROR` | похоже на поломку | показать красным, отправить сообщение |

### Подтипы (subtype)

| Код | По-русски |
|---|---|
| `WIND_SWAY` | качается на ветру (warning) |
| `TILT_MINOR` | слегка наклонён (warning) |
| `SHIFT_MINOR` | немного сместился (warning) |
| `CAMERA_SHIFT` | сдвинулась камера (warning) |
| `TILT` | наклон (error) |
| `ROTATION` | развёрнут, в том числе на 90 градусов (error) |
| `BROKEN` | сломан, изменилась форма корпуса (error) |
| `TYPE_CHANGE` | изменились пропорции, похоже заменили на другой тип (error) |
| `MOVED` | перемещён за пределы допустимого (error) |
| `NOT_FOUND` | не найден. Всегда с причиной в `reason`: перекрыт, темно, размыто или демонтирован (error) |
| `NEW_OBJECT` | на кадре появился светофор, которого не было в эталоне (error) |

Если заказчик захочет другое соответствие кодов и статусов (например, «не найден» считать не тревогой), это меняется одной строкой в словаре `CODES` в начале `comparator.py`. Логику трогать не нужно.

### Картинка с разметкой

```python
picture = draw_result(new_frame, result)
jpeg_bytes = to_jpeg(picture)
```

Рисует прямо из результата сравнения, повторно ничего не ищет. Зелёные рамки OK, жёлтые WARNING, красные ERROR, рядом подпись с кодом. Пропавший объект рисуется пунктиром на эталонном месте.

## Готовые вьюхи

```python
# ml_detect/views.py
import json
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from .detector import detect_reference, to_jpeg
from .comparator import compare, draw_result


@csrf_exempt
@require_POST
def detect_view(request):
    """Шаг 1. POST multipart, поле image.
    ?format=json только список, ?format=image только картинка,
    по умолчанию оба (картинка в base64)."""
    import base64
    if "image" not in request.FILES:
        return JsonResponse({"error": "нужно поле image"}, status=400)
    try:
        vis, dets = detect_reference(request.FILES["image"].read())
    except (ValueError, TypeError) as e:
        return JsonResponse({"error": str(e)}, status=400)
    fmt = request.GET.get("format", "both")
    if fmt == "json":
        return JsonResponse({"detections": dets})
    if fmt == "image":
        return HttpResponse(to_jpeg(vis), content_type="image/jpeg")
    return JsonResponse({
        "detections": dets,
        "image_base64": base64.b64encode(to_jpeg(vis)).decode()})


@csrf_exempt
@require_POST
def compare_view(request):
    """Шаг 2. POST multipart: reference, frame, annotation (JSON-строкой).
    ?format=image вернёт размеченную картинку вместо JSON."""
    if "reference" not in request.FILES or "frame" not in request.FILES:
        return JsonResponse({"error": "нужны поля reference и frame"}, status=400)
    try:
        annotation = json.loads(request.POST.get("annotation", ""))
    except json.JSONDecodeError:
        return JsonResponse({"error": "annotation должен быть JSON"}, status=400)
    frame_bytes = request.FILES["frame"].read()
    try:
        result = compare(request.FILES["reference"].read(), annotation, frame_bytes)
    except (ValueError, TypeError) as e:
        return JsonResponse({"error": str(e)}, status=400)
    if request.GET.get("format") == "image":
        return HttpResponse(to_jpeg(draw_result(frame_bytes, result)),
                            content_type="image/jpeg")
    return JsonResponse(result)
```

```python
# ml_detect/urls.py
from django.urls import path
from . import views

urlpatterns = [
    path("detect/", views.detect_view),
    path("compare/", views.compare_view),
]
```

Подключение в `core/urls.py`: `path("api/ml/", include("ml_detect.urls"))`.

## Что важно знать

- **Первый вызов медленный.** Модель грузится в память один раз при первом обращении, это несколько секунд. Дальше каждый кадр обрабатывается быстро. Если хочешь без задержки на первом запросе, прогрей при старте сервера.
- **Модель живёт в памяти процесса.** При нескольких воркерах gunicorn у каждого будет своя копия, это нормально. Внутри одного процесса вызовы защищены замком, из разных потоков звать можно.
- **Ошибки входа.** Битый файл или неверный тип дают `ValueError` или `TypeError` с текстом. Во вьюхах выше они уже превращаются в ответ 400.
- **Видео не нужно.** Модуль работает с одиночными картинками. Кадры из видео, если понадобятся, нарезаешь ты и шлёшь по одному.
- **Настройки порогов** (что считать лёгким наклоном, а что поломкой) лежат в словаре `THRESHOLDS` в начале `comparator.py`. Можно переопределить на конкретный вызов: `compare(..., thresholds={"angle_alert": 25})`.
- **Тесты.** `py manage.py test ml_detect` из папки `app`. Проходят без модели и без torch, детекция в них подменяется заглушкой, так что у любого участника команды зелёные сразу после клона.

## Схема потока целиком

```
ЭТАЛОН (один раз на камеру):
фото -> POST /api/ml/detect/ -> картинка + список
пользователь выбирает объекты, типы -> сервер собирает annotation JSON
сервер сохраняет: фото эталона + annotation JSON

ПРОВЕРКА (каждый новый кадр):
новый кадр + фото эталона + annotation из базы -> POST /api/ml/compare/
-> статус на каждый светофор -> сервер пишет в журнал, шлёт сообщение при ERROR
-> картинка с разметкой: ?format=image или draw_result()
```
