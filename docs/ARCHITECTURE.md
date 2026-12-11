# Архитектура

Приложение использует Django 5.2, SQLite, Ultralytics YOLO, OpenCV, Tailwind CSS и Leaflet. Интерфейс формируется Django-шаблонами; JavaScript отвечает за карту, темы и настройку эталона.

## Компоненты

```mermaid
flowchart TD
    Browser["Браузер"] --> Cameras["cameras"]
    Browser --> Monitoring["monitoring"]
    Cameras --> ORM["Django ORM"]
    Monitoring --> ORM
    ORM --> DB[(SQLite)]
    Cameras --> Storage[(Файлы media)]
    Cameras --> Detector["detector.py"]
    Cameras --> Comparator["comparator.py"]
    Comparator --> Detector
    Detector --> Model["YOLO / best_segment.pt"]
    Browser --> Maps["Leaflet / OpenStreetMap"]
```

| Компонент    | Ответственность                                                             |
| ------------ | --------------------------------------------------------------------------- |
| `cameras`    | CRUD камер, карта, эталоны, редактирование допуска, запуск проверки         |
| `monitoring` | Модель кадра, журнал, статистика и подробные результаты                     |
| `ml_detect`  | Детекция, геометрическое сравнение и визуализация; не зависит от Django ORM |
| `core`       | Настройки, маршрутизация и подключение приложений                           |
| `theme`      | Исходники CSS и сборка Tailwind                                             |

`cameras.views.upload_shot_view()` вызывает ML-функции и сохраняет результат в модели `monitoring.Shot`. Представления `monitoring` читают уже сохранённые результаты, а не запускают модель заново.

## Модель данных

```mermaid
erDiagram
    CAMERA ||--o{ TRAFFIC_LIGHT : contains
    CAMERA ||--o{ SHOT : receives
    CAMERA {
        bigint id PK
        string address
        decimal latitude
        decimal longitude
        string type
        string reference_image
        datetime reference_created_at
        boolean is_active
        datetime created_at
    }
    TRAFFIC_LIGHT {
        bigint id PK
        bigint camera_id FK
        int number
        json box
        json polygon
        string kind
        string mount
        float tolerance_k
        boolean is_active
        float conf
        datetime created_at
    }
    SHOT {
        bigint id PK
        bigint camera_id FK
        string image
        string annotated_image
        string status
        string result_code
        json camera_shift
        json result
        text error
        datetime taken_at
        datetime created_at
        datetime processed_at
    }
```

Физические таблицы называются `camera`, `trafficlight` и `shots`. Связи с камерой используют `CASCADE`. Номер светофора уникален в пределах одной камеры. Разметка и метрики хранятся в JSON-полях, изображения — в файловом хранилище; SQLite хранит пути к ним.

## Настройка эталона

```mermaid
sequenceDiagram
    actor User as Оператор
    participant Web as cameras
    participant ML as detector
    participant Media as Файлы
    participant DB as ORM / сессия
    User->>Web: Загрузить эталон
    Web->>ML: detect_reference
    ML-->>Web: Детекции и изображение
    Web->>Media: Сохранить временный кадр
    Web->>DB: Сохранить путь и детекции в сессии
    Web-->>User: Кандидаты и превью
    User->>Web: Выбрать объекты и сохранить
    Web->>Web: Проверить выбор и типы крепления
    Web->>Media: Сохранить исходный эталон
    Web->>DB: Обновить камеру и разметку
    Web->>Media: Удалить старый эталон и черновик
    Web-->>User: Перенаправление на страницу камеры
```

- В сессии хранится путь к временному изображению и список детекций, а не сами байты фотографии. После успешного сохранения черновик удаляется; новый успешный черновик заменяет предыдущий.
- Выбранные кандидаты становятся активными `TrafficLight`, отклонённые сохраняются неактивными. `Camera.annotation_for_compare()` собирает `objects` и `ignored` для алгоритма.
- Новый эталон заменяет записи светофоров, но не удаляет историю проверок.
- Допуск активного подвесного светофора можно обновить отдельным POST-запросом без изменения эталона. Сервер проверяет принадлежность камере, крепление и диапазон `0.05–2.0`.

## Проверка нового кадра

```mermaid
flowchart TD
    Upload["Загрузка кадра"] --> Valid{"Камера активна, эталон и входные данные корректны?"}
    Valid -->|Нет| Reject["Сообщение об ошибке"]
    Valid -->|Да| Processing["Создать Shot: processing"]
    Processing --> Normalize["Привести кадр к размеру эталона"]
    Normalize --> Compare["compare: детекция и сравнение"]
    Compare --> Draw["draw_result: разметка"]
    Draw --> Done["Shot: done, сохранить результат и изображение"]
    Normalize -.-> Failed["Shot: failed, сохранить ошибку"]
    Compare -.-> Failed
    Draw -.-> Failed
    Done --> Detail["Страница проверки"]
    Failed --> Detail
```

Обработка выполняется синхронно в POST-запросе. Статус обработки (`new`, `processing`, `done`, `failed`) отличается от результата анализа (`OK`, `WARNING`, `ERROR`). Итоговый код определяется по максимальной серьёзности результата камеры и объектов. Сбой обработки не является обнаруженной неисправностью светофора.

## Маршруты

| Метод      | URL                                          | Назначение                               |
| ---------- | -------------------------------------------- | ---------------------------------------- |
| GET        | `/`                                          | Мониторинг; `status`, `camera` — фильтры |
| GET        | `/<pk>/`                                     | Подробности проверки                     |
| GET        | `/cameras/`                                  | Список и карта; `page` — страница        |
| GET        | `/cameras/map-data/`                         | JSON карты                               |
| GET / POST | `/cameras/add/`                              | Создание камеры                          |
| GET        | `/cameras/<pk>/`                             | Страница камеры                          |
| GET / POST | `/cameras/<pk>/edit/`                        | Настройки камеры                         |
| POST       | `/cameras/<pk>/delete/`                      | Удаление камеры                          |
| POST       | `/cameras/<pk>/reference/detect/`            | Распознавание эталона                    |
| POST       | `/cameras/<pk>/reference/save/`              | Сохранение эталона                       |
| POST       | `/cameras/<pk>/lights/<light_pk>/tolerance/` | Изменение допуска                        |
| POST       | `/cameras/<pk>/shots/upload/`                | Загрузка и проверка кадра                |
| GET / POST | `/admin/`                                    | Административный интерфейс               |

POST-формы используют CSRF-защиту. Распознавание и подтверждение эталона возвращают JSON, обычные формы используют перенаправления. Отдельного API `ml_detect` нет.

## Карта и интерфейс

Список камер содержит до 24 записей на страницу, подробности камеры — до 8 последних проверок, журнал — до 100 проверок после фильтрации. Сводка карты (`summary=1`) возвращает границы и количество камер с координатами и без них. При перемещении карты клиент передаёт `south`, `north`, `west`, `east`, `zoom`; предыдущий запрос отменяется. Сервер группирует камеры видимой области по сетке 24 × 24. При приближении группы разделяются. Камеры без координат в карте не участвуют. Leaflet и тайлы OpenStreetMap загружаются извне.

Все исходные стили находятся в `app/theme/static_src/src/`:

| Файл             | Назначение                           |
| ---------------- | ------------------------------------ |
| `styles.css`     | Импорты и настройка Tailwind         |
| `themes.css`     | Цветовые переменные                  |
| `layout.css`     | Шапка и структура страниц            |
| `components.css` | Общие компоненты, формы и индикаторы |
| `cameras.css`    | Камеры и эталоны                     |
| `monitoring.css` | Мониторинг                           |
| `responsive.css` | Адаптивность                         |
| `animations.css` | Анимации                             |

Результат сборки: `app/theme/static/css/dist/styles.css`. Общий шаблон подключает его через `{% tailwind_css %}`. Настройки светлой/тёмной темы и зелёного/синего акцента хранятся в `localStorage`.

## Развёртывание

```mermaid
flowchart LR
    Browser["Браузер"] --> Nginx["Nginx / 127.0.0.1:8080"]
    Nginx --> App["Gunicorn + Django / app:8000"]
    App --> DB[(database)]
    App --> Media[(media)]
    App --> Static[(staticfiles)]
    App --> Weights["/models/best_segment.pt"]
    Nginx --> Media
    Nginx --> Static
```

Docker Compose запускает `app` и `nginx`. Gunicorn использует один worker и два потока; тайм-аут обработки — 300 секунд. Nginx читает тома `media` и `staticfiles` в режиме только для чтения. При старте приложения выполняются миграции и обновление статики. База и изображения сохраняются при пересоздании контейнеров.

## Известные ограничения реализации

- Нет отдельной фоновой очереди, видеопотоков и автоматических уведомлений.
- Пользовательские страницы и маршруты не требуют авторизации; админка защищена стандартным механизмом Django.
- Удаление камеры каскадно удаляет записи светофоров и проверок из БД, но отдельная очистка связанных файлов не реализована. GET-ветка удаления ссылается на отсутствующий в архиве шаблон подтверждения; штатная кнопка отправляет POST.
- Результаты проверок сохраняются без отдельной версии эталона или снимка всех настроек на момент проверки.
- Развёртывание на публичном адресе требует отдельной настройки HTTPS, доступа и резервных копий.
