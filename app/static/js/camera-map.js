(() => {
    "use strict";

    const mapElement = document.getElementById("camera-map");
    if (!mapElement) return;

    const statusElement = document.getElementById("camera-map-status");
    const endpoint = mapElement.dataset.endpoint;

    if (!window.L) {
        if (statusElement) {
            statusElement.textContent =
                "Не удалось загрузить библиотеку карты. Проверьте подключение к интернету.";
        }
        return;
    }

    const map = L.map(mapElement, {
        preferCanvas: true,
        worldCopyJump: true,
        zoomControl: true,
    }).setView([20, 0], 2);

    map.attributionControl.setPrefix('');

    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        referrerPolicy: "strict-origin-when-cross-origin",
        updateWhenIdle: true,
        keepBuffer: 1,
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(map);

    const markers = L.layerGroup().addTo(map);
    const cameraRenderer = L.canvas();

    let requestController = null;
    let debounceHandle = null;
    let requestNumber = 0;
    let unlocatedCount = 0;

    function setStatus(message) {
        if (statusElement) {
            statusElement.textContent = message;
        }
    }

    function normalizeLongitude(value) {
        return ((value + 180) % 360 + 360) % 360 - 180;
    }

    function makeCameraPopup(camera) {
        const wrapper = document.createElement("div");

        const title = document.createElement("strong");
        title.textContent = `Камера №${camera.id}`;

        const address = document.createElement("div");
        address.textContent = camera.address;
        address.className = "camera-popup-address";

        const state = document.createElement("div");
        state.textContent = camera.active ? "Активна" : "Отключена";
        state.className = camera.active
            ? "camera-popup-active"
            : "camera-popup-inactive";

        const link = document.createElement("a");
        link.href = camera.detail_url;
        link.textContent = "Открыть камеру";
        link.className = "text-link camera-popup-link";

        wrapper.append(title, address, state, link);

        return wrapper;
    }

    function renderFeatures(features) {
        markers.clearLayers();

        for (const feature of features) {
            const position = [
                feature.latitude,
                feature.longitude
            ];

            if (feature.kind === "camera") {
                const marker = L.circleMarker(position, {
                    radius: 8,
                    color: feature.active ? "#15803d" : "#64748b",
                    weight: 2,
                    fillColor: feature.active ? "#22c55e" : "#94a3b8",
                    fillOpacity: 0.9,
                    renderer: cameraRenderer,
                });

                marker.bindPopup(makeCameraPopup(feature));
                markers.addLayer(marker);

                continue;
            }

            const icon = L.divIcon({
                className: "camera-cluster-icon-wrap",
                html: `<span class="camera-cluster-icon">${Number(feature.count).toLocaleString("ru-RU")}</span>`,
                iconSize: [42, 42],
                iconAnchor: [21, 21],
            });

            const marker = L.marker(position, { icon });

            marker.on("click", () => {
                const currentZoom = map.getZoom();

                if (currentZoom < 18) {
                    map.setView(
                        position,
                        Math.min(currentZoom + 2, 18)
                    );
                } else {
                    marker
                        .bindPopup(`Камер в этой группе: ${feature.count}`)
                        .openPopup();
                }
            });

            markers.addLayer(marker);
        }
    }

    async function loadSummary() {
        try {
            const response = await fetch(`${endpoint}?summary=1`, {
                headers: {
                    "X-Requested-With": "XMLHttpRequest",
                },
            });

            if (!response.ok) {
                throw new Error(
                    "Не удалось получить список координат камер."
                );
            }

            const summary = await response.json();

            const located = Number(summary.located_count || 0);
            const unlocated = Number(summary.unlocated_count || 0);

            unlocatedCount = unlocated;

            const prefix = `Координаты указаны у ${located} камер`;

            const suffix = unlocated
                ? `. Без местоположения: ${unlocated}. Укажите координаты в настройках этих камер.`
                : ".";

            setStatus(prefix + suffix);

            if (summary.bounds) {
                const south = Number(summary.bounds.south);
                const north = Number(summary.bounds.north);
                const west = Number(summary.bounds.west);
                const east = Number(summary.bounds.east);

                if (south === north && west === east) {
                    map.setView([south, west], 15);
                } else {
                    map.fitBounds(
                        [[south, west], [north, east]],
                        {
                            padding: [28, 28],
                            maxZoom: 14,
                        }
                    );
                }
            }

            window.requestAnimationFrame(() => {
                map.invalidateSize();
            });

            scheduleViewportLoad();

        } catch (error) {
            setStatus(
                error.message || "Не удалось загрузить карту камер."
            );
        }
    }

    async function loadViewport() {
        if (requestController) {
            requestController.abort();
        }

        requestController = new AbortController();

        const currentRequest = ++requestNumber;
        const bounds = map.getBounds();

        const rawWest = bounds.getWest();
        const rawEast = bounds.getEast();

        const coversWorld = rawEast - rawWest >= 360;

        const west = coversWorld
            ? -180
            : normalizeLongitude(rawWest);

        const east = coversWorld
            ? 180
            : normalizeLongitude(rawEast);

        const params = new URLSearchParams({
            south: Math.max(-90, bounds.getSouth()).toFixed(6),
            north: Math.min(90, bounds.getNorth()).toFixed(6),
            west: west.toFixed(6),
            east: east.toFixed(6),
            zoom: String(map.getZoom()),
        });

        // Если область пересекает линию перемены дат,
        // используем всю ширину карты.
        if (west >= east) {
            params.set("west", "-180");
            params.set("east", "180");
        }

        try {
            const response = await fetch(
                `${endpoint}?${params.toString()}`,
                {
                    signal: requestController.signal,
                    headers: {
                        "X-Requested-With": "XMLHttpRequest",
                    },
                }
            );

            if (!response.ok) {
                throw new Error(
                    "Не удалось обновить маркеры карты."
                );
            }

            const data = await response.json();

            if (currentRequest !== requestNumber) {
                return;
            }

            renderFeatures(data.features || []);

            const count = Number(data.camera_count || 0);
            const markerCount = (data.features || []).length;

            if (count) {
                setStatus(
                    `В текущей области: ${count} камер, отображается ${markerCount} маркеров и групп.` +
                    `${unlocatedCount ? ` Без координат: ${unlocatedCount}.` : ""}`
                );
            } else if (!Number.isNaN(count)) {
                setStatus(
                    `В текущей области камер нет. Переместите карту или измените масштаб.` +
                    `${unlocatedCount ? ` Без координат: ${unlocatedCount}.` : ""}`
                );
            }

        } catch (error) {
            if (error.name !== "AbortError") {
                setStatus(
                    error.message || "Ошибка загрузки камер на карте."
                );
            }
        }
    }

    function scheduleViewportLoad() {
        window.clearTimeout(debounceHandle);

        debounceHandle = window.setTimeout(
            loadViewport,
            180
        );
    }

    map.on("moveend", scheduleViewportLoad);
    map.on("zoomend", scheduleViewportLoad);

    loadSummary();
})();
