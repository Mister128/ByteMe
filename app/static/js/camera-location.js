(() => {
    "use strict";

    const mapElement = document.getElementById("camera-location-map");

    if (!mapElement || !window.L) return;

    const latitudeInput = document.getElementById("id_latitude");
    const longitudeInput = document.getElementById("id_longitude");
    const clearButton = document.getElementById("camera-location-clear");

    if (!latitudeInput || !longitudeInput) return;

    const initialLatitude = Number(mapElement.dataset.latitude);
    const initialLongitude = Number(mapElement.dataset.longitude);

    const hasInitialPosition =
        mapElement.dataset.latitude !== ""
        && mapElement.dataset.longitude !== ""
        && Number.isFinite(initialLatitude)
        && Number.isFinite(initialLongitude);

    const map = L.map(mapElement).setView(
        hasInitialPosition
            ? [initialLatitude, initialLongitude]
            : [20, 0],

        hasInitialPosition ? 16 : 2
    );

    map.attributionControl.setPrefix('');

    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        referrerPolicy: "strict-origin-when-cross-origin",
        updateWhenIdle: true,
        keepBuffer: 1,
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(map);

    let marker = null;

    function writeCoordinates(latitude, longitude) {
        latitudeInput.value = latitude.toFixed(6);
        longitudeInput.value = longitude.toFixed(6);
    }

    function placeMarker(latitude, longitude, moveMap) {
        const position = [latitude, longitude];

        if (!marker) {
            marker = L.marker(position, {
                draggable: true
            }).addTo(map);

            marker.on("dragend", () => {
                const point = marker.getLatLng();

                writeCoordinates(
                    point.lat,
                    point.lng
                );
            });

        } else {
            marker.setLatLng(position);
        }

        writeCoordinates(latitude, longitude);

        if (moveMap) {
            map.panTo(position);
        }
    }

    if (hasInitialPosition) {
        marker = L.marker(
            [initialLatitude, initialLongitude],
            { draggable: true }
        ).addTo(map);

        marker.on("dragend", () => {
            const point = marker.getLatLng();

            writeCoordinates(
                point.lat,
                point.lng
            );
        });
    }

    map.on("click", (event) => {
        placeMarker(
            event.latlng.lat,
            event.latlng.lng,
            false
        );
    });

    function syncFromInputs() {
        const latitude = Number(
            latitudeInput.value.replace(",", ".")
        );

        const longitude = Number(
            longitudeInput.value.replace(",", ".")
        );

        if (
            latitudeInput.value.trim() === ""
            || longitudeInput.value.trim() === ""
            || !Number.isFinite(latitude)
            || !Number.isFinite(longitude)
            || latitude < -90
            || latitude > 90
            || longitude < -180
            || longitude > 180
        ) {
            return;
        }

        placeMarker(
            latitude,
            longitude,
            true
        );
    }

    latitudeInput.addEventListener(
        "change",
        syncFromInputs
    );

    longitudeInput.addEventListener(
        "change",
        syncFromInputs
    );

    clearButton?.addEventListener("click", () => {
        if (marker) {
            map.removeLayer(marker);
            marker = null;
        }

        latitudeInput.value = "";
        longitudeInput.value = "";
    });

    window.requestAnimationFrame(() => {
        map.invalidateSize();
    });
})();
