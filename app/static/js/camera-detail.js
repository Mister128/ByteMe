(() => {
    const workflow = document.getElementById("reference-workflow");
    if (!workflow) return;

    const input = document.getElementById("reference-input");
    const detectButton = document.getElementById("detect-reference");
    const saveButton = document.getElementById("save-reference");
    const cancelButton = document.getElementById("cancel-detection");
    const cameraType = document.getElementById("camera-type");
    const panel = document.getElementById("detection-panel");
    const preview = document.getElementById("detected-preview");
    const list = document.getElementById("detection-list");
    const count = document.getElementById("detection-count");
    const error = document.getElementById("reference-error");
    const progress = document.getElementById("reference-progress");
    const csrfToken = workflow.querySelector("[name=csrfmiddlewaretoken]")?.value;

    let detections = [];

    function showError(message) {
        error.textContent = message;
        error.hidden = !message;
    }

    function setBusy(isBusy, message = "Выполняется распознавание") {
        detectButton.disabled = isBusy;

        if (saveButton) {
            const hasSelection = list.querySelectorAll(
                ".detection-checkbox:checked"
            ).length > 0;

            saveButton.disabled = isBusy || !hasSelection;
        }

        document.getElementById("reference-progress-title").textContent = message;
        progress.hidden = !isBusy;
    }

    function updateSelectedCount() {
        const selected = list.querySelectorAll(".detection-checkbox:checked").length;
        count.textContent = `Выбрано: ${selected} из ${detections.length}`;
        if (saveButton) saveButton.disabled = selected === 0;
    }

    function addOption(select, value, label) {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = label;
        select.appendChild(option);
    }

    function renderDetections() {
        list.replaceChildren();

        detections.forEach((detection) => {
            const row = document.createElement("article");
            row.className = "detection-row";

            const main = document.createElement("div");
            main.className = "detection-main";

            const checkboxLabel = document.createElement("label");
            checkboxLabel.className = "detection-select";

            const checkbox = document.createElement("input");
            checkbox.type = "checkbox";
            checkbox.className = "detection-checkbox";
            checkbox.checked = true;
            checkbox.dataset.id = String(detection.id);

            const titleWrap = document.createElement("span");
            const title = document.createElement("strong");
            title.textContent = `Светофор #${detection.id}`;
            const subtitle = document.createElement("small");
            subtitle.textContent =
                `${detection.name || "Неизвестный тип"} · уверенность ${(Number(detection.conf || 0) * 100).toFixed(1)}%`;

            titleWrap.append(title, subtitle);
            checkboxLabel.append(checkbox, titleWrap);
            main.appendChild(checkboxLabel);

            const settings = document.createElement("div");
            settings.className = "detection-settings";

            const mountField = document.createElement("label");
            mountField.className = "form-field";
            mountField.textContent = "Крепление";

            const mount = document.createElement("select");
            mount.className = "form-control mount-select";
            mount.dataset.id = String(detection.id);
            addOption(mount, "pole", "Статичное");
            addOption(mount, "susp", "Подвесное");
            mountField.appendChild(mount);

            const toleranceField = document.createElement("label");
            toleranceField.className = "form-field tolerance-field";
            toleranceField.textContent = "Допуск качания";

            const tolerance = document.createElement("input");
            tolerance.type = "number";
            tolerance.className = "form-control tolerance-input";
            tolerance.min = "0.05";
            tolerance.max = "2";
            tolerance.step = "0.05";
            tolerance.value = "0.5";
            tolerance.dataset.id = String(detection.id);
            toleranceField.appendChild(tolerance);
            toleranceField.hidden = true;

            mount.addEventListener("change", () => {
                toleranceField.hidden = mount.value !== "susp";
            });
            checkbox.addEventListener("change", updateSelectedCount);

            settings.append(mountField, toleranceField);
            row.append(main, settings);
            list.appendChild(row);
        });

        updateSelectedCount();
    }

    detectButton.addEventListener("click", async () => {
        showError("");

        const file = input.files?.[0];
        if (!file) {
            showError("Сначала выберите изображение.");
            return;
        }

        const payload = new FormData();
        payload.append("image", file);

        setBusy(true);
        try {
            const response = await fetch(workflow.dataset.detectUrl, {
                method: "POST",
                body: payload,
                headers: { "X-CSRFToken": csrfToken },
                credentials: "same-origin",
            });

            const data = await response.json();
            if (!response.ok) {
                throw new Error(data.error || "Не удалось распознать изображение.");
            }

            detections = Array.isArray(data.detections) ? data.detections : [];
            if (!detections.length) {
                throw new Error("На изображении не обнаружены светофоры.");
            }

            preview.src = `data:image/jpeg;base64,${data.image_base64}`;
            panel.hidden = false;
            renderDetections();
            panel.scrollIntoView({ behavior: "smooth", block: "start" });
        } catch (err) {
            showError(err.message || "Ошибка соединения с сервером.");
            panel.hidden = true;
        } finally {
            setBusy(false);
        }
    });

    saveButton?.addEventListener("click", async () => {
        showError("");

        const selected = [];
        list.querySelectorAll(".detection-checkbox:checked").forEach((checkbox) => {
            const id = Number(checkbox.dataset.id);
            const mount = list.querySelector(`.mount-select[data-id="${id}"]`);
            const tolerance = list.querySelector(`.tolerance-input[data-id="${id}"]`);

            selected.push({
                id,
                mount: mount?.value || "pole",
                tolerance_k: Number(tolerance?.value || 0.5),
            });
        });

        if (!selected.length) {
            showError("Выберите хотя бы один светофор.");
            return;
        }

        const payload = new FormData();
        payload.append("selected_objects", JSON.stringify(selected));
        payload.append("camera_type", cameraType.value);

        setBusy(true, "Выполняется сохранение эталона");
        try {
            const response = await fetch(workflow.dataset.saveUrl, {
                method: "POST",
                body: payload,
                headers: { "X-CSRFToken": csrfToken },
                credentials: "same-origin",
            });

            const data = await response.json();
            if (!response.ok) {
                throw new Error(data.error || "Не удалось сохранить эталон.");
            }

            window.location.assign(data.redirect_url);
        } catch (err) {
            showError(err.message || "Ошибка соединения с сервером.");
        } finally {
            setBusy(false);
        }
    });

    cancelButton?.addEventListener("click", () => {
        detections = [];
        list.replaceChildren();
        preview.removeAttribute("src");
        panel.hidden = true;
        showError("");
    });
})();

(() => {
    const form = document.getElementById("shot-form");
    if (!form) return;

    const button = document.getElementById("check-shot");
    const progress = document.getElementById("shot-progress");

    let isBusy = false;

    form.addEventListener("submit", (event) => {
        if (isBusy) {
            event.preventDefault();
            return;
        }

        isBusy = true;
        button.disabled = true;
        button.textContent = "Проверка...";
        progress.hidden = false;
    });

    window.addEventListener("pageshow", () => {
        isBusy = false;
        button.disabled = false;
        button.textContent = "Запустить проверку";
        progress.hidden = true;
    });
})();