const input = document.getElementById("reference-input");
const preview = document.getElementById("reference-preview");
const placeholder = document.getElementById("reference-placeholder");

let previewUrl = null;

input.addEventListener("change", () => {
    const file = input.files[0];

    if (!file) return;

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }

    previewUrl = URL.createObjectURL(file);

    preview.src = previewUrl;
    preview.classList.remove("hidden");
    placeholder.classList.add("hidden");
});