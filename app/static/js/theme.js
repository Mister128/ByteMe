const root = document.documentElement;

function setPreference(key, value) {
    root.dataset[key] = value;
    localStorage.setItem(key, value);
}

root.dataset.theme = localStorage.getItem("theme") || "light";
root.dataset.accent = localStorage.getItem("accent") || "green";

document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("theme-toggle")?.addEventListener("click", () => {
        setPreference(
            "theme",
            root.dataset.theme === "dark" ? "light" : "dark"
        );
    });

    document.getElementById("accent-toggle")?.addEventListener("click", () => {
        setPreference(
            "accent",
            root.dataset.accent === "green" ? "blue" : "green"
        );
    });
});