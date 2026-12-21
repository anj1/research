// Apply the saved preference before the first paint.
const root = document.documentElement;
try {
  root.classList.toggle("light", localStorage.getItem("theme") === "light");
} catch { /* Use the default theme if storage is disabled. */ }

document.addEventListener("DOMContentLoaded", () => {
  const button = document.querySelector("#theme");
  function updateLabel() {
    const next = root.classList.contains("light") ? "dark" : "light";
    button.textContent = next === "light" ? "/☀️ light theme" : "/☾ dark theme";
    button.setAttribute("aria-label", "Switch to " + next + " theme");
  }
  updateLabel();
  button.hidden = false;
  button.addEventListener("click", () => {
    const light = root.classList.toggle("light");
    updateLabel();
    try {
      localStorage.setItem("theme", light ? "light" : "dark");
    } catch { /* The selection still works for the current page. */ }
  });
});
