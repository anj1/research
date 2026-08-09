(function () {
  var storageKey = "theme";
  var themes = ["light", "dark"];
  var mediaQuery = window.matchMedia
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;
  var siteTheme = null;

  function configuredTheme() {
    if (siteTheme) return siteTheme;
    if (!document.body) return "auto";
    if (document.body.classList.contains("dark")) return "dark";
    if (document.body.classList.contains("light")) return "light";
    return "auto";
  }

  function savedTheme() {
    try {
      var value = window.localStorage.getItem(storageKey);
      return themes.indexOf(value) === -1 ? null : value;
    } catch (error) {
      return null;
    }
  }

  function storeTheme(theme) {
    try {
      window.localStorage.setItem(storageKey, theme);
    } catch (error) {
      return;
    }
  }

  function systemTheme() {
    return mediaQuery && mediaQuery.matches ? "dark" : "light";
  }

  function resolvedTheme() {
    var theme = savedTheme() || configuredTheme();
    return theme === "auto" ? systemTheme() : theme;
  }

  function applyTheme(theme) {
    document.documentElement.classList.remove("auto", "light", "dark");
    document.documentElement.classList.add(theme);
    document.documentElement.style.colorScheme = theme;

    if (document.body) {
      document.body.classList.remove("auto", "light", "dark");
      document.body.classList.add(theme);
    }

    updateToggle(theme);
  }

  function updateToggle(theme) {
    var toggle = document.querySelector("[data-theme-toggle]");
    if (!toggle) return;

    var nextTheme = theme === "dark" ? "light" : "dark";
    var icon = nextTheme === "light" ? "☀️ " : "☾ "
    toggle.textContent = "/" + icon + nextTheme + " theme";
    toggle.setAttribute("aria-label", "Switch to " + nextTheme + " theme");
    toggle.setAttribute("title", "Switch to " + nextTheme + " theme");
    toggle.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
  }

  function toggleTheme() {
    var nextTheme = resolvedTheme() === "dark" ? "light" : "dark";
    storeTheme(nextTheme);
    applyTheme(nextTheme);
  }

  function initThemeToggle() {
    siteTheme = configuredTheme();
    applyTheme(resolvedTheme());

    var toggle = document.querySelector("[data-theme-toggle]");
    if (toggle) {
      toggle.addEventListener("click", toggleTheme);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initThemeToggle);
  } else {
    initThemeToggle();
  }

  if (mediaQuery) {
    var onChange = function () {
      if (!savedTheme() && configuredTheme() === "auto") {
        applyTheme(systemTheme());
      }
    };

    if (mediaQuery.addEventListener) {
      mediaQuery.addEventListener("change", onChange);
    } else if (mediaQuery.addListener) {
      mediaQuery.addListener(onChange);
    }
  }
}());
