// Light/dark toggle. The choice lives in localStorage; with none, the OS decides
// (app.css). Loaded in <head> without defer so the theme is set before first
// paint, and the dashboard's 15 s reload never flashes the wrong one.
"use strict";

(function () {
  const KEY = "theme";
  const root = document.documentElement;
  const osDark = window.matchMedia("(prefers-color-scheme: dark)");

  function stored() {
    try { return localStorage.getItem(KEY); } catch (e) { return null; }
  }

  function current() {
    return root.dataset.theme || (osDark.matches ? "dark" : "light");
  }

  const saved = stored();
  if (saved === "light" || saved === "dark") root.dataset.theme = saved;

  document.addEventListener("DOMContentLoaded", () => {
    const button = document.getElementById("theme-toggle");
    if (!button) return;
    const label = () => { button.textContent = current() === "dark" ? "Light mode" : "Dark mode"; };
    label();
    button.addEventListener("click", () => {
      const next = current() === "dark" ? "light" : "dark";
      root.dataset.theme = next;
      try { localStorage.setItem(KEY, next); } catch (e) { /* the choice just won't persist */ }
      label();
      // The dashboard's charts copy their colours at draw time and redraw on this.
      document.dispatchEvent(new CustomEvent("themechange"));
    });
  });
})();
