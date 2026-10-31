// The study page's "Look closer": a row's meshes side by side. Turning one
// turns the others the same way, so the variants are compared from one angle;
// the switch shows each column's raw mesh or its final one.
"use strict";

document.addEventListener("DOMContentLoaded", () => {
  for (const row of document.querySelectorAll(".look-closer")) {
    const viewers = Array.from(row.querySelectorAll("model-viewer"));

    let following = false;  // setting the others fires their own camera-change
    for (const viewer of viewers) {
      viewer.addEventListener("camera-change", (event) => {
        if (following || event.detail.source !== "user-interaction") return;
        following = true;
        const orbit = viewer.getCameraOrbit().toString();
        const target = viewer.getCameraTarget().toString();
        const fov = `${viewer.getFieldOfView()}deg`;
        for (const other of viewers) {
          if (other === viewer) continue;
          other.cameraOrbit = orbit;
          other.cameraTarget = target;
          other.fieldOfView = fov;
          other.jumpCameraToGoal();
        }
        following = false;
      });
    }

    const button = row.querySelector(".mesh-switch");
    if (!button) continue;
    button.addEventListener("click", () => {
      const raw = button.getAttribute("aria-pressed") !== "true";
      button.setAttribute("aria-pressed", String(raw));
      button.textContent = raw ? "Show the final meshes" : "Show the raw meshes";
      for (const viewer of viewers) {
        const src = raw ? viewer.dataset.raw : viewer.dataset.final;
        if (src) viewer.src = src;
      }
    });
  }
});
