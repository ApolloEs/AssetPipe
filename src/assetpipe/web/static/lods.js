// The job page's LOD buttons: show one level of the chain in the viewer beside
// them. The camera stays where it is, so the levels are compared from one angle.
"use strict";

document.addEventListener("DOMContentLoaded", () => {
  for (const group of document.querySelectorAll(".lod-switch")) {
    const viewer = group.closest(".viewer").querySelector("model-viewer");
    const buttons = Array.from(group.querySelectorAll("button"));
    for (const button of buttons) {
      button.addEventListener("click", () => {
        for (const other of buttons) other.setAttribute("aria-pressed", String(other === button));
        viewer.src = button.dataset.src;
      });
    }
  }
});
