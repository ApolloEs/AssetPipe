// Draws the dashboard's two charts from the JSON the page embeds, and reloads
// the page every 15 s while it is visible. The tables beside each chart hold
// the same numbers, so nothing is lost if this script never runs.
"use strict";

(function () {
  const REFRESH_MS = 15000;

  function token(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function stackedBar(canvas, labels, series, horizontal) {
    const ink = token("--muted");
    const grid = token("--line");
    const valueAxis = { stacked: true, beginAtZero: true, ticks: { precision: 0, color: ink }, grid: { color: grid } };
    // autoSkip off: every clause gets its label, never every other one.
    const labelAxis = { stacked: true, ticks: { color: ink, autoSkip: false }, grid: { display: false } };
    return new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: series.map(([label, data, color]) => ({
          label, data, backgroundColor: color, borderWidth: 0, maxBarThickness: 28,
        })),
      },
      options: {
        indexAxis: horizontal ? "y" : "x",
        maintainAspectRatio: false,
        animation: false, // the page reloads every 15 s; animating each time is noise
        plugins: { legend: { labels: { color: ink, boxWidth: 12 } } },
        scales: horizontal ? { x: valueAxis, y: labelAxis } : { x: labelAxis, y: valueAxis },
      },
    });
  }

  function draw() {
    for (const id of ["queue-chart", "clause-chart"]) {
      const old = document.getElementById(id) && Chart.getChart(id);
      if (old) old.destroy();
    }
    const source = document.getElementById("chart-data");
    if (!source || typeof Chart === "undefined") return;
    const data = JSON.parse(source.textContent);

    const queueCanvas = document.getElementById("queue-chart");
    if (queueCanvas) {
      const q = data.queue;
      stackedBar(queueCanvas, q.labels, [
        ["ready", q.ready, token("--accent")],
        ["waiting out a retry", q.delayed, token("--warn")],
        ["running", q.leased, token("--muted")],
      ], false);
    }

    const clauseCanvas = document.getElementById("clause-chart");
    if (clauseCanvas) {
      const c = data.clauses;
      // One row per clause, so the chart grows with the contract.
      clauseCanvas.parentElement.style.height = `${c.labels.length * 22 + 70}px`;
      stackedBar(clauseCanvas, c.labels, [
        ["passed", c.passed, token("--accent")],
        ["failed (hard)", c.failed_hard, token("--danger")],
        ["failed (warning)", c.failed_warning, token("--warn")],
      ], true);
    }
  }

  function scheduleRefresh() {
    const due = Date.now() + REFRESH_MS;
    setInterval(() => {
      if (document.visibilityState === "visible" && Date.now() >= due) location.reload();
    }, 1000);
    // A tab coming back after a while shows fresh numbers at once.
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible" && Date.now() >= due) location.reload();
    });
  }

  draw();
  document.addEventListener("themechange", draw);
  scheduleRefresh();
})();
