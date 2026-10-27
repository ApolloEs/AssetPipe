// Choose a card: keeps the offer list fresh while the page is open, and shows its age.
// Asking the manager for the list is what keeps it refreshing (for 30 s after each ask).
(() => {
  "use strict";
  const EVERY_MS = 4000;
  const url = JSON.parse(document.getElementById("offers-url").textContent);
  const body = document.getElementById("offers-body");
  const age = document.getElementById("offers-age");
  const error = document.getElementById("offers-error");
  const form = document.getElementById("rent-form");
  let fetchedAt = null;
  let renting = false;

  const money = (v, d) => (v == null ? "?" : `$${Number(v).toFixed(d)}`);

  function cell(text) {
    const td = document.createElement("td");
    td.textContent = text;
    return td;
  }

  function render(data) {
    error.hidden = !data.error && data.checks_ok !== false;
    error.textContent = data.error || (data.checks_ok === false
      ? "Renting is blocked: " + Object.entries(data.checks || {})
          .filter(([, c]) => !c.ok).map(([n, c]) => `${n}: ${c.detail}`).join("; ")
      : "");
    body.replaceChildren();
    if (!data.offers || !data.offers.length) {
      const tr = document.createElement("tr");
      const td = cell(data.error ? "no list" : "no suitable offer right now");
      td.colSpan = 7;
      td.className = "muted";
      tr.append(td);
      body.append(tr);
    }
    for (const o of data.offers || []) {
      const tr = document.createElement("tr");
      if (o.gone) tr.className = "gone";
      tr.append(
        cell(o.gpu_name || "?"), cell(money(o.dph_total, 3)), cell(money(o.expected_usd, 2)),
        cell(`${Math.round(o.inet_down || 0)} Mb/s`), cell(Number(o.reliability || 0).toFixed(3)),
        cell(o.geolocation || "?"),
      );
      const td = document.createElement("td");
      if (o.gone) {
        td.textContent = "gone";
      } else {
        const button = document.createElement("button");
        button.className = "primary";
        button.name = "offer_id";
        button.value = o.id;
        button.textContent = "Rent";
        button.disabled = renting || data.checks_ok === false;
        td.append(button);
      }
      tr.append(td);
      body.append(tr);
    }
    fetchedAt = data.age_seconds == null ? null : Date.now() - data.age_seconds * 1000;
  }

  async function refresh() {
    if (renting || document.visibilityState !== "visible") return;
    try {
      const reply = await fetch(url, { headers: { Accept: "application/json" } });
      render(await reply.json());
    } catch (e) {
      error.hidden = false;
      error.textContent = "The dashboard could not reach the gpu-manager.";
    }
  }

  function showAge() {
    age.textContent = fetchedAt == null ? "" : `· ${Math.max(0, Math.round((Date.now() - fetchedAt) / 1000))} s old`;
  }

  // One click, one request: the button's form posts straight away; further clicks are refused.
  // The pick goes in a hidden field first: a disabled button sends no value.
  form.addEventListener("submit", (event) => {
    if (renting || !event.submitter) {
      event.preventDefault();
      return;
    }
    renting = true;
    const picked = document.createElement("input");
    picked.type = "hidden";
    picked.name = "offer_id";
    picked.value = event.submitter.value;
    form.append(picked);
    for (const b of form.querySelectorAll("button")) {
      b.name = "";
      b.disabled = true;
    }
    age.textContent = "· renting…";
  });

  refresh();
  setInterval(refresh, EVERY_MS);
  setInterval(showAge, 1000);
  document.addEventListener("visibilitychange", refresh);
})();
