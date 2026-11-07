// The review queue's keyboard (decision 0013). Loaded only when a gate shows one item.
//
// Keys act on the one review form on the page. While typing in a field they do
// nothing, except Esc (leave the field) and Ctrl+Enter in the reason, which
// sends the decision whose key put you there (r regenerate, b back), since
// those need a reason. Kill and reject have no key.
(() => {
  "use strict";
  const forms = document.querySelectorAll("form[data-review]");
  if (forms.length !== 1) return;
  const form = forms[0];
  const help = document.getElementById("review-help");
  const helpButton = document.querySelector('[data-key="?"]');

  const typing = (el) => el && (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName));

  function decide(value) {
    const button = form.querySelector(`button[name="decision"][value="${value}"]`);
    if (button) button.click();
  }

  function askReason(decision) {
    const reason = form.querySelector('textarea[name="reason"]');
    if (!reason) return decide(decision);
    form.dataset.pending = decision;
    reason.placeholder = `Why? Then Ctrl+Enter to ${decision}`;
    reason.focus();
  }

  function toggleHelp() {
    if (!help) return;
    help.hidden = !help.hidden;
    if (helpButton) helpButton.setAttribute("aria-expanded", String(!help.hidden));
  }

  if (helpButton) helpButton.addEventListener("click", toggleHelp);

  const actions = {
    a: () => decide("accept"),
    r: () => askReason("regenerate"),
    b: () => askReason("back"),
    e: () => {
      const field = form.querySelector('input[name="instruction"]');
      if (field) {
        form.dataset.pending = "edit";
        field.focus();
      }
    },
    n: () => document.querySelector('a[data-key="n"]')?.click(),
    p: () => document.querySelector('a[data-key="p"]')?.click(),
    "?": toggleHelp,
  };

  document.addEventListener("keydown", (event) => {
    const target = event.target;
    if (event.key === "Escape") {
      if (typing(target)) target.blur();
      else if (help && !help.hidden) toggleHelp();
      return;
    }
    if (typing(target)) {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && form.contains(target) && form.dataset.pending) {
        event.preventDefault();
        decide(form.dataset.pending);
      }
      return;
    }
    if (event.ctrlKey || event.metaKey || event.altKey) return;

    // 1-9: the n-th candidate (not its other views)
    if (/^[1-9]$/.test(event.key)) {
      const picks = form.querySelectorAll('.candidate:not(.candidate-view) input[name="chosen"]');
      const pick = picks[Number(event.key) - 1];
      if (pick) {
        pick.checked = true;
        pick.closest(".candidate")?.scrollIntoView({ block: "nearest" });
        event.preventDefault();
      }
      return;
    }
    const action = actions[event.key];
    if (action) {
      event.preventDefault();
      action();
    }
  });
})();
