# 0009: Dollars per asset

Status: accepted, 29 Oct 2026. Verification on a paid run is pending.

## Context

Cost events recorded quantities only: GPU-seconds for a mesh, an image count
for concepts, and one API call per classification. `cost_usd` was never set,
so nobody could say what an asset cost.

The GPU time a task uses is not what a rental costs. The teapot used $0.12 of
GPU time and was charged $0.24. The rest went on the boot, about 55 GB of
weights, the idle tail before release, and storage (decision 0007).

## Decision

- **Dollars are written with the event, at today's price.** A later price
  change never rewrites what an earlier event cost.
  - **GPU time:** seconds × the open session's $/h. The event keeps its
    session (`cost_events.gpu_session_id`, migration 0010) and the rate
    (`detail.dph`).
    - With no open session, the dollars are unknown and stay NULL. This happens
      with a rental the manager never adopted.
    - The fixture runs here, so it is written at $0.
  - **Concepts, edits and other views** now record their GPU time too. The
    server's `seconds` is shared by the request's images.
  - **API calls:** the tokens the reply reports × `prices.yaml`
    (`claude-haiku-5-5`: $0.10 / $0.50 per million). A model missing from the
    file is recorded as unpriced, never guessed.
- **A session's charge** is vast.ai's credit before minus after, once the
  session has ended. While it is open, or if the credit could not be read, the
  charge is estimated as $/h × the time it was up.
  - The dashboard shows both figures and the difference between them for every
    session.
  - The two figures differ for two reasons:
    - $/h leaves out bandwidth, about 55 GB of downloaded weights per boot, so
      the charge can be higher than the estimate.
    - vast.ai bills in arrears, so a credit read at release can miss the last
      minutes, and the charge can be lower than the estimate.
  - Against the arrears, the manager reads the credit again after a session
    closes: every minute for 30 minutes, until another session is requested.
    Only a lower reading replaces `credit_after`, since a rise is a top-up.
  - The sessions recorded before this showed both effects: one A10 was charged
    $0.10 above its estimate, and one A6000 $0.06 below.
  - The daily cap (`GPU_DAILY_BUDGET_USD`) counts the charged figure where it is
    known.
- **Overhead** is a session's charge minus its jobs' own GPU time. It is
  shared among the jobs the session served, by their GPU-seconds on it.
  - The share is worked out when a page is shown and never stored: a session's
    charge is final only once it ends.
  - A session that served no GPU-seconds at all (a test, an empty Run now)
    cannot be shared, so its charge is shown as unattributed.
- **An asset's cost** is what its own part spent, plus an equal share of what
  its job spent elsewhere: concepts, classifying, a rejected part. A job's
  assets therefore add up to the job.
- **Where it shows:**
  - each job page gives the job's cost and each asset's, in parts, and links
    the sessions it used;
  - catalog cards give the cost per asset;
  - the dashboard gives dollars per stage and per day, and the sessions table.
- **Incomplete figures are marked.** GPU time from before this change has no
  dollars for its concepts, and some events are unpriced. Such figures read
  "or more" on the job page and get a "+" on the catalog card.
- Migration 0010 backfills the mesh GPU time already recorded inside a
  session's window.

## Parked

Per-batch cost waits for batches (LONGPLAN step 7).
