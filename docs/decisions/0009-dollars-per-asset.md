# 0009: Dollars per asset

Status: accepted, 28 Oct 2026. Verified on vast.ai the same day.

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

## What the paid run showed (28 Oct, RTX A6000 at $0.433/h, $0.22)

The run sent three prompts (a brass oil lamp, a wooden three-legged stool, a
red fire hydrant) through both gates to the catalog, in one session.
- **The charge.**
  - The session was up 33.6 min, estimated at $0.2424.
  - vast.ai charged $0.2219 ($6.2098 → $5.9880).
  - The estimate was $0.02 high. The A6000 session before it came out $0.015
    low ($0.320 against $0.335), so in practice the estimate is good to about
    two cents a session either way.
- **Arrears.** The credit read at release was $6.0173. Four more charges
  landed in the next 4 minutes, $0.029 in all, and the settling re-reads
  caught every one. The session before it had $0.047 land within 5 minutes.
  Without the re-reads, both sessions would have been off by more than
  "a few cents".
- **Per job:**

  | Job | GPU-s | Own GPU time | Overhead share | API | Total |
  |---|---|---|---|---|---|
  | Oil lamp | 109.8 | $0.0132 | $0.0591 | $0.0001 | $0.0724 |
  | Stool | 129.9 | $0.0156 | $0.0699 | $0.0001 | $0.0856 |
  | Fire hydrant | 97.2 | $0.0117 | $0.0523 | $0.0001 | $0.0641 |

- **The three jobs' GPU costs add up to the charge:** $0.2219 against $0.2219.
  This holds by construction once every GPU-second in the session belongs to
  a job. What the run checked is the input: a settled credit, and an estimate
  that agrees with it.
- **Overhead dominates.** The jobs' own GPU time was 337 s, $0.041, which is
  18% of the charge. Boot, download and the 10-minute idle tail were the other
  82%, so sharing one session among more jobs is the lever (step 7).
- **Classifier calls:** about 630 input and 65 output tokens each, roughly
  $0.0001 a call.

## Parked

Per-batch cost waits for batches (LONGPLAN step 7).
