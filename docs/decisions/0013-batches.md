# 0013: Batches and a review queue

Status: built, 7 Nov 2026. The live check (a 10-prompt batch in suggest mode
on one rental) is still to run.

## Context

A rental's overhead is about $0.21 on an A10 whatever it serves, so an asset
costs about $0.22 alone and about $0.03 when ten share a rental. Prompts were
submitted one at a time, and each gate page listed every waiting job in one
long scroll. Step 7 of the long plan makes "submit ten prompts, review them
quickly, see what they cost" one flow.

## Decision

- **A batch is many single jobs that share settings.** Migration 0014 adds a
  `batches` table (key, name, the defaults as submitted, line count) and
  `jobs.batch_id`. Nothing else changes for a job: every stage, gate and
  judge treats a batch's job like any other.
- **Two ways to write one,** on `/jobs/batch` or `POST /assets/batches`:
  - lines of text: `0.25; a ceramic teapot` gives the size first, and a line
    without one takes the default. The text is split at the first `;` only
    when what comes before it is a number, so prompts may contain `;`. Blank
    lines and `#` lines are skipped;
  - a CSV with a header row: `prompt`, and optionally `size`, `profile`,
    `seed`. A row's value overrides the default.
- **One set of rules.** Each line becomes the body `POST /assets` takes, with
  the defaults merged in, and goes through the same `api.validate`. A line of
  a batch and a job submitted alone cannot disagree about what is valid.
- **All or nothing.** One invalid line refuses the batch, every error named
  by its line (an error every line shares, such as a bad default, is said
  once). A valid batch is written in one transaction: the batch row and every
  job with its concept and classify tasks. `api.submit_job` was split so its
  insert (`insert_job`) runs inside the batch's transaction. At most 100
  lines per batch.
- **Idempotent per line.** Each job's key is `<batch key>:<line>`, where the
  line is its number in what was submitted, blank and comment lines counted.
  So the same text sent again maps every line to the job it made the first
  time and writes nothing. The same key with different lines is a conflict
  (409), and so is a line key already used by a job outside the batch.
- **The collecting threshold needed no change.** A batch adds all its concept
  tasks in one commit, so the gpu-manager sees them all at once: a batch of at
  least `GPU_BATCH_START` rents at the next tick, and a smaller one counts
  toward it like any prompts. "Start the GPU now" (`run_now`) presses Run now
  after the commit.
- **Worked out when shown, never stored:** a batch's progress (done, at a
  gate, running, stopped), its cost (the sum of its jobs' costs from
  `costs.report`, stopped jobs included, so the cost per asset is the whole
  spend over the assets shipped), its contract results per clause, and the
  judge's agreement within it (the dashboard's queries, filtered by batch).
- **The review queue is stateless.** Any gate page takes `?batch=<id>` (only
  that batch) and `?focus=1` (one item, oldest first; a batch's jobs in line
  order). `?at=<id>` picks the item. Each form carries the URL of the item
  that came next when it was shown. After a decision the decided item has left
  the gate, so the page lands on the next one, with no cursor stored. A
  refused decision stays on the same item. A redirect goes only to the same
  gate's own pages.
- **Keys** (`static/review.js`, only when one item is shown, never while
  typing): `1`–`4` pick a candidate, `a` accepts, `e` edits, `r` regenerates
  and `b` sends back (both put you in the reason, and Ctrl+Enter sends),
  `n`/`p` skip and go back, `?` lists them. Kill and reject have no key. In
  suggest mode the judge's pick is already selected, so confirming is `a`.

## Parked: classifier calls through the Message Batches API

The long plan offered this as an off-by-default option: while prompts
collect, send their classifier calls at half price, with a direct call if a
reply isn't back by the gate. It is not built:
- it saves about $0.00025 per job, about $0.0025 for ten;
- it needs a deferred classify state, a poller, and the fallback;
- its replies can take hours, and suggest mode's concept judge waits for the
  classifier's answer, so it would hold up the judged gates it is meant to
  help.

Worth revisiting only if classifier spend ever matters.

## Consequences

- Batch pages show what a batch cost per shipped asset, which is the number
  rentals should be compared by.
- A batch's jobs can still be cancelled, decided or judged one by one; a
  batch has no state of its own to fall out of step.
- Nothing yet groups a batch's jobs on the GPU in line order: the gpu-worker
  claims tasks as before.
