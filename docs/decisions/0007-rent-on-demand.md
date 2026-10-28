# 0007: Renting the GPU on demand

Status: accepted, 26 Oct 2026. Supersedes the manual renting of 0004.

## Context

Until now a GPU was rented by hand: `gpu/rent.py up`, `wait`, a `.env` edit, the
tunnel profile, then `down`. Someone had to be at the keyboard, and the mistakes
cost money. On 25 Oct an L4 sat idle about 40 minutes because flaky SSH hid that
its server was ready, and twice `up` lost track of a billing instance. A
trellis2 task with no GPU up spent its 3 attempts in about 30 seconds, and then
its job failed.

What one rental costs beyond its work is about $0.21 on an A10: the 13-minute
boot, about 55 GB of download, and the idle tail. So sharing a rental between
prompts matters more than anything else (LONGPLAN, "Do batches cut the cost per
asset?").

## Decision

- **A `gpu-manager` compose service** (profile `gpu`) holds the one GPU session.
  - It rents when work waits, boots the host, holds the SSH tunnel, and
    releases when idle.
  - `gpu/rent.py` stays as the manual command line over the same code
    (`src/assetpipe/gpuhost`).
- **Collect, run, overfill.** One pure function (`gpuhost/policy.py`) decides from
  the demand, the session and the clock.

  | Phase | What happens |
  |---|---|
  | Collecting | Nothing is rented; the dashboard shows "N of `GPU_BATCH_START` waiting" |
  | Renting | When `GPU_BATCH_START` jobs (default 1) wait for the GPU, when **Run now** is pressed, or when one has waited `GPU_BATCH_MAX_WAIT_MINUTES` (unset by default) |
  | Running | New prompts join at once: the gpu-worker claims their tasks |
  | Releasing | After `GPU_IDLE_MINUTES` (10) with nothing for the GPU, `GPU_GATE_GRACE_MINUTES` (15) when only gates wait, or **Release now** |

  Demand is read from the tasks, never stored. A job needs the GPU while a
  concept or mesh task of a GPU provider is queued or running. A job waiting at
  a gate is demand that is coming soon.
- **A `gpu-worker`** claims only trellis2's concept and mesh tasks, and only while
  the GPU server answers ready (checked at most every 10 s). The general worker
  claims everything else. `claim()` filters by `jobs.provider`, only on the
  stages that call a provider. A trellis2 task therefore waits for the GPU
  instead of failing without it.
- **Readiness is read only from the server's `/health`, through the tunnel.** No
  SSH login per poll, which is the 25 Oct lesson. A ready server that is silent
  for 2 minutes ends the session as failed.
- **Never left running by accident.**
  - A session row exists before the create call.
  - A release ends only once vast.ai no longer lists the instance; until then
    the destroy is retried every 30 s.
  - Stopping the manager destroys what it rented.
  - At startup the manager adopts our running instance and destroys any other
    labelled `assetpipe-gpu`.
  - Two failed boots in a row stop automatic renting until a button is pressed.
- **No limit written in code.** The caps are `GPU_MAX_DPH`, `GPU_DAILY_BUDGET_USD`
  and `GPU_MAX_SESSION_HOURS`. They are optional and unset by default. A reached
  cap stops automatic renting and the dashboard says so; **Run now** and **Choose
  a card** go past it.
- **Offers are ranked by what a session is expected to cost**, not by $/h:
  - the boot hours (from the host's download speed) plus half an hour of work,
    at $/h;
  - plus the 55 GB download at the host's price per GB;
  - with a penalty below 0.99 reliability.

  A host whose boot failed is skipped from then on.
- **The fast path, Choose a card.** It is built so a pick reaches a contract
  before someone else takes the card:
  - the checks run before the list is shown: the vast.ai key, the HF token,
    `GPU_IMAGE` on Docker Hub, the SSH key and gpu/;
  - the list comes from vast.ai's REST API, refreshed every 4 s while someone
    looks at it, with its age shown. An offer that vanished is struck through;
  - the pick is one request: the manager makes the create call in the request's
    own thread, on a kept-alive HTTPS connection, with the payload built at
    startup;
  - if the offer was taken, the next one of the same card within 5% of its
    price is created at once (a tick box, on by default);
  - the time from click to contract, and the share of offers gone on create,
    show on the dashboard.
- **vast.ai through its REST API** (`VAST_API_KEY`), with the vastai CLI's own
  payloads. The CLI is no longer needed.
- **`gpu_sessions`** (migration 0007) records each rental. It holds the offer,
  instance, card, $/h, timestamps, the reason it ended, the create attempts, and
  vast.ai's credit before and after. A partial unique index allows one open
  session.

## The real runs (27 Oct, $0.26 in all)

Nothing was rented by hand, and no `rent.py` command was typed. The manager ran
with `GPU_BATCH_START=2` and both release windows at 3 minutes, so the check
would not wait.

- **Collect and overfill:**
  - one prompt showed "1 of 2 waiting" with nothing rented;
  - a second started the rental: an RTX 3090 at $0.327/h, with the contract 1.5 s
    after the request;
  - the server was ready 17 minutes after the contract. 6 minutes of that were
    the host pulling the image, which it did not have;
  - a third prompt, sent while the GPU was ready, ran in the same session. One
    session row and one instance served all three;
  - after the jobs left their gates, the session ended "idle for 3 min", after
    32 minutes up and $0.25 by vast.ai's credit. vast.ai then listed nothing.
- **Run now:** with nothing waiting it rented at once (contract in 1.3 s), and
  **Release now** ended the session 3 s later.
- **Choose a card:** the top live offer (an RTX A6000) reached a contract 0.8 s
  after the click, as the dashboard showed. It was released straight away.

Before the paid runs, the manager was started with a bad vast.ai key and then
with a missing image. Each time it named the problem on the dashboard and rented
nothing. vast.ai answers a bad key with 404 `auth_error`, not 401, and that is
handled. The checks also caught an `HF_TOKEN` that Hugging Face had started
refusing (401) before anything was rented.

## Releasing while jobs are active (28 Oct, migration 0008)

On 27 Oct a Release now during work sent the interrupted task back to the
queue. With `GPU_BATCH_START=1` it rented a new GPU on the very next tick, and
that rental then failed to boot ($0.20).

- **Release now asks first** when jobs use or wait for the GPU. It lists them
  and offers two choices: **Release, keep them waiting** and **Release and
  choose jobs to cancel**.
- **Both choices hold the jobs back.** The release is recorded with
  `gpu_sessions.holds_waiting_work`. Until a GPU is rented again, a job whose
  waiting GPU tasks are all older than that release is held: it runs on the
  next GPU but rents none by itself. What does rent:
  - Run now or Choose a card;
  - new GPU work: a new prompt, or a gate accept on a held job, which makes a
    new task.

  A rental attempt that never got a contract does not end the hold.
- **Cancelling, from the catalog.** Its In progress list shows every
  unfinished job: where it is, and whether it is running on the GPU, waiting
  for it, or held. Ticked jobs are cancelled with an optional reason. The job
  page has its own Cancel button.
  - The job and its unfinished parts become `KILLED`, and its queued and
    leased tasks `cancelled`.
  - A running stage loses its lease: its next heartbeat fails. Blender is
    killed, a call to the GPU server is discarded when it returns, and
    `complete()` writes nothing.

Checked on vast.ai ($0.25):
- With a concept running on a 3090, Release now asked first and listed 1
  running and 1 queued.
- With keep waiting chosen, nothing was rented for 2 minutes, and the panel
  showed "2 held".
- A new prompt rented an A10. The two held jobs ran on it first, then the new
  one.
- All three were cancelled from the In progress list, and the GPU released;
  vast.ai then listed nothing.

## Consequences

- The `gpu-tunnel` service, `gpu/tunnel.sh` and `.gpu/ssh_key` are gone. The
  manager holds the tunnel, and the worker reaches the server at
  `gpu-manager:8100`.
- The app image carries `openssh-client`.
- The web app reads `SECRET_KEY`, so a flash message after a button survives
  gunicorn's second process.
- The manager's HTTP API (`gpu-manager:8101`) is inside the compose network
  only. It has no authentication, like the rest of the app, which is reachable
  only on this machine.
