# 0012: A model judge at both gates

Status: built, 7 Nov 2026, and checked live on a rented A10 the same day.
Not yet trusted: no judge version has earned auto mode (below).

## Context

Every gate decision was made by hand. Nothing ran unattended, and a rented GPU
idled while it waited for a reviewer. Step 6 of the long plan puts a model at
both gates. Any model can be used, with an editable prompt, and none is
trusted until it has been measured against past decisions.

## Decision

- **models.yaml and prompts/.** Each role (`classifier`, `concept_judge`,
  `asset_judge`) names a model and a prompt file.
  - A model is any Claude model (`backend: anthropic`: the SDK, a reply
    constrained by `output_config` json_schema) or anything that speaks
    `/chat/completions` (`backend: openai_compatible`: httpx2,
    `response_format` json_schema, or json_object for an endpoint that
    refuses it). Each has its price. prices.yaml is folded into it.
  - A model's key comes from `api_key_env` (ANTHROPIC_API_KEY for Claude by
    default). Every `*_API_KEY` variable is offered.
  - A role's version is `<model key>@<model id>+<prompt file>@<hash of the
    prompt>`, so editing a prompt starts a new agreement record by itself.
    The classifier moved onto this too; its version string changed, so its
    agreement restarted from a new row.
- **What the judges see and may answer** (`judge/core.py`, shared by the live
  stage and the eval):
  - **Concept judge:** the prompt, the declared size, the profile (requested,
    else suggested), and every image of the round, labelled C1, C2…, with
    their drawn views. It answers accept (an image), edit (an image and an
    instruction, only when the provider can edit) or regenerate. It also gives
    a 0–10 score per candidate, a confidence and flags.
  - **Asset judge:** the source image and four views of the raw mesh (front,
    right, back, left). The views are rendered by a new `preview` stage
    (Blender, CPU, 512 px, 8 samples), upright by the generator's up axis. It
    answers accept or regenerate, with a confidence and flags.
  - Every answer is checked again after the schema: an unknown label,
    confidence or flag is refused, never guessed.
  - The judge never kills a job or rejects an asset: it cannot answer either.
- **Gate modes per job** (`jobs.gate_mode`; `GATE_MODE` is the default when
  the judges can offer it):
  - **manual:** as before; no judge runs.
  - **suggest:** the judgement is shown on the gate page with its choice
    pre-selected, and you confirm. When only gates wait and the GPU's gate
    grace runs out, the gpu-manager applies the confident, unflagged
    suggestions nobody decided on ("timeout:" before the reason), so the
    rental keeps working. A doubtful suggestion still waits.
  - **auto:** the judge decides through the gates service when the call
    succeeded, the role has `auto: true`, the confidence is at least
    `auto_threshold`, nothing is flagged, and a regenerate stays within
    `JUDGE_MAX_REGENERATES` (default 1). The concept gate also needs a known
    single mode and profile, and the asset gate a known up axis. Otherwise the
    judgement waits for you, with the reason on the page.
- **The gates are one service** (`gates/service.py`). The web form and the
  judge both call it, so a judge's decision is checked, recorded and applied
  exactly like yours, with `decided_by = judge:<version>`.
- **When the judge runs.**
  - The concept judge is enqueued by whichever of the concept and classify
    stages finishes second; each one's UPDATE takes the row lock, so exactly
    one sees both.
  - The asset judge is enqueued by the preview stage.
  - Each judgement records its round (`round_key`). One that arrives after
    the round moved on is stored as stale and never applied.
- **Migration 0013:** `jobs.gate_mode`, `part_jobs.preview_paths`, the
  preview and judge stages, and `judgements` (answer, cost, outcome, and why
  it waited). The cost is also a `cost_events` api_call, so step 3's reports
  include it.

## The first eval, 7 Nov 2026

`python -m assetpipe.judge.eval` replays your own gate decisions on TRELLIS.2
jobs. Those 42 concept rounds and 27 asset gates still had their images; 12
older asset decisions predate their subject fields. Haiku 5.5 ran it, at two
settings:

| | Haiku 5.5, low effort, no thinking | Haiku 5.5, adaptive thinking, medium effort |
|---|---|---|
| Concept: accept or not as you decided | 35/42 | 32/42 |
| Concept: same candidate, both accepting | 5/35 | 10/32 |
| Concept: your refusals it caught | 0/7 | 0/7 |
| Asset: accept or not as you decided | 20/27 | 20/27 |
| Asset: your refusals it caught | 0/4 | 0/4 |
| Would decide alone (≥0.8, no flags) | concept 5, none agreeing; asset none | concept 1, not agreeing; asset 4, 3 agreeing |
| Cost, both gates | $0.034 | $0.044 |

What this says:

- **Neither judges well enough for auto.**
  - Without thinking, Haiku accepted every concept round. It picked the last
    candidate shown in 18 of 42 rounds, and its scores bunched at 6–9.
    Candidates are now shown in a fixed shuffled order (a hash of each path).
  - With thinking, its pick rose to about chance (10/32), but it still
    caught none of your refusals.
- **The data is small and mostly preference.** Most of your 14 refusals are
  wanting something else ("too low poly", "too small", "finer legs", "add
  dirt in it", "123"), not a defect the prompt describes. The asset prompt
  even says to ignore faceting, and two refusals were for "low poly". So
  "refusals caught" on this set measures taste the prompts do not encode.
  Near-identical candidates (FLUX.2 [klein] varies little by seed) make
  "same candidate" noisy too.
- **Defaults.** All three roles stay on `haiku` (no thinking, low effort):
  it is the cheapest, and suggest mode makes no decision of its own while
  you are there. `haiku-think` is in models.yaml for comparison. Auto stays
  off for both judges.

## The live check, 7 Nov 2026

Three trellis2 prompts in suggest mode (barrel, fire hydrant, teapot) on one A10
session: 36 minutes, $0.253 charged by vast.ai, $0.0024 for the five judge calls.

- Every concept suggestion was accept at confidence 0.7, unflagged. Claude
  confirmed the judge's pre-selected image for the barrel and the hydrant
  (their reasons say "live check by Claude"; they count as decisions by
  `user`). The teapot was left for the timeout.
- The previews rendered upright on both real meshes. The asset judge accepted
  the barrel at 0.85 with no flags, and the hydrant at 0.8 flagged
  texture_wrong (a darker red). The hydrant was accepted by hand.
- When the gate grace ran out, the gpu-manager applied the barrel's suggestion
  (`timeout_applied`, reason "timeout: …"). The teapot's 0.7 suggestion was
  marked waiting ("confidence 0.70 is below 0.8") and still waits for you.
- Found and fixed: the timeout marks suggestions you already decided as stale,
  and the dashboard's agreement count had left stale judgements out, so
  exactly the rounds you confirmed were dropped. It now counts them.
- An applied asset accept sends no GPU work, so after it the rental only
  holds for the next grace period; it was released by hand here.

## Still open

- Prompts that state your real criteria: detail level, size in the frame,
  every part visible. (Sonnet 5.5 on the eval was declined for now.)
- More suggest-mode use on real jobs, which is what builds an agreement record
  big enough to trust: the dashboard counts it per version.
- Auto for a version that earns it.
