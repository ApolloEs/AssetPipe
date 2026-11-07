# 0014: Four more profiles, the front, and the grip

Status: done, 7 Nov 2026, with the live check below: a 20-prompt batch,
five per new profile, in suggest mode on one RTX 3090.

## Context

Only `prop` and `foliage` existed, so everything else went through a prop's
rules: a 20k budget for a truck, a 1024 texture for a coin, the origin at the
base of a sword. Step 8 of the long plan adds profiles for the kinds of asset
asked for most. Three of them have a front, which nothing fixed until now (the
"forward axis" item was parked): a vehicle facing sideways in an engine has to
be turned by hand. A handheld item wants its origin where a hand holds it.

An architectural profile (walls and frames on a grid) was left for kit mode
(step 10): a grid needs every side sized, and the contract fixes only the
longest one. Kit mode's K clauses are where that belongs.

## Decision

- **Four profiles,** each a file in `profiles/`:

  | Profile | Triangles | Texture | LODs | Origin | Front |
  |---|---|---|---|---|---|
  | `vehicle` | 40k | 2048 | 1, .5, .25, .125 | base centre | required |
  | `character` | 30k | 2048 | 1, .5, .25 | base centre | required |
  | `handheld` | 8k | 1024 | 1, .5, .25 | grip | required |
  | `small_item` | 5k | 512 | 1, .5, .25 | base centre | optional |

  None relaxes a clause. All generate at TRELLIS.2 `512` until the live batch
  says otherwise; vehicle and character are the profiles where decision
  0010's re-test of `1024_cascade` at a larger budget can happen. Keywords
  never point to two profiles (a test checks), and irregular plurals are
  listed as their own words (`wolves`, `knives`).
- **Three new profile settings.** `origin: grip`; `front_required` (a
  contract rule, A3); `staging`, a phrase for the concept prompt (not a
  contract rule, like `keywords`). Neither of the last two reaches Blender.
- **Staging.** The profile's phrase is appended to the prompt a round of
  concepts is drawn from: "a steel sword, standing upright on its end, handle
  at the bottom, its whole length in view". It uses the requested profile; the
  classifier's suggestion only from the second round, because the classifier
  runs beside the first and the first round's prompt must not depend on which
  finished first. Edits and other views are drawn from an image that already
  shows the pose, so they get none. It is added on the worker's side: the GPU
  server's template is unchanged and needs no new image. Each candidate keeps
  the phrase it was drawn with (`concept_paths[].staging`).
- **The front is chosen at the asset gate.** The preview already renders the
  raw mesh from four sides a quarter turn apart (front, right, back, left),
  starting at the side that faces +Z. The gate offers those four images; the
  one picked is stored as `part_jobs.raw_front` and in the decision's subject
  (migration 0015). Normalize turns that side to face +Z after standing the
  mesh up: right is −90° about up, back 180°, left +90°. A test renders a box
  with a red block on one side and checks the view that shows the block is the
  one that turns it to +Z.
  - Pre-checked: the judge's answer, else "front" (as generated) for a
    profile that does not require one. For `front_required`, nothing: the
    reviewer must click, and accepting without a front is refused.
  - **The asset judge answers it too** (`front`, one of the four or "" when
    it cannot tell; `judgements.front`). The profile line it reads says when
    the front matters. In auto mode, and for suggest mode's timeout, an
    accept without a front waits for a person when the profile requires one.
    The eval reports "same front, when both accepted" once decisions with a
    front exist.
  - **Known limit:** the views are stood up by the generator's up direction.
    If the reviewer changes up, the front is still taken from those views and
    applied after the new up's turn, which they cannot see beforehand. The
    generator's up has been right on every real mesh so far.
- **The grip** (`src/assetpipe/contract/grip.py`). The upright item is cut
  across at 32 heights; each cut's width is the widest side of its
  cross-section, taken from where the cut crosses the mesh's edges (a
  decimated handle has no vertices along its shaft). A cut is scored by the
  widest of itself and its neighbours, so a rounded pommel, narrow only at its
  tip, does not count. In the lower 60%, the best-scored cut is the grip's
  centre; the band runs on while cuts stay within 1.25× its width. The origin
  is the band's middle, at the centre of its cross-section. A clear handle is
  a band at most 0.7 of the widest cut and at least 3 cuts tall; without one
  (a ball, a mug) the origin goes to the base. Normalize carries a copy of the
  finder (it cannot import the package) and a test runs both on the same
  meshes, as for the LOD targets.
- **Contract version 5.**
  - **A1** judges a grip origin by finding the band again, independently:
    the origin must lie inside the band and its cross-section, or at the base
    when there is no clear handle. Near the line between the two, each side is
    taken 0.1 wider, so a file that only just counts one way here after
    normalize decided the other is not quarantined for it.
  - **A1g** (warning, grip profiles only): the origin is on a grip, not at the
    base.
  - **A3** (hard, `front_required` profiles only): a front was recorded. Like
    A2, exact: someone chose it. Whether it is the right side is the gate's
    and the judge's question, not the contract's.
  - A clause that does not apply to a profile returns nothing and is left out
    of the report. A1g and A3 judge LOD0 only, like A1 and B1.
- **The classifier's version names the profiles it chose among.** Both
  classifiers' versions gain `+profiles@<hash>` of the names, descriptions
  and keywords, so agreement from before and after four new profiles is never
  counted together, and the next profile edit starts a new record by itself.

## Consequences

- Six profiles on the New job form and in the classifier, with no form or
  classifier change: both read the folder.
- Migration 0015: `part_jobs.raw_front`, `judgements.front`, each limited to
  the four views.
- Assets accepted before migration 0015 have no front; normalize leaves them
  as generated, and only a `front_required` profile's A3 would refuse one.
- The asset judge's prompt changed, so it is a new judge version with an
  empty agreement record.

## The live check (7 Nov, RTX 3090 at $0.29/h, $0.48 charged)

20 prompts, five per new profile, each line naming its profile, in suggest
mode on one rental: 82 minutes from contract to release, 12 of them booting.
18 assets cataloged, about $0.027 each; every hard clause passed on them.

| Profile | Cataloged | Not shipped | Warnings on LOD0 |
|---|---|---|---|
| vehicle | 3 of 5 | the hatchback, rejected at the asset gate (artifacts on the side the concept hid, F24); the rowing boat, moved to prop | C5, C6; D3 on 2 |
| character | 4 of 5 | the knight, quarantined by D4: LOD1 and LOD2 lost 11% of one side, a thin part meshoptimizer drops (F25) | C5, C6; D3 on 2 |
| handheld | 5 of 5 | | C6; A1g on the torch |
| small_item | 5 of 5 | | C5, C6 on some; the apple none |

- **The front reached the catalog.** All 19 asset accepts recorded one: the
  truck was turned from its left view and the wagon from its right; the
  rest faced front as generated. The asset judge named a front on all 4
  meshes it judged, starting with the hatchback: "the front view shows the
  grille and headlamps".
- **Previews came too late for most asset gates.** The preview stage runs on
  the one general worker, behind normalize's bakes (minutes each, at 2048
  px), so most meshes reached the asset gate before their four views, and
  were decided before the asset judge could run: 25 previews rendered, 4
  were judged. Open: run previews ahead of normalize in the claim order, or
  a second worker (`--scale worker=2`).
- **The grip** was found on 4 of 5 handheld items (the longsword's band was
  3 cuts tall, the shortest that counts). The torch's head is barely wider
  than its shaft (0.73 of the widest cut, over the 0.7 line), so its origin
  went to the base and A1g warned, as designed.
- **Staging** reached every first round. It also misfired once: "all of its
  wheels or supports visible" drew wheels under the rowing boat on three
  regenerates, because staging and the gate's pre-selection followed the
  requested vehicle while the reviewer kept picking prop. Fixed the same day:
  a regenerate or an edit records the profile picked, and the next round
  follows it; the vehicle profile has no staging phrase now (the template
  already asks for every part to be visible). The boat shipped as a prop
  after an edit.
- **Tuned:** vehicle and character allow 24 MiB before D3 warns (2048 px
  maps made files up to 21 MB). The budgets held: every asset used 96–99% of
  its profile's triangles.
- **The judge** suggested accept on every concept round at confidence 0.4 to
  0.7, mostly flagged, so the timeout applied none; every gate was a
  person's decision.
- Also covers step 7's live check: a batch of more than ten prompts in
  suggest mode on one on-demand rental, its page showing the total and the
  cost per asset.

