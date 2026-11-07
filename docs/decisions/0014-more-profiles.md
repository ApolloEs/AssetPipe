# 0014: Four more profiles, the front, and the grip

Status: built, 8 Nov 2026. The live check (a 20-prompt batch, five per new
profile, in suggest mode on one rental) is still to run, and the profiles'
numbers are starting points it will tune.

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
