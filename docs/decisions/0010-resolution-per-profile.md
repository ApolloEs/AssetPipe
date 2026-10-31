# 0010: TRELLIS.2's resolution, per profile: 512 for both

Status: accepted, 31 Oct 2026. Measured on a rented A40 the same day.

## Context

Every job's first mesh ran at the worker's `TRELLIS_PIPELINE_TYPE=512`. That
setting was a guess from decision 0004, where the fern's leaflets merged into
coarser fronds at 512. TRELLIS.2 also offers `1024` and `1024_cascade`, at
two to six times the GPU time. Step 3 put dollars on every asset (decision
0009), so the trade could finally be measured.

## Decision

- **Generation settings per job and per profile.**
  - Profiles name them as `generation: {trellis2: {pipeline_type: …}}`.
  - A job can ask for its own: `"generation"` in `POST /assets`, or the New
    job form's Advanced section.
  - A mesh takes the first of these that names a setting:
    1. an asset-gate Regenerate that chose one (decision 0008);
    2. the job's own;
    3. its profile's;
    4. `TRELLIS_PIPELINE_TYPE`.
  - Migration 0011 adds `jobs.generation`, and `part_jobs.mesh_generation`.
    The latter records what each mesh was actually made with and where the
    setting came from, plus what TRELLIS.2 measured: faces sampled before
    simplifying, sample and export time, and peak VRAM.
  - The model version no longer names the resolution: it is per mesh now.
- **Studies.** `python -m assetpipe.study submit studies/<name>.yaml` submits
  each prompt once per variant, with one fixed seed per prompt, so the
  concepts match. `/studies/<name>` shows them side by side.
- **Both profiles default to 512**, from the study below.
  - `1024` and `1024_cascade` stay available per job and at the asset gate.
  - When a finer setting is wanted, prefer `1024_cascade`: it was faster than
    `1024` in 5 of 6 prompts, for the same detail.
- **Re-test once a profile has a larger triangle budget** (a hero prop, or
  LOD0 in LONGPLAN step 5). Under today's 20k budget the extra detail cannot
  survive (below).

## The study (31 Oct, RTX A40 48 GB at $0.567/h, $0.72)

Six prompts, each at 512, 1024 and 1024_cascade with one seed. The same
concept was picked in every column; the page checked that each row's three
source images were identical, and all six rows were. Every asset was
accepted, so all 18 reached the contract.

| Prompt (profile) | Mesh GPU-s: 512 / 1024 / cascade | Faces sampled, millions | C5 open edges | C6 pieces | Best look |
|---|---|---|---|---|---|
| Spindle-back chair (prop) | 36 / 77 / 59 | 1.0 / 4.1 / 4.1 | 0 / 18 / 3 | 19 / 15 / 22 | all equal: spindles intact at 512 |
| Wrought-iron lantern (prop) | 89 / 88 / 69 | 2.2 / 8.8 / 8.8 | 331 / 3,023 / 2,424 | 87 / 429 / 300 | **512**; cascade quarantined (C4) |
| Barrel with iron hoops (prop) | 48 / 211 / 168 | 5.9 / 23.7 / 25.5 | 3,391 / 1,904 / 2,794 | 536 / 229 / 352 | 1024; 512 has a stray spike, cascade torn hoops |
| Small potted fern (foliage) | 36 / 77 / 78 | 2.0 / 10.5 / 7.8 | 266 / 7,991 / 4,526 | 66 / 1,376 / 746 | **512, clearly**: both 1024s torn and ragged |
| Young birch sapling (foliage) | 93 / 71 / 36 | 0.10 / 0.44 / 0.40 | 23 / 53 / 44 | 10 / 18 / 21 | all equal |
| Flowering lavender (foliage) | 67 / 240 / 231 | 6.2 / 30.1 / 26.2 | 8,294 / 18,786 / 14,785 | 1,656 / 3,069 / 3,128 | none: broken at every setting |

- **The finer settings sample 4–5× the faces, and the shipped asset loses it.**
  - TRELLIS.2's exporter decimates to 1.5× the profile's budget (about
    29k triangles at every setting).
  - Normalize then cuts to the 20k budget (15.5k–19.4k shipped).
  - Denser samples fragment more under those cuts: C5 and C6 rose 2–30× for
    the fern, the lantern and the lavender.
  - The fern, the case decision 0004 named for 1024, came out best at 512.
- **One quarantine.** The lantern at 1024_cascade had 2 inconsistently wound
  edges (C4, hard for props), in a mesh with 300 pieces.
- **GPU time, against 512:**
  - `1024` took ×0.8–4.4;
  - `1024_cascade` took ×0.4–3.5;
  - the run-to-run spread is wide: the sapling at 512 took 93 s.
- **What a mesh costs:** its own GPU time came to $0.006–0.038 at this rate.
  With its share of the session, a job came to $0.025–0.074, the dear ones
  being the 1024 barrel and lavender.
- **The charge.**
  - The session was up 63 min, 10 of them booting, and was estimated at
    $0.594 from $/h.
  - vast.ai charged $0.724 once settled. The difference is about 55 GB of
    weights downloaded at boot, which $/h leaves out.
  - The 18 jobs add up to $0.726: the charge plus the classifier's calls.
- **VRAM: not measured reliably (finding F26).**
  - `peak_vram_gb` is PyTorch's allocated peak. It leaves out the CUDA
    context, the allocator's cache and the mesh libraries' own memory: it read
    3.1 GB for the chair at both 512 and 1024.
  - It still rose to 15–17 GB for the barrel and the lavender at the 1024
    settings. On a 24 GB card those are at risk once the uncounted memory is
    added, one more reason to keep 512 as the default there.

## Found along the way

- **F25, stray slivers shrink assets.**
  - In 4 of 18 assets, one long thin strand stretches the bounding box:
    lantern 1024, barrel 512, lavender 512 and lavender 1024_cascade.
  - Normalize then scales the whole object down to fit the declared size,
    and the contract passes, since it measures the box.
  - It happens at every setting. Recorded; where to fix it is open.
- **F26, the VRAM figure undercounts** (above). The fix is to sample the card's
  used memory during the call.
- The dashboard's Choose a card list shows no VRAM, so a 24 GB card cannot be
  told from a 48 GB one before renting. Recorded.
