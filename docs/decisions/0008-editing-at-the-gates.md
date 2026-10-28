# 0008: Editing at the gates: a concept edit, other views, a richer regenerate

Status: accepted, 28 Oct 2026.

## Context

TRELLIS.2 builds a mesh from one image. `Trellis2ImageTo3DPipeline.run()` takes
a single image; there is no multi-image mode like TRELLIS v1's. What the image
hides is guessed, so a spider with a leg behind its body can come out with
seven. Thin parts such as rope handles break at the 512 setting.

The gates could only re-roll:
- At the concept gate, Regenerate changed only the seed unless the prompt was
  amended. FLUX.2 [klein] changes little between seeds, and the Reason box,
  which looked like a place for instructions, never reached the generator
  (finding F22).
- At the asset gate, Regenerate changed only the mesh seed.

FLUX.2 [klein] takes reference images (`Flux2KleinPipeline(image=[…])`).

## Decision

- **Concept prompt, version 2.** It adds "three-quarter view from slightly
  above, every part clearly visible and none hidden behind another".
  `TEMPLATE_VERSION` goes into every job's provenance.
- **Concept gate:**
  - **Edit:** a candidate (or one of its views), plus an instruction, gives four
    redraws of that image (`POST /edit`). It is recorded as a regenerate whose
    `subject.edit` says what to redraw. The concept stage reads the latest
    decision's `edit`.
  - **Other views:** a job-level `views` task draws back, side and top of a
    candidate (`POST /views`) into `jobs.concept_views` (migration 0009). Any
    view can be accepted as the mesh source.
  - **F22 fixes:**
    - the page says what led to the round;
    - the prompt field is pre-filled;
    - Reason is labelled as recorded, not sent;
    - a plain Regenerate warns that only the seed changed.
- **Asset gate:**
  - **Regenerate** can mesh another image of the round (a candidate or a view),
    and at `1024_cascade` (`MeshParams.pipeline_type`, from the decision's
    `subject`).
  - **Back to the concept gate**, with an instruction (an edit of this mesh's
    image) or an amended prompt. The part waits meshless, and the next concept
    accept meshes the same part again, so a job keeps one part.

## What the real run showed (28 Oct, RTX A6000, $0.24)

The run used "a black spider".
- **Template v2:** the first round already showed the legs well. One of four
  candidates had all eight legs clear of the body, and the others hid one or two
  partly.
- **Edit works for appearance and parts, not for pose or angle.**
  - "Make the legs thicker and the body glossy" gave visibly thicker, segmented
    legs and a glossy body.
  - "All eight legs clearly visible and spread out" on an image where they
    already were gave near-copies.
- **Other views barely move the camera.**
  - With the candidate as reference, FLUX.2 [klein] keeps its composition: back
    and side came out almost identical to it. Top was somewhat more overhead.
  - So views do not reliably reveal what the candidate hides. Finding F24.
- **Asset gate:** regenerating from another candidate at `1024_cascade` took 74.8
  GPU-s, against 98.5 for the first mesh at 512. Run-to-run variance, not a
  speed-up: tests confirm the setting reaches the server.
- **Back to the concept gate:** worked with an instruction. The job returned to
  the concept gate, its part waited meshless, and the free fixture run took the
  same flow through to DONE with one part.

## Parked

- **Multi-view TRELLIS.2:** porting v1's multi-image sampling to v2.
- **A dedicated novel-view model** for true other angles (Zero123++, MV-Adapter
  and the like), each to be checked for its licence first.

Both are in LONGPLAN's parked list. The cheap levers above come first.
