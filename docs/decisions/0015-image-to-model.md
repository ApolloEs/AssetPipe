# 0015: Image to model, from your own image

Status: done, 9 Nov 2026. Built 7 Nov; see the live check below.

## Context

Every job started from a prompt: FLUX.2 [klein] drew four concepts and one was
meshed. Often the picture already exists: a photo of a real object, a drawing,
an image found online. Step 9 of the long plan lets a job start from it. Two
things had to be settled first: what the job's prompt becomes, and what the
asset's licence is when the picture is someone else's.

## Decision

- **An upload is the job's one candidate.** `POST /assets` takes an optional
  `image`: base64 PNG or JPEG data, its origin, its licence, and optionally an
  attribution, a link and a filename. The New job form sends the same fields
  from a file input. The job is inserted directly at `CONCEPT_REVIEW` with
  `concept_paths = [{path, seed: <job seed>, source: "upload"}]`. Only the
  classify task is queued; there is no concept task.
  - Nothing waits for the GPU, so an upload job never triggers a rental while
    collecting. At the gate it counts as "at a gate", which holds a running
    rental for the grace period like any gate. Once accepted, its mesh task
    is ordinary demand.
  - The candidate carries the job's seed because Other views draws each
    candidate's views from its seed.
- **The prompt is still required,** as a short description of the object.
  The classifier, the concept judge, Edit and Other views all read it (the GPU
  server refuses an empty prompt for the last two). No captioning call, and
  no change downstream.
- **Cleaned on the way in** (`src/assetpipe/uploads.py`):
  - Format and size: PNG or JPEG only, recognised by content rather than by
    filename; up to 20 MB (the GPU server's limit) and 40 megapixels, checked
    before decoding.
  - Cleaning: the EXIF rotation is applied and all metadata dropped (a phone
    photo carries its GPS position). Alpha is kept, the longest side scaled
    to 2048 (TRELLIS.2 reads ~518 px), and the result saved as PNG, the only
    format the GPU server takes.
  - Storage: `storage/uploads/<sha[:2]>/<sha>.png`, named by the sha256 of the
    uploaded bytes and written atomically. It lives outside `tasks/`, so no
    attempt's cleanup can delete it. A retried submit reuses the same file.
  - Order: validation only reads and cleans. The web process writes the file
    just before the job's transaction.
- **Both licences are recorded, side by side.**
  - The asset keeps the generator's `output_licence` (LicenseRef-Proprietary
    by default, decision 0006). `jobs.source_image` keeps what you declared:
    origin (`own`, `licensed`, `unknown`), licence (SPDX), attribution and
    link. The job page and the catalog show both.
  - No combined licence is worked out: whether a CC BY-SA photo makes the
    mesh a share-alike derivative is a legal question, not a contract rule.
    The record states the facts.
  - A CC BY licence requires an attribution at submit. `NOASSERTION` (unknown)
    is accepted at submit, with a warning on the form.
- **Contract version 6: F1 needs the image's licence.** For a job from your
  own image, a missing licence or `NOASSERTION` counts as missing
  (`source_image_licence`), so the asset is quarantined. Generated jobs are
  judged as before.
- **The concept gate:**
  - **No Regenerate.** It would draw new images from the description and
    replace yours, so the button is hidden and the service refuses it.
  - **Edit** redraws from your image as usual. Your image is put back as
    candidate 1 of the edited round, and the drawn ones are marked
    `derived_from: "upload"`, since your declared licence covers them too.
  - **Back from the asset gate** without an instruction returns straight to
    the concept gate with your image, and draws nothing. With an instruction
    it is an Edit.
  - **The judge** never regenerates an upload job. A regenerate verdict waits
    for a person, in auto mode and at suggest mode's timeout. The prompt
    files are unchanged, so the judges' versions and agreement records carry
    on.
- **The model version comes from the mesh stage.** The concept stage was the
  only writer of `jobs.provider_model_version`, which F1 requires. The mesh
  stage now fills it in when it is still empty.
- **The fixture provider** gives any image that is not one of its own a
  fixture picked by the image's hash, so upload jobs run offline and in tests.
- **Batches take prompts only.** A CSV line cannot carry an image; a folder
  of images per batch can come later if it is wanted.

## Consequences

- Migration 0016: `jobs.source_image` (JSONB, NULL for generated jobs, with a
  path and a licence when set).
- An upload job writes no `image_generation` cost event: it drew no images,
  so its cost is the mesh and later stages only, and it is never flagged as
  partial.
- Flask now caps request bodies at 32 MB (`MAX_CONTENT_LENGTH`): a 20 MB
  image, base64-encoded in JSON, is about 27 MB.
- A refused form cannot keep the chosen file (browsers never refill a file
  input), so the error asks for the image again.

## The live check, 9 Nov 2026

- **A phone photo on a busy background reached the catalog.** "cocacola can",
  1536 x 2048 after cleaning, licence `LicenseRef-Own-Work`, went through both
  gates with one re-mesh asked for at the asset gate. F1 passed, and the job
  page shows the image and its licence beside the generator's.
- **An image with an unknown licence was quarantined.** "wooden chest full of
  goodies", `NOASSERTION`, was meshed and accepted at the asset gate; validate
  failed F1 with `source_image_licence` missing, as designed.
- **The drawing was skipped, by choice.** This step's "Done when" asks for one
  uploaded image; a drawing was only how the check was first described.
- **Two of the three rentals died.** An A10 ($0.16) and an RTX 4090 ($0.09) each
  ended with "the GPU server stopped answering for 2 min"; a second RTX 4090
  ($0.37) finished the work, $0.63 in all. During the first failure, SSH timed
  out and vast.ai's name did not resolve from here, which points to this
  machine's network, but the cause is not established. Both jobs' meshes
  survived by retrying, each using 2 of its 3 attempts, so a third lost session
  in a row could fail a job.
