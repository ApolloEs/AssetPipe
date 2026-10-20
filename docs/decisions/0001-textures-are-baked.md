# 0001: Textures are baked onto the normalized mesh

Status: accepted, 20 Oct 2026. Settles F4, F5 and F7, which the addendum left open.

## Context

Normalize decimates the generator's mesh (often 100k+ triangles down to the
profile's 20k) and gives it fresh UVs, because the contract needs UVs that
stay inside 0–1 and never overlap (E1, E2). The generator's textures were
painted for its own UVs, so after that step they no longer line up.

Generator output varies: palette UVs where many faces share one swatch and
overlap by design, per-asset atlases, tiled textures, several materials,
alpha-cut leaf cards. Decimation also removes surface detail.

## Decision

- **F5: always bake.** Normalize keeps a copy of the cleaned full-detail mesh.
  It decimates and re-unwraps the asset, then bakes from the copy onto the
  asset in Cycles on the CPU (selected-to-active, short rays). Every asset
  ships one material with one set of textures, whatever the input looked like.
- **F4: three maps, always.**
  - base colour, with alpha when the source has cutouts, exported as `alphaMode: MASK`
  - metallic-roughness, packed as glTF expects (G roughness, B metallic)
  - a tangent-space normal map, which gives back the detail decimation removed

  Contract clause **E3** (hard) requires all three, embedded, on every material.
- **F7: lightmap UVs.** A second UV set with wider island margins, exported
  as TEXCOORD_1 and in the FBX. Contract clause **E4** checks it as a warning:
  present, inside 0–1, not overlapping.
- The catalog turntable renders the asset in its baked materials, not clay.

Base colour, alpha and metallic are read straight from each source
material's Principled inputs through a temporary emission shader. Cycles'
diffuse-colour pass would be wrong here: it is black wherever a material is
metallic.

## Rejected

- **Keep the original UVs when they are valid, bake otherwise.** Faster for
  clean inputs, but two code paths, and decimation smears UVs at seams.
  Palette-style UVs would always take the bake path anyway.
- **Ship untextured.** Simplest and honest, but it throws away all the
  generator's colour.

## Consequences

- `CONTRACT_VERSION` is "2". Results under version 1 stay in the database but
  leave the dashboard's clause chart, which counts the current contract only.
- Profiles gain `texture_size` (default 1024): what normalize bakes. It is a
  power of two and no larger than `max_texture_size`, which D2 enforces.
- gltfpack runs with `-kv`. Without it, it drops TEXCOORD_1, because no
  material reads it. Optimize re-runs E3 after packing.
- The FBX embeds base colour and normal. FBX has no packed metallic-roughness
  map, so only the GLB carries all three.
- C3 (duplicate vertices) compares every stored attribute, lightmap UVs and
  tangents included. Vertices split at a lightmap seam are not duplicates.
- A bake takes a few seconds per asset (under a second per pass at 1024 px on
  the fixtures), far inside normalize's 600 s timeout.
- The Kenney fixtures use `KHR_materials_unlit`, which trimesh drops.
  `fixtures/dirty.py` now writes those materials as rough non-metals.
  Otherwise glTF's default of metallic 1 would turn them into chrome.
