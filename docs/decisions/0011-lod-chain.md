# 0011: The LOD chain

Status: accepted, 31 Oct 2026. Checked on the 14 stored TRELLIS.2 meshes the
same day.

## Context

Every asset shipped one detail level: about 19k triangles, 1024 px textures.
An engine shows distant objects with cheaper levels and switches between
them, so a usable asset brings its own chain. Unity and Unreal both read a
chain from one FBX.

## Decision

- **Levels per profile.** `lods:` in `profiles/*.yaml` lists each level's
  share of LOD0's triangles, starting at 1.0 and strictly decreasing, at most
  four levels.
  - Both profiles: `[1.0, 0.5, 0.25]`. Foliage was to start with two
    levels, in case leaves broke first; all 6 real foliage meshes made a
    clean three-level chain (below).
  - Textures halve at each level: 1024, 512, 256. The last must stay at
    64 px or more.
  - A level aimed under 200 triangles is not made: the chain ends early
    (a 600-triangle LOD0 gets LOD1 only). The contract computes the same
    targets (`lod_targets`), and a test runs both.
- **Each level is LOD0 simplified by meshoptimizer**, not Blender's collapse
  decimation (below for why).
  - normalize exports LOD0's triangles alone and runs `gltfpack -si <share>
    -sp -se 0.05 -noq` once per level, from LOD0 each time, so errors never
    pile up.
  - meshoptimizer folds both sides of a thin sheet onto the same points, and
    Blender drops those duplicate faces on import: a level landed up to 17%
    short. So a level more than 5% from its target is asked for again, its
    share scaled by how short it fell (at most 4 tries).
  - Folds are removed, as after each pass of LOD0's decimation: left in,
    they overlapped a flower's LOD1 UVs past E2's limit (0.23%).
  - Then the same `final_cleanup` as LOD0 (crowded edges split for C1,
    slivers removed), with one difference: a level's faces keep the way
    they face. meshoptimizer keeps the winding of every LOD0 face it keeps,
    so each already faces the way LOD0 does there. LOD0's step that turns
    whole pieces to agree with their neighbours turned half of a
    typewriter's LOD1 inside out (C4: signed volume −0.0066 m³ against
    LOD0's +0.0016). Where kept faces disagree along an edge, the edge is
    split instead: a seam, which C5 only warns about.
  - The level is shaded smooth. gltfpack's file has no normals, so Blender
    imports it flat, and every triangle would export with three vertices of
    its own: faceted, and half again as large.
  - Levels are never placed again. meshoptimizer only moves a vertex onto
    another, so a level keeps LOD0's coordinates, origin and scale, and
    never reaches outside LOD0's box.
- **Each level is unwrapped and baked on its own**, from the full-detail
  source, at its own texture size, with its own material (`asset_LOD1`,
  images `base_color_LOD1`, …). Sharing LOD0's UVs would carry islands made
  for 1024 px down to 256 px, and LOD0's normal map would not match the
  simpler surface.
- **Files.**
  - One GLB per level: `asset.glb` (LOD0, as before), `asset_lod1.glb`, ….
  - One FBX with every level: an empty `asset` whose `fbx_type` custom
    property is `LodGroup` (Blender 5.2's exporter writes it as the node's
    type), holding `asset_LOD0`, `asset_LOD1`, …. Unity builds an LOD Group
    from the `_LODn` names; Unreal reads the LodGroup node. Neither was
    checked by hand yet.
  - A profile with one level ships exactly what it shipped before.
- **Contract version 4.**
  - Every level gets the mesh clauses and the format clause, at the same
    severities and with the profile's relaxations: each level ships.
  - **Except placement.** A1 (origin) and B1 (declared size) run on LOD0
    only: a level has LOD0's origin and scale by construction, and
    simplifying loses a little at the edges (up to 2.7% of the size on real
    foliage), which A1's 0.5% would quarantine for nothing anyone could see.
  - **D4, the chain** (hard, recorded once, at LOD0): every level the
    profile asks for is there and no other; each within 10% of its target;
    each with fewer triangles than the level above; textures at
    `texture_size >> n`; each inside LOD0's box (0.1% allowed for rounding);
    no side more than 5% of the size short of LOD0's (a part gone).
  - **A hard failure on any level quarantines the asset**, and the verdict
    names the level: "quarantined: C1 manifold (LOD2)".
- **Downstream.**
  - optimize runs gltfpack on every level and checks format, P1 and E3 per
    level.
  - catalog ships every level's GLB beside the asset. The turntable is
    LOD0's.
  - Migration 0012: `part_jobs.normalized_lods`, `part_jobs.optimized_lods`
    and `assets.lods` list the levels after LOD0 (NULL: made before 0012;
    `[]`: one level). `validation_results.lod` says which level a row judged,
    and the unique key becomes (task, clause, level).
  - The job page switches its viewer between levels, offers each GLB, and
    shows a Level column in contract tables. Catalog cards count the levels.
    The dashboard counts the cheaper levels' clause results on rows of their
    own. The studies page reads LOD0's rows only.

## Why meshoptimizer: Blender's collapse stalls on real meshes

The plan was to decimate each level from LOD0 with normalize's own
`decimate()`. On the 14 stored meshes, with three levels each:

- **11 of 14 stalled** above a level's target: collapse stopped removing
  faces at 55–90% of LOD0, whatever the target. The worst, the 1024_cascade
  typewriter on white, would not go under 17,583 of its 19,773.
- Collapsing from the full-detail mesh instead hit the same floor (palm
  13,112; typewriter 17,597), so the floor belongs to the mesh.
- What is left at the floor is the main body, with thousands of open edges:
  the hairline slits `clean_geometry` cuts so no edge has three faces (C1).
  Blender's collapse refuses an edge whose removal would join two boundary
  vertices across a slit. Stripping UVs and normals changed nothing.
- **The 3 that made their chain all failed A1 at LOD2**, one also B1:
  collapse places merged vertices where the surface fits best, and pushed a
  flower's lowest point 11 mm under its base.
- **Welding past the stall** (merging vertices within a growing radius, then
  collapsing again) reached every target, but dropped thin parts (a sheet of
  paper), left about 1,200 edges with three faces, and moved LOD2's surface
  past the bake's reach: it baked black.
- **meshoptimizer** reached every LOD1 target within 5% at its default
  error limit. LOD2 on props needed `-se 0.05` (5% of the size): at the
  default 1% it stopped at up to 1.9× the target.

## The check (31 Oct, the 14 meshes from the TRELLIS.2 spike)

Each mesh was normalized with `[1.0, 0.5, 0.25]` (foliage too, to see
whether it earns three levels), judged level by level with glTF-Validator,
packed with gltfpack and judged again, and rendered level by level.

| Mesh (profile) | Triangles LOD0 / 1 / 2 | Off target, LOD1 / 2 | Lost at an edge, LOD1 / 2 | Packed size LOD0 / 1 / 2 | Normalize | Hard failures |
|---|---|---|---|---|---|---|
| autumn-tree-1024_cascade (foliage) | 17,620 / 8,760 / 4,369 | -1% / -1% | 0.4% / 1.2% | 4.9 / 1.5 / 0.4 MB | 34 s | none |
| autumn-tree-512 (foliage) | 18,574 / 9,344 / 4,701 | +1% / +1% | 0.8% / 3.0% | 5.4 / 1.6 / 0.4 MB | 33 s | none |
| palm-1024_cascade (foliage) | 16,762 / 8,174 / 4,075 | -2% / -3% | 2.5% / 2.5% | 6.3 / 1.8 / 0.4 MB | 30 s | none |
| palm-512 (foliage) | 18,042 / 9,018 / 4,636 | -0% / +3% | 0.4% / 2.7% | 5.3 / 1.6 / 0.4 MB | 28 s | none |
| potted-flower-1024_cascade (foliage) | 17,934 / 8,877 / 4,479 | -1% / -0% | 2.2% / 2.2% | 5.5 / 1.7 / 0.5 MB | 31 s | none |
| potted-flower-512 (foliage) | 19,047 / 9,582 / 4,812 | +1% / +1% | 0.1% / 1.5% | 5.1 / 1.7 / 0.5 MB | 33 s | none |
| siege-engine-1024_cascade (prop) | 17,714 / 8,820 / 4,369 | -0% / -1% | 0.3% / 0.5% | 6.4 / 1.9 / 0.5 MB | 38 s | none |
| siege-engine-512 (prop) | 18,894 / 9,008 / 4,758 | -5% / +1% | 0.0% / 0.0% | 6.0 / 1.8 / 0.5 MB | 34 s | none |
| typewriter-1024_cascade (prop) | 17,152 / 8,776 / 4,300 | +2% / +0% | 0.0% / 0.3% | 6.2 / 1.8 / 0.4 MB | 35 s | none |
| typewriter-512 (prop) | 18,116 / 9,363 / 4,636 | +3% / +2% | 0.0% / 0.1% | 5.9 / 1.8 / 0.4 MB | 36 s | none |
| typewriter-on-white-1024_cascade (prop) | 19,698 / 10,324 / 4,938 | +5% / +0% | 9.0% / 9.0% | 6.2 / 1.7 / 0.3 MB | 33 s | C4@2(hard), D4(hard) |
| typewriter-on-white-512 (prop) | 18,600 / 9,336 / 4,655 | +0% / +0% | 0.3% / 0.4% | 6.3 / 1.8 / 0.5 MB | 39 s | none |
| wagon-1024_cascade (prop) | 18,197 / 9,152 / 4,665 | +1% / +3% | 0.4% / 0.4% | 6.5 / 2.0 / 0.5 MB | 34 s | none |
| wagon-512 (prop) | 19,070 / 9,103 / 4,819 | -5% / +1% | 0.0% / 0.3% | 6.3 / 1.9 / 0.5 MB | 29 s | none |

- **13 of 14 ship a clean three-level chain**: every level within 5% of
  its target, warnings only (C5 seams, C6 pieces, E5 below). LOD1 is hard to
  tell from LOD0 in a turntable; LOD2 keeps the silhouette and colours, with
  thinner leaves and coarser small parts.
- **One is quarantined, rightly.** The 1024_cascade typewriter on white has a
  stray speck floating above it (F25), which sets LOD0's height. The levels
  drop it, so D4 sees 9% of the size gone. Its LOD2 also fails C4 on the
  sign of its volume, which is noise on a mesh this open: +0.0003 m³ at LOD0,
  −0.00006 at LOD2, every edge wound consistently.
- **Texture use falls with each level (E5, a warning).** The share of the
  texture the UVs cover: 17–30% at LOD0, 7–16% at LOD1 (E5 warns on 5),
  0.8–4.2% at LOD2 (warns on all 14). The 2-pixel gaps between thousands of
  islands cost far more of a 256 px texture. Fine at the distance LOD2 is
  shown; fewer islands for the levels is the fix, not done here.
- **Time and size.** Normalize took 28–39 s with the chain (alongside the
  test suite), against 16–19 s for LOD0 alone in the spike. Packed, LOD1 is
  about 30% of LOD0's bytes and LOD2 about 8%.
- **Retries.** All but two levels needed a second gltfpack run, and two a
  third, all for the faces Blender drops on import.

## Found along the way: two seams, for LOD0 too

The levels' cleanup is LOD0's (`final_cleanup`), so both fixes apply to every
asset, not only the chain.

- **Edges no winding fits.** A piece joined to itself the wrong way round,
  like a twisted strip, cannot be wound consistently: one edge stays walked
  the same way by both its faces, a hard C4 failure for a prop. It quarantined
  a siege engine's LOD2 here, and probably the 1024_cascade lantern's LOD0
  in the resolution study (2 such edges, decision 0010). After the winding
  pass, such an edge is now split into a hairline seam, as an edge with
  three faces already was for C1: C5 warns about it, nothing is quarantined.
- **Split copies that stayed together.** A split edge's copies are nudged a
  hairline apart, so the contract's weld (positions to a micrometre) keeps
  them apart. Each was moved into its own faces; where both faces lie on the
  same side of the edge (a fold), both copies moved the same way and ended
  0.2–1 µm apart, and the weld joined them again: 62 pairs in a
  typewriter's LOD1, 104 in another's LOD2 (C4). Each copy now moves a
  different number of hairlines (one, two, three…), so no two land together.

## Not done

- Importing the FBX into Unity and Unreal by hand. Unreal has been reported
  to swap LOD0 and LOD1 on some imports; the README says to check.
- Screen sizes (when an engine switches) are left to the engine's defaults.
- Texture use at LOD2 (0.8–4.2%, above): fewer, larger UV islands for the
  cheaper levels, or a larger texture for them.
