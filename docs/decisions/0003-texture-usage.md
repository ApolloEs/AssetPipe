# 0003: The contract warns when a texture is mostly empty (E5)

Status: accepted, 23 Oct 2026. Contract version 3.

## Context

The first TRELLIS.2 meshes went through normalize with every texturing clause
passing: UVs inside 0–1 (E1), no overlap (E2), every map present (E3). Yet
their UV islands covered **0.3%** of the texture. Smart UV Project cut each
real mesh into 4,500–7,300 islands and gave every island a margin of 2% of
the texture's width, so the margins took the space and the islands shrank to
specks. Every baked map would have been a blur, and no clause noticed.
Normalize now packs with gaps in pixels and covers about 30%, but nothing
would catch the next regression of this kind.

## Decision

- **New clause E5, "texture space used":** the share of the 1024 × 1024 texel
  grid that the texture UV triangles cover, drawn exactly as E2 draws them.
- **A warning, not a hard rule.** A sparse texture makes an asset blurry, not
  broken. A person can still accept it, and the dashboard and job page show it.
  Hard rules stay for what is wrong, not for what is merely poor.
- **The threshold is 10%.** Fixture assets cover about 46%, real generator meshes
  about 28–30% after the fix, and the defect that prompted this was 0.3%. 10%
  sits well clear of good assets and far above the failure. Chosen, not derived:
  the tests (a well-used box passes; the same UVs shrunk tenfold warn) keep it honest.
- `CONTRACT_VERSION` is 3. Results recorded under version 2 stay as they were,
  and the dashboard's per-clause chart shows the current version only.
