# model-viewer 4.4.0 (vendored)

- Package: `@google/model-viewer` 4.4.0, from the npm registry
- File: `dist/model-viewer.min.js`, the standalone ES module with three.js bundled in
- Integrity: matched the registry's published `dist.integrity` (SHA-512) when copied
- Licence: Apache-2.0, see `LICENSE` beside this file (kept as the licence requires)

Vendored instead of loaded from a CDN so the gates work offline and the version
only changes when this folder does. To upgrade, add a new versioned folder and
point `templates/base.html` at it.

Not vendored: the Draco, KTX2 and meshopt decoders model-viewer downloads at
runtime for compressed models. The asset gate shows raw, uncompressed GLBs, and
the catalog shows gltfpack output that is quantized only (KHR_mesh_quantization,
which three.js reads natively), so neither needs them. Turning on gltfpack's
compression (`-cc`, `-tc`) would.
