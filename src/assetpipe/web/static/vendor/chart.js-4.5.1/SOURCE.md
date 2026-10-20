# Chart.js 4.5.1 (vendored)

- Package: `chart.js` 4.5.1, from the npm registry
- File: `dist/chart.umd.min.js`, the standalone UMD build (sets `window.Chart`)
- Integrity: the tarball matched the registry's published `dist.integrity` (SHA-512) when copied;
  SHA-256 of `chart.umd.min.js`: `48444a82d4edcb5bec0f1965faacdde18d9c17db3063d042abada2f705c9f54a`
- Licence: MIT, see `LICENSE` beside this file (kept as the licence requires)

Vendored instead of loaded from a CDN so the dashboard works offline and the
version only changes when this folder does. To upgrade, add a new versioned
folder and point `templates/dashboard.html` at it.

The source map the file names at its end is not vendored; a browser only asks
for it with its developer tools open, and a 404 there is harmless.
