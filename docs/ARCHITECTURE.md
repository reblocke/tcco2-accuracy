# Architecture

## Package Layout
The Python package lives under `src/tcco2_accuracy/`. The pure numerical source
of truth is `src/tcco2_accuracy/core/`, which owns corrected Conway-input agreement calculations,
bootstrap uncertainty, simulation, inverse inference, conditional classification,
two-stage calculations, PaCO2 subgrouping, prior-bin expansion, and validation.

`src/tcco2_accuracy/data.py` owns repository paths and file loading. Top-level
modules such as `tcco2_accuracy.inference` remain import-compatible wrappers for
the core layer. `src/tcco2_accuracy/reporting/` builds manuscript/reviewer
tables, figure-data CSVs, and result snippets; `src/tcco2_accuracy/workflows/`
keeps command-facing orchestration entry points.

Tests live under `tests/core/`, `tests/contracts/`, `tests/workflows/`, and
`tests/e2e/`. Fixtures remain under `tests/fixtures/`.

## Manuscript workflow

The repository-root `analysis/` package verifies cached scientific inputs, selects the active policies and builds private figures, tables and their manifest. Pure model calculations live under `src/tcco2_accuracy/core/`. The [reproduction guide](../REPRODUCE.md) distinguishes the public fixture, empirical manuscript build and separate release commands.

## Static App
The app under `web/` is static HTML/CSS/JS. It uses:
- `web/assets/js/lookup.js` for exact conditional row selection and the variance display.
- `web/assets/js/app.js` for UI state, uploads, worker messages, and SVG rendering.
- `web/pyodide_worker.js` for Pyodide initialization and Python execution.
- `web/assets/data/` for generated staged public models and comparison data.
- `web/assets/py/` for generated staged Python source copied from an explicit allowlist.

The homepage displays approved conditional summary rows and rounded fixed-grid plotting coordinates. The advanced calculator uses uploaded priors and a setting-specific public kernel in the Python worker. The research page also explains signed disagreement for a future paired observation.

## Staging
`scripts/stage_web_python.py` copies only the browser-required Python allowlist
and default data assets into `web/`. It writes `web/assets/py/manifest.json`,
which records the bundle checksum and staged assets. The page pins the upload script by subresource integrity and names the worker by its content hash. The worker URL carries the page’s expected Python bundle checksum. Generated
`web/assets/py/` and `web/assets/data/` files are ignored by git and should not
be edited by hand.

Staged assets:
- The approved conditional lookup, rounded prediction plots, synthetic lookup, agreement summary and four public NPZ disagreement kernels
- Python source files required by the browser contract

## Data Strategy
The default conditional predictions come from the checksum-approved four-setting TriNetX summary lookup. Exact priors and full curves stay private. The advanced route processes uploaded priors client-side. Approved offline outputs belong in `.pytest_tmp/`, `.tmp/` or an explicitly approved external private workspace. Normalized restricted-derived weights can reconstruct the source distribution. [Release contract](data_release_contract.json)

## Privacy Boundary
The app has no backend, telemetry, persistence, or PHI-bearing URL state.
Browser CDN requests load runtime libraries only; user values and uploaded files
remain in the browser worker.
