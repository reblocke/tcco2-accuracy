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

- `research.js` links the predicted PaCO₂, the plots across TcCO₂ readings and the arterial distribution on the homepage. `paired.js` runs the Quick calculator at `calculator.html`.
- `public-prediction.js` verifies the lookup and rounded drawing coordinates. `distribution.js` overlays the area-scaled likelihood on the homepage and draws a separate relative-likelihood panel in the Quick calculator. `reading-overview.js` uses the released reference density on the interval plot’s arterial axis.
- `reflex-policy.js` uses the selected population and reading to display whole-number device policies. The histogram release supplies rounded per-display counts and the three subgroup summaries. The separately verified pooled file supplies All settings policy rows. The page draws 81 integer bars, summarizes both tails separately, and reports the six outcomes and two totals from the manuscript draws.
- `lookup.js` handles the synthetic example and local summary lookup. `app.js` passes advanced prior uploads to `web/pyodide_worker.js`, which runs Python with a setting-specific public agreement kernel.
- The research page also explains signed disagreement for a future paired observation. [Web app methods and controls](WEB_APP.md)

## Staging
`scripts/stage_web_python.py` copies only the browser-required Python allowlist
and default data assets into `web/`. It publishes the homepage at `index.html`
and writes an identical `research.html` for existing deep links. It also writes `web/assets/py/manifest.json`,
which records the bundle checksum and staged assets. The page pins the upload script by subresource integrity and names the worker by its content hash. The worker URL carries the page’s expected Python bundle checksum. Generated
`web/assets/py/` and `web/assets/data/` files are ignored by git and should not
be edited by hand.

The staged data comprise the approved conditional lookup, rounded prediction
plots, pooled reflex ABG summary, four-setting policy histogram, synthetic lookup,
agreement summary and four public NPZ agreement kernels. Staging checks the histogram
and its release receipt against the hashes in the release contract. The separate Python allowlist provides the browser
contract. [Deployment and asset names](DEPLOY_PAGES.md) · [Release contract](data_release_contract.json)

## Data Strategy
The default conditional predictions come from the checksum-approved four-setting TriNetX summary lookup. Exact priors and full curves stay private. The advanced route processes uploaded priors client-side. Approved offline outputs belong in `.pytest_tmp/`, `.tmp/` or an explicitly approved external private workspace. Normalized restricted-derived weights can reconstruct the source distribution. [Release contract](data_release_contract.json)

## Privacy Boundary
The app has no backend, telemetry, persistence, or PHI-bearing URL state.
Browser CDN requests load runtime libraries only; user values and uploaded files
remain in the browser worker.
