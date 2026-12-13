# TcCO2 Accuracy

[![ATS abstract](https://img.shields.io/badge/ATS%202025-10.1164%2Fajrccm.2025.211.Abstracts.A2683-blue)](https://doi.org/10.1164/ajrccm.2025.211.Abstracts.A2683)
[![CHEST abstract](https://img.shields.io/badge/CHEST%202025-10.1016%2Fj.chest.2025.07.3877-blue)](https://doi.org/10.1016/j.chest.2025.07.3877)
[![App](https://img.shields.io/badge/app-GitHub%20Pages-green)](https://reblocke.github.io/tcco2-accuracy/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Enter an observed transcutaneous CO₂ (TcCO₂) reading to estimate a simultaneous
arterial CO₂ (PaCO₂) measurement. For whole-number readings from 20 to 100 mmHg,
the calculator shows the median, 95% prediction interval, and probabilities at or
above 45 and 52 mmHg. Choose All settings, Critical Care Billing, ED/inpatient, or ambulatory.
The reference population comprises patients who undergo arterial blood gas testing in TriNetX.

- [Compare predicted PaCO₂ across TcCO₂ readings and settings](https://reblocke.github.io/tcco2-accuracy/#results-across-settings)
- [Compare seven strategies for confirmatory ABGs](https://reblocke.github.io/tcco2-accuracy/#reflex-abg)
- [Open the Quick calculator with a blank reading](https://reblocke.github.io/tcco2-accuracy/calculator.html)
- [Use the advanced calculator with a local prior](https://reblocke.github.io/tcco2-accuracy/#advanced)
- [Read the methods](docs/WEB_APP.md) and [review the public data release](models/pages/conditional-release.json)

The calculator is for research use. Individual prediction interval coverage and calibration of the probabilities of PaCO₂ ≥45 and ≥52 mmHg have not been tested in an independent cohort. Preliminary results were presented at ATS and CHEST in 2025. [Project scope](docs/DECISIONS.md#manuscript-scope-and-endpoint-inference-november-27-2026)

The current predictions use the [joint Bayesian agreement model](docs/FUTURE_SETTING.md)
and a fixed empirical arterial CO₂ distribution. The approved
[lookup](models/pages/conditional-lookup.json) supplies the numbers. Separate
[rounded drawing coordinates](models/pages/prediction-plots.json) supply the smooth
chart. The exact empirical prior and full-resolution curves remain on the mini.

The frozen outputs in [`artifacts/`](artifacts/STATUS.md) document the legacy
analysis, including the correction to its mixed-log and analytic variance equations.

## Manuscript analysis

The primary analysis predicts simultaneous PaCO₂ given an observed TcCO₂ in ABG-tested patients selected for possible hypercapnia. The secondary analysis compares seven reflex ABG policies on whole-number TcCO₂ displays. It estimates four TcCO₂-only classifications and two possible ABG results per 100 eligible testing occasions. The four direct-call outcomes give the number of ABGs potentially averted. Actual ABG use and arterial punctures were unmeasured. [Analysis specification](ANALYSIS_SPEC.md) · [Figures and tables](manuscript/README.md)

## Choose a Route

| Goal | Start here |
| --- | --- |
| Build the two manuscript analyses | `make manuscript` with reviewed private inputs, or `make manuscript-smoke` with the public fixture. [Reproduction guide](REPRODUCE.md) |
| Explore a conditional prediction | [Research companion](https://reblocke.github.io/tcco2-accuracy/) · [Quick calculator](https://reblocke.github.io/tcco2-accuracy/calculator.html) · [Local setup](#quick-start) |
| Review the manuscripts | Original Research and the standalone Short Report are private coauthor drafts. [Editorial crosswalk](manuscript/README.md) · [Earlier approved reading copies](works-in-progress/README.md) |
| Reproduce a historical result | [Pinned analysis and Word routes](archive/README.md) · [Agreement artifact status](artifacts/STATUS.md) |
| Use the research software | [Downstream API](#in-memory-downstream-implementation) · [Quality checks](#quality-checks) · [Data governance](docs/DATA_GOVERNANCE.md) |

## Links And Identifiers

| Item | Link |
| --- | --- |
| Static app | https://reblocke.github.io/tcco2-accuracy/ |
| Repository | https://github.com/reblocke/tcco2-accuracy |
| Machine-readable index | [llms.txt](llms.txt) |
| Analysis and validation | [Current specification](ANALYSIS_SPEC.md) · [Validation targets](docs/VALIDATION.md) |
| ATS 2025 abstract | [10.1164/ajrccm.2025.211.Abstracts.A2683](https://doi.org/10.1164/ajrccm.2025.211.Abstracts.A2683) |
| CHEST 2025 abstract | [10.1016/j.chest.2025.07.3877](https://doi.org/10.1016/j.chest.2025.07.3877) |
| Conway evidence synthesis | [10.1136/thoraxjnl-2017-211466](https://doi.org/10.1136/thoraxjnl-2017-211466) |
| Conway data/code archive | [Figshare record](https://figshare.com/articles/dataset/Accuracy_of_TcCO2_monitoring_meta-analysis/6244058) |

## Authors, Funding, And Disclosures

| Contributor | Role | Affiliation |
| --- | --- | --- |
| Dustin Anderson-Bell, MD | Abstract author | University of Utah Health |
| Brian W. Locke, MD, MSc | Abstract author, repository maintainer | Intermountain Health; University of Utah |
| Ram Gouripeddi, MBBS, MS | ATS abstract author | University of Utah Biomedical Informatics |
| W. Richards, BS | ATS abstract author | University of Utah Biomedical Informatics |

Funding/support listed with the abstracts includes the American Thoracic Society
ASPIRE Fellowship, the Intermountain Fund, NIH NRSA `5T32HL105321`, and NCATS
`UM1TR004409`. Repository issues and pull requests are the preferred contact
route. Maintainer: Brian W. Locke (`@reblocke`, ORCID
[`0000-0002-3588-5238`](https://orcid.org/0000-0002-3588-5238)).

## Quick Start

Requirements: Git, Make, Python 3.11, `uv`, a free local port 8000, and
network access for the locked dependencies and browser CDNs. Run the following
from the repository root. It creates a fresh temporary clone and keeps its
virtual environment, dependency cache, and staged public web assets there;
the source checkout is not staged. The server remains active until `Ctrl-C`.
At <http://127.0.0.1:8000/>, change the observed TcCO₂ or reference population
to see the predicted PaCO₂. The homepage also shows which TcCO₂ readings
prompt a confirmatory ABG under each of seven strategies. For each of the four
reference populations, the histogram shows modeled display frequencies and
classification errors per 100 eligible testing occasions. The sentences below give the six outcomes and how many ABGs the strategy could avert. Choose **Quick calculator** to start
with a blank reading.

```bash
(
set -eu
browser_work=$(mktemp -d "${TMPDIR:-/tmp}/tcco2-browser.XXXXXXXX")
git clone --quiet --local . "$browser_work/repo"
cd "$browser_work/repo"
export UV_CACHE_DIR="$browser_work/uv-cache"
export UV_PROJECT_ENVIRONMENT="$browser_work/repo/.venv"
export UV_PROJECT="$browser_work/repo"
uv sync --locked
make serve
)
```

The `serve` target stages the allowlisted Python files and public data into the
clone's `web/assets/py/` and `web/assets/data/`, then starts an HTTP server.
Open the local URL in a
browser with Web Worker support. The public calculator reads precomputed results
and draws the chart in the browser. The advanced upload tool uses Pyodide, NumPy,
pandas and SciPy. XLSX parsing loads a spreadsheet reader on demand. The temporary
clone remains available for inspection after the server stops.

Staged files are generated copies, not canonical sources. The `verify` target is a
separate terminating integration gate that checks public history, stages assets,
checks formatting/lint, runs tests and browser E2E; it is not needed just to
start the app. See [Quality Checks](#quality-checks).

## Rebuild Outputs

Rebuilding artifacts is separate from local browser staging. The authoritative
promotion contract, accepted arguments, five corrected-provisional outputs,
and current review state are in [artifact status](artifacts/STATUS.md). Use the public-agreement profile with a scratch destination such as
`.pytest_tmp/endpoint-review` for current Equation 4.12 analyses. The five released
files are reproducible from commit `9211aec4`. The [review packet instructions](docs/MANUSCRIPT_OUTPUTS.md#endpoint-uncertainty-review-packet)
describe the checksum-verified replay and the separate endpoint confidence intervals.

The XLSX study table is the human-editable review mirror; the semantically equivalent
CSV is the operational source for canonical artifact promotion. PaCO2-dependent
outputs remain frozen. A future full-profile private comparison requires an
explicit approved restricted source and a fresh approved scratch/private output
directory; it is not a promotion route. See [data governance](docs/DATA_GOVERNANCE.md)
and [artifact status](artifacts/STATUS.md) for its access and review gates.

Within the repository, the full profile accepts output only under `.pytest_tmp/` or
`.tmp/`; otherwise it requires an explicitly approved external private destination. Do not run
this workflow to regenerate, promote, or unfreeze downstream results in the current wave.

Private prior generation likewise requires explicitly approved input and
output locations; see [data governance](docs/DATA_GOVERNANCE.md). It is not a
browser setup step.

Normalized restricted-derived weights are not automatically public-safe: they may reconstruct the
exact source distribution even without a `count` column. The static app therefore stages no PaCO2
prior. Its initial view uses the investigator-approved TriNetX summary lookup for All, Critical Care Billing,
ED/inpatient and ambulatory populations at integer TcCO₂ readings from 20 to 100 mmHg.
It reports the median, 95% PaCO₂ prediction interval and inclusive ≥45/≥52 probabilities.
The exact prior and full curves remain on the mini. [Release record](models/pages/conditional-release.json).

## In-Memory Downstream Implementation

The offline `tcco2_accuracy.workflows.downstream.run_downstream_analysis` API accepts caller-supplied data. Its legacy simulation, materialization and compliance rules are documented separately. [API contract](docs/SPEC.md) · [Complete synthetic example at its source revision](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/README.md#in-memory-downstream-implementation)

## Repository Layout

```text
src/tcco2_accuracy/core/   Pure numerical/statistical source of truth
src/tcco2_accuracy/        I/O, contracts, wrappers, reporting, workflows
analysis/                  Current manuscript figures and tables
manuscript/                Manuscript exhibit guide
archive/                   Historical reproduction routes
tests/                     Core, workflow, contract, and browser tests
web/                       Static GitHub Pages app
models/pages/              Approved app summaries, plot coordinates, and release records
scripts/                   Staging, artifact, and data-prep commands
Data/                      Canonical public reference inputs and provenance
artifacts/                 Small aggregate review/manuscript outputs
docs/                      Architecture, deployment, validation, and decisions
Code/                      Stata reference code
Makefile                   Local command surface
pyproject.toml             Package and dependency metadata
uv.lock                    Locked Python environment
```

Internal drafts, editable poster decks, third-party PDFs, RData source archives,
local Stata `.dta` files, and exact or reconstructable restricted-derived PaCO2 outputs are
local-only or source-linked materials and are not part of the public branch tip.

## Static App Model

- Python remains the single source of truth for computation.
- JavaScript handles controls, uploads, worker messaging, and plotting.
- Enter a reading from 20 to 100 mmHg to see the median, 95% prediction interval for simultaneous PaCO₂ and probabilities at or above 45 and 52 mmHg. The homepage overlays the reference distribution, the likelihood scaled to unit area, and the predicted distribution. The overview shows how predictions vary with the reading and which arterial values were common in the selected population.
- The [research tools](https://reblocke.github.io/tcco2-accuracy/#advanced) include the local prior calculator. The [supplement](works-in-progress/supplement.docx) gives the historical agreement comparison.
- Custom-study and bootstrap calculations are offline.
- User-entered values and uploads remain in the browser. The app has no backend,
  telemetry, persistence, or patient-value URLs.
- Client-side processing does not grant permission to use or share restricted
  data; source access and release terms still apply.

## Data Access And Dictionary

- The canonical Conway table has a human-editable XLSX review mirror and a
  semantically equivalent CSV source for artifact promotion.
- Exact counts, binned distributions, and normalized weights derived from the restricted PaCO2
  source must not be tracked. Generate them only under `.pytest_tmp/`, `.tmp/`, or an explicitly
  approved external private workspace.
- No patient-level protected health information (PHI) is included in the current tracked tree.
- Public/restricted asset boundaries are documented in
  `docs/DATA_GOVERNANCE.md` and `Data/PROVENANCE.md`.
- The machine-readable current-tree authority is
  [`docs/data_release_contract.json`](docs/data_release_contract.json). Complete
  [`docs/restricted_data_provenance.template.json`](docs/restricted_data_provenance.template.json)
  before restricted-data use or release review; unresolved fields remain
  `HUMAN REVIEW REQUIRED`.
- Variable and artifact documentation is available in [data_dictionary.md](data_dictionary.md)
  and [data_dictionary.csv](data_dictionary.csv).

If future analyses require restricted data, do not commit raw files. Provide
synthetic examples and access instructions instead. Public branch and tag history is continuously
checked against the release contract. Independently retained clones, caches, and historical
deployments outside repository-controlled refs are not asserted removed. Retained
rounded/aggregate downstream artifacts are listed in `artifacts/STATUS.md`; they remain frozen and
are not release-approved.

## Quality Checks

| Make target | Purpose and local effects |
| --- | --- |
| `make stage-web` | Stage the allowlisted Python and public data assets and write the staging manifest |
| `make test` | Run scientific regression, workflow, staging, and browser-contract tests |
| `make e2e` | Run Playwright tests and save the report and replayable traces under `.pytest_tmp/e2e/` |
| `make visual-qa` | Generate review screenshots under `.pytest_tmp/visual-qa/` and `.pytest_tmp/e2e/` |
| `make verify` | Check public history and manuscript assets, stage the app, and run lint, formatting, scientific, and browser checks |

Scientific validation targets are documented in `docs/VALIDATION.md`; current ticket states and
their minimum completion evidence are maintained in `docs/PLAN.md`.

After deployment, verify the published calculator and research companion with the
[live Pages smoke test](docs/DEPLOY_PAGES.md#verify-the-live-deployment).

Prefer E2E tests for feature verification; retain isolated checks only for meaningful failures
those E2E assertions miss. Before adding an isolated test, enumerate the failure modes and write
the test before implementing the code. See `AGENTS.md` for the testing rules.

After `make e2e`, inspect `.pytest_tmp/e2e/results.xml` and replay a test with
`uv run python -m playwright show-trace .pytest_tmp/e2e/browser/<test-directory>/trace.zip`.
Rerunning `make e2e` replaces these local artifacts.

## Citation

Until a manuscript or archived software DOI is available, cite the repository
release or commit and the conference abstracts:

> Anderson-Bell D, Locke BW. Simulation suggests transcutaneous CO2 sensors may
> accurately detect hypercapnia across settings. CHEST. 2025;168(4):A6917.
> doi:[10.1016/j.chest.2025.07.3877](https://doi.org/10.1016/j.chest.2025.07.3877)

> Anderson-Bell D, Locke BW, Gouripeddi R, Richards W. In silico estimation of
> the performance of transcutaneous CO2 sensors for detecting hypercapnia in
> newly admitted inpatients. American Journal of Respiratory and Critical Care
> Medicine. 2025;211(Supplement_1):A2683.
> doi:[10.1164/ajrccm.2025.211.Abstracts.A2683](https://doi.org/10.1164/ajrccm.2025.211.Abstracts.A2683)

See `CITATION.cff` for machine-readable metadata.

## License

- **Code and author-owned repository documentation:** MIT License (see `LICENSE`)
- **Data and external evidence sources:** governed by original source licenses
  and access terms.
- **Third-party article pages, source records, and abstract pages:** linked and
  cited rather than mirrored as publisher PDFs or full publisher text.
