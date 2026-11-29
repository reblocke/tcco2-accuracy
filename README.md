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

- [Open the calculator](https://reblocke.github.io/tcco2-accuracy/)
- [Compare results across readings and settings](https://reblocke.github.io/tcco2-accuracy/research.html#results-across-settings)
- [Read the methods](docs/WEB_APP.md) and [review the public data release](models/pages/conditional-release.json)

The calculator is for research use. Independent statistical review is complete. Individual prediction interval coverage and calibration of the probabilities of PaCO₂ ≥45 and ≥52 mmHg have not been tested in an independent cohort. Preliminary results were presented at ATS and CHEST in 2025. [Review decision and project scope](docs/DECISIONS.md#manuscript-scope-and-statistical-review-november-27-2026)

The current predictions use the [joint Bayesian agreement model](docs/FUTURE_SETTING.md)
and a fixed empirical arterial CO₂ distribution. The approved
[lookup](models/pages/conditional-lookup.json) supplies the numbers. Separate
[rounded drawing coordinates](models/pages/prediction-plots.json) supply the smooth
chart. The exact empirical prior and full-resolution curves remain on the mini.

The frozen outputs in [`artifacts/`](artifacts/STATUS.md) document the legacy
analysis, including the correction to its mixed-log and analytic variance equations.

## Works in progress

The offline [independent referral-tolerance evaluation](docs/REFERRAL_POLICY.md#independent-call-tolerances-november-27-2026) crosses separate negative- and positive-call tolerances and uses paired saved draws to estimate additional modeled ABG referrals per error avoided. New empirical results and manuscript candidates remain private for review. [Reproduction commands](docs/MANUSCRIPT_OUTPUTS.md#independent-referral-tolerance-candidates)

The four-setting figures show how likely simultaneous PaCO₂ is to reach 45 or 52 mmHg after **an observed TcCO₂ reading**. At each reading, the classification bars show what a paired ABG would reveal if TcCO₂ ≥45 mmHg were called positive. The policy figures show modeled ABG referrals per 100 eligible, patient-weighted testing occasions. Actual ABG use and arterial punctures were unmeasured. [Threshold probabilities](works-in-progress/classification-figure.png) · [Classification at each reading](works-in-progress/classification-by-reading.png) · [ABG policies](works-in-progress/referral-tables.md)

Original Research and its supplement are the current private coauthor packet. The Short Report is a standalone alternative. The repository preserves the earlier approved Word copies and statistical review questions. [Works in progress](works-in-progress/README.md) · [Next steps for manuscript review](docs/MANUSCRIPT_OUTPUTS.md#next-steps-for-manuscript-review)

## Choose a Route

| Goal | Source/access class | Current evidence and start |
| --- | --- | --- |
| Explore the browser | Public staged copies; client-side input | [Static app](https://reblocke.github.io/tcco2-accuracy/) or [local serve](#quick-start); approved TriNetX summaries and grouped curves for research use |
| Develop or test locally | Repository code and public fixtures | [Locked setup](#quick-start) and [checks](#quality-checks); engineering checks do not grant statistical review |
| Understand or rebuild agreement artifacts | Public Conway table and five promoted outputs | [Artifact status](artifacts/STATUS.md) and [rebuild boundaries](#rebuild-outputs); corrected-provisional only |
| Try the downstream API | In-memory synthetic inputs | [Synthetic example](#in-memory-downstream-implementation) and [contract](docs/SPEC.md); example is noncompliant |
| Find private contract/review requirements | Restricted source, approved scratch output and human decisions | [Data governance](docs/DATA_GOVERNANCE.md), [release contract](docs/data_release_contract.json) and [artifact status](artifacts/STATUS.md); legacy results remain frozen |

## Links And Identifiers

| Item | Link |
| --- | --- |
| Static app | https://reblocke.github.io/tcco2-accuracy/ |
| Repository | https://github.com/reblocke/tcco2-accuracy |
| Machine-readable index | [llms.txt](llms.txt) |
| Active validation plan | [docs/PLAN.md](docs/PLAN.md) |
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
Open <http://127.0.0.1:8000> to enter a TcCO₂ reading. The research page contains
the agreement table and the local prior tool. Check the setup output for dependency,
port, or browser download errors.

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

The `serve` target first stages the Python allowlist and public
future-setting kernels into the clone's `web/assets/py/` and
`web/assets/data/`, then starts an HTTP server. Open the local URL in a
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
CSV is the operational source for canonical promotion and browser staging. PaCO2-dependent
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

`tcco2_accuracy.workflows.downstream.run_downstream_analysis(...)` is a caller-managed Python API
for the new draw-aligned downstream implementation. It accepts in-memory patient and Conway
`DataFrame` inputs only, requires nonblank patient/encounter identifiers plus encounter and
measurement ordering fields, and returns aggregate percentile summaries, aggregate Monte Carlo
diagnostics, and a non-sensitive manifest. It accepts no paths, writes no files, is not a rebuild or
promotion command, and is not staged to or callable from the Pages app. See
[`docs/SPEC.md`](docs/SPEC.md) for the exact code contract.

Seeded runs canonicalize patient clusters and Conway effect rows, so permuting either input table
does not change results or reproducibility metadata. Custom patient identifier/order column roles
must be nonblank, distinct, and separate from fixed PaCO2/subgroup fields.

`target_data_revision` must be a caller-managed, non-sensitive opaque token: 1-64 ASCII characters,
starting with a letter or digit and otherwise limited to letters, digits, `.`, `_`, and `-`. The
syntax rejects paths and free text but cannot establish that a token is free of identifiers; that
remains the caller's responsibility.

**Noncompliant synthetic development example:** this exercises the public API
without restricted data. It deliberately uses only 25 draws and disables the
independent-repeat stability gate; it is not a contract-grade run or validation
of research results. From a locked Python environment in a disposable clone,
use the public Conway table and synthetic in-memory rows only. It writes no
files or network results. Success prints aggregate rows and a noncompliant
contract status; missing dependencies or input-contract failures raise an
exception. Do not treat the output as a research result.

```python
import pandas as pd

from tcco2_accuracy.data import load_conway_studies
from tcco2_accuracy.workflows.downstream import (
    DownstreamWorkflowConfig,
    run_downstream_analysis,
)

patient_data = pd.DataFrame(
    [
        {
            "patient_id": f"synthetic-{group}-{number}",
            "encounter_id": f"synthetic-encounter-{group}-{number}",
            "encounter_order": 1,
            "measurement_order": 1,
            "paco2": 40.0 if number < 14 else 50.0,
            "subgroup": group,
        }
        for group in ("pft", "ed_inp", "icu")
        for number in range(20)
    ]
)
result = run_downstream_analysis(
    patient_data,
    load_conway_studies(),
    target_data_revision="synthetic-readme-v1",
    config=DownstreamWorkflowConfig(
        n_boot=25,
        enforce_minimum_draws=False,
        assess_stability=False,
        require_stability=False,
    ),
)
print(result.core.head())
print(result.manifest["contract_compliance"])
```

The example is intentionally marked noncompliant because it uses 25 draws and disables the
independent-repeat gate. A contract run begins with the default 10,000 draws and stability settings;
if the MCSE gate fails, increase `n_boot` rather than trying additional seeds or widening the
tolerance. Probabilities are returned on the 0-1 scale; prediction endpoints are in mmHg; likelihood
ratios are unitless.

## Repository Layout

```text
src/tcco2_accuracy/core/   Pure numerical/statistical source of truth
src/tcco2_accuracy/        I/O, contracts, wrappers, reporting, workflows
tests/                     Core, workflow, contract, and browser tests
web/                       Static GitHub Pages app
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
- Enter a reading from 20 to 100 mmHg to see the median, 95% prediction interval for simultaneous PaCO₂ and probabilities at or above 45 and 52 mmHg. The chart compares the prior and posterior and shows the relative likelihood on an aligned axis.
- [Research tools](https://reblocke.github.io/tcco2-accuracy/research.html#advanced) include the local prior calculator. The [supplement](works-in-progress/supplement.docx) gives the historical agreement comparison.
- Custom-study and bootstrap calculations are offline.
- User-entered values and uploads remain in the browser. The app has no backend,
  telemetry, persistence, or patient-value URLs.
- Client-side processing does not grant permission to use or share restricted
  data; source access and release terms still apply.

## Data Access And Dictionary

- The canonical Conway table is maintained as a human-editable XLSX review mirror and a
  semantically equivalent CSV operational source for promotion and browser staging.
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
