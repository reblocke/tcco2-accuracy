# GitHub Pages Deployment

## Deployment model

GitHub Actions builds the site from `main` and publishes `web/` to GitHub Pages.
The workflow checks public Git history against the release contract before
staging the assets. [Pages workflow](../.github/workflows/pages.yml) · [Live research companion](https://reblocke.github.io/tcco2-accuracy/)

## Local parity

```bash
uv sync --locked
make serve
```

Open <http://127.0.0.1:8000/>. The prediction starts at 47 mmHg with All settings
selected. The distribution plot overlays reference PaCO₂, the likelihood scaled
for display, and predicted PaCO₂. Change the reference population to
compare predictions at the same reading. [Prediction controls](../web/index.html#results-across-settings)

The homepage displays all seven confirmatory ABG strategy choices and the
outcomes as soon as the selected population’s policy data load. For each of the
four populations, switching strategies updates the decision and modeled errors
for each whole-number device display. The chart shows 81 integer bars and labels the two grouped tail frequencies and decisions in its upper corners. Sentences give the six outcome estimates, total referrals and ABGs potentially averted with their 95% credible intervals. [Reflex ABG comparison](../web/index.html#reflex-abg)

The research page also provides a synthetic example and an advanced calculator
for local CSV or XLSX priors. [Local tools](WEB_APP.md#local-tools-and-agreement-estimates) · [Advanced calculator](../web/index.html#advanced)
Choose **Quick calculator** for a blank reading at `calculator.html`. Existing
`research.html` links still open the same sections of the companion.

## Staged assets

`make serve` runs `make stage-web` before starting the local server. Staging writes
the Python allowlist into `web/assets/py/` and these public assets into
`web/assets/data/`.

| Asset | Use |
| --- | --- |
| `conditional-lookup.json` and `prediction-plots.json` | Approved four-setting TriNetX summaries and rounded drawing coordinates for the calculator and the prediction companion |
| `pooled-reflex-abg.json` | Approved All settings policy summary loaded with the homepage |
| `reflex-abg-histograms.json` | Approved rounded display frequencies and error portions for all four populations, plus three subgroup policy summaries. The release contract pins the file and its receipt. |
| `synthetic-lookup.json` | Illustrative predictions under an invented arterial prior |
| `summary.json` and `main.npz`, `icu.npz`, `arf.npz`, `lft.npz` | Agreement comparison and public kernels used by the advanced calculator |

The release contract records the allowlist and approved file hashes. The
advanced calculator loads pinned versions of Pyodide and SheetJS from CDNs as
needed. Values and uploaded files stay in the browser. Exact empirical priors,
full curves, and private chart files stay on the mini. [Release contract](data_release_contract.json)

## Verify the live deployment

Confirm that the successful Pages workflow for `main` matches the full commit
SHA in your checkout. Run the opt-in smoke test from that revision after installing
the locked dependencies and Playwright Chromium.

```bash
gh run list --workflow pages.yml --branch main --json headSha,status,conclusion,url
uv sync --locked
uv run --locked python -m playwright install chromium
TCCO2_LIVE_PAGES=1 uv run --locked pytest -q tests/e2e/test_live_pages.py --tracing=off --junitxml=.pytest_tmp/e2e/live-pages.xml
```

The test uses the public 47 mmHg example at desktop and mobile widths. It checks
the companion at the homepage URL, the linked setting change, the reflex ABG
selector, navigation to and from the Quick calculator, and a legacy deep link.
It compares the served prediction lookup, drawing coordinates, pooled strategies and four-setting histogram with the files in that checkout. The command
records results in `.pytest_tmp/e2e/live-pages.xml`. Routine CI exercises a
locally staged site. [Browser validation](VALIDATION.md#browser-contract-and-static-app)
