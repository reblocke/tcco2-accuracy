# GitHub Pages Deployment

## Deployment model

GitHub Actions builds the site from `main` and publishes `web/` to GitHub Pages.
The workflow checks public Git history against the release contract before
staging the assets. [Pages workflow](../.github/workflows/pages.yml) · [Live calculator](https://reblocke.github.io/tcco2-accuracy/)

## Local parity

```bash
uv sync --locked
make serve
```

Open <http://127.0.0.1:8000/> and enter 47 mmHg with All settings selected.
The released example shows a median simultaneous PaCO₂ of 44 mmHg, a central
95% prediction interval of 35–53 mmHg, and probabilities of 47% at or above
45 mmHg and 5% at or above 52 mmHg.

Follow the [worked prediction example](../web/research.html#results-across-settings)
to compare settings at the same reading. Open the [reflex ABG comparison](../web/research.html#reflex-abg)
to select among seven strategies in All settings. The research page also provides
a [synthetic example](WEB_APP.md#local-tools-and-agreement-estimates) and an
[advanced calculator](../web/research.html#advanced) for local CSV or XLSX priors.

## Staged assets

`make serve` runs `make stage-web` before starting the local server. Staging writes
the Python allowlist into `web/assets/py/` and these public assets into
`web/assets/data/`.

| Asset | Use |
| --- | --- |
| `conditional-lookup.json` and `prediction-plots.json` | Approved four-setting TriNetX summaries and rounded drawing coordinates for the calculator and the prediction companion |
| `pooled-reflex-abg.json` | Approved All settings policy summary loaded when the reader opens the comparison |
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
the calculator, the linked setting change, the reflex ABG selector, and the
bytes of the three approved data responses against the checkout. The command
records results in `.pytest_tmp/e2e/live-pages.xml`. Routine CI exercises a
locally staged site. [Browser validation](VALIDATION.md#browser-contract-and-static-app)
