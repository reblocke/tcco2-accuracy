# Reproducing the manuscript exhibits

Run from the repository root with the locked Python environment. Each invocation writes a new private packet atomically. A failed run leaves its supplied empty directory empty.

## Public synthetic run

```sh
uv sync --locked --group manuscript
make manuscript-smoke
```

The command prints the result directory under `.pytest_tmp/manuscript-smoke/`. This four-chain fixture exercises exact-reading prediction, integration over integer display bins including overflow, both figures, all five table files and the provenance manifest. The synthetic supplementary evidence cells explain which clinical evidence requires a controlled-host run.

## Controlled-host replay

Use the reviewed version 1 JSON configuration from the private workspace and an existing empty output directory under `.tmp/`, `.pytest_tmp/` or an approved external private workspace. For example, with the authorized config path in `TCCO2_LEAN_CONFIG`:

```sh
uv sync --locked --group manuscript
mkdir -p .tmp/manuscript
out=$(mktemp -d .tmp/manuscript/empirical.XXXXXXXX)
make manuscript CONFIG="$TCCO2_LEAN_CONFIG" OUT="$out"
```

The equivalent command is `uv run --locked --group manuscript python -m analysis.run --config "$TCCO2_LEAN_CONFIG" --out "$out"`. The public fixture uses the mutually exclusive `--synthetic` switch. A reviewed configuration supplies the following explicit paths.

| Key in `paths` | Reviewed source |
| --- | --- |
| `run` | Conditional precision run with four sampler receipts, separate ambulatory fit, 48 split checks, per-reading certificates and grids. Its parent contains the cohort receipt, cohort summaries and four prior files. |
| `density` | Four full-draw, order-64 density caches |
| `bands` | Four pointwise threshold-band files, including endpoint qualifications |
| `referral_cache` | Reviewed certificate registry, four risk certificates and eight draw-level joint-mass arrays at orders 32 and 64 |
| `equal_reports` | Four authenticated policy reports providing the equal-cap and fixed reference cells |
| `endpoint` | The 75-row archive Eq. 4.12 result TSV |

The configuration has `schema: 1`, a `paths` object with these six absolute paths and a `reviewed_sha256` object keyed by exact absolute filenames. The 15 required fingerprints cover the cohort summary, endpoint TSV, split record, four densities, four band files and four sampler receipts. To upgrade an 11-entry configuration, save a private copy and add the four sampler paths. Use the per-setting sampler SHA-256 values already recorded in the previously reviewed private packet manifest, including the separately fitted ambulatory sampler. The empirical reader verifies the bytes of each receipt before parsing its diagnostics. The workflow checks the cohort, model, sampler, prior, density, band, paired array and reference-report receipts. It reconciles every prediction with the independent full-support cuts and approved conditional release. It rechecks the named policies against the original reports and their displayed precision across quadrature orders. The empirical manifest preserves the fit-time hashes in `inputs.model_inputs` and records the checkout hashes it verified in `inputs.replay_model_inputs`. The latter include the reviewed post-fit revision of `conway_meta.py`. Acceptance requires finite, passing R-hat, bulk ESS and tail ESS for all five model parameters. The manifest also records the locked environment, exhibit sources and output digests. In a synthetic run, Tables S1–S3 are fixture-scope notes.

Each packet contains `prediction.csv`, `referral.json`, `statistics.json`, `tables.json`, Figure 1 and Figure 2 in PDF and PNG, Table 1 and Tables S1–S4 in Markdown, and `manifest.json`. Empirical files and their exact digests stay in private storage. [Definitions](ANALYSIS_SPEC.md) · [Editorial crosswalk](manuscript/README.md)

## Verification

```sh
make verify
make visual-qa
```

For the controlled comparison, set `TCCO2_LEAN_CONFIG` and `TCCO2_LEAN_PARENT_PACKET` to the reviewed private configuration and November 28 coauthor packet. Set `TCCO2_REVIEWED_REFERRAL_RESULTS` to the authenticated historical four-setting result directory for the separate referral replay tests.

```sh
uv run --locked --group manuscript pytest -q tests/workflows/test_lean_manuscript.py
uv run --locked --group manuscript pytest -q tests/workflows/test_referral_independent.py
```

The controlled lean replay test creates a temporary directory under `.pytest_tmp/` for the empirical packet and test configuration and removes it on exit. It checks the two fixed intervals against the saved draws at both integration orders. The public gate exercises the synthetic closed-form and CDF checks. Empirical comparisons require the controlled inputs. The package checker retains the public Word, figure and release protections. Browser test results and replayable traces are under `.pytest_tmp/e2e/`. [Validation targets](docs/VALIDATION.md)

## Recompute or replay an earlier analysis

Normal manuscript production uses previously qualified draws and caches. To recompute on authorized inputs with the original numerical implementation, use the recorded environment and the private fit, full-support and bin-integral commands. Requalification is required when a scientific input or implementation changes. The predecessor guide supplies the exact arguments for independent grid verification, draw selection, bin quadrature, the full factorial, the weighted frontiers and editorial replay. [Pinned reproduction commands](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md) · [Archive and dependency inventory](archive/README.md)

The browser has separate inputs, staging and verification. `make stage-web` stages the approved summary lookup, drawing coordinates, policy files and public kernels. `make serve` serves the static app. [Pages guide](docs/WEB_APP.md)

## Prepare the policy histogram for release review

On the controlled host, keep the reviewed v1 manuscript packet and its independent manifest checksum. Run the current empirical manuscript build into a separate private directory to obtain the band-policy packet. Supply both packets, the original referral cache, and the equal-policy reports. Create an empty private directory for the two candidate files and their verification record.

```sh
uv run --locked --group manuscript python scripts/manuscript/export_policy_histograms.py \
  --cache "$REFERRAL_CACHE" --reference "$EQUAL_REPORTS" \
  --packet "$REVIEWED_V1_PACKET" --packet-sha256 "$REVIEWED_V1_PACKET_SHA256" \
  --active-packet "$BAND_POLICY_PACKET" \
  --out "$HISTOGRAM_REVIEW_DIR"
```

The exporter checks both integration orders, all 83 bins in each population and all 28 population–strategy combinations against both versions of Tables 1 and S4. It verifies the change in each historical outcome on the same draws and writes the pooled and histogram candidates. Public staging requires approval of both exact files. [Release fields](data_dictionary.md#rounded-tcco₂-display-histograms) · [Data governance](docs/DATA_GOVERNANCE.md)
