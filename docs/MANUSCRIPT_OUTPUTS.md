# Manuscript outputs

The [historical review index](../works-in-progress/README.md) preserves the Original Research and standalone Short Report alternatives, the supplement, reversible comparisons and the [statistical review questions](../works-in-progress/reviewer-questions.md). The source-specific appraisal and same-75-row endpoint replay accompany the journal supplement. On November 24, 2026, the custodian approved the aggregate file for draft PR #24. It reports code-specific reweighting, crossed population and fit comparisons, ambulatory influence estimates and within-draw strategy differences. The exact empirical prior and full curves remain on the mini. [Manuscript aggregate tables and approved source checksum](../works-in-progress/manuscript-aggregate-tables.md)

## Next steps for manuscript review

Original Research and its supplement lead private coauthor review. The Short Report is a standalone alternative. The investigator confirmed independent statistical approval of both the manuscript methods and the separate legacy agreement methods review (TCCO2-007). Coauthors still need to review the selected paper, confirm authorship, affiliations, ethics and AI disclosures, and agree on the submission format. Proof the selected document in native Word before submission. [Review decision](DECISIONS.md#manuscript-scope-and-statistical-review-november-27-2026) · [Journal instructions](https://journals.sagepub.com/author-instructions/RSP)

Both private manuscripts lead with the predicted PaCO₂ and the two threshold probabilities given an observed TcCO₂. They then report modeled ABG referrals, missed cases and false positives per 100 eligible, patient-weighted testing occasions. The ambulatory pointwise credible bands retain gaps where the precision rule withheld them. Both threshold probabilities are available at all 81 readings. [Precision criteria](#threshold-risk-and-classification-given-an-exact-reading)

There is no collaborator cohort with contemporaneous arterial and transcutaneous measurements. External validation of individual prediction interval coverage and threshold calibration was outside the project scope. Actual ABG use and new arterial punctures were unmeasured. Studying the impact of a referral policy is future work.

### Rebuilding the private coauthor copies

The November 28 consolidated packet contains Original Research, the standalone Short Report and the supplement. Figure 1 in both manuscripts shows the conditional predictions. Figure 2 shows pooled accuracy and the proportion classified without an ABG. Original Research Table 2 compares equal 1%, 5%, 10% and exploratory 15% tolerances with the fixed whole-number 40–50 mmHg rule.

The supplement has nine tables and four figures. Supplementary Table 6 combines all four populations in panels A–D under a common header. Table 7 gives the 24 distinct paired referral tradeoffs. Tables 8 and 9 cover predictive variance and the historical Conway reconstruction, respectively. Table 9 distinguishes the Eq. 4.12 confidence bounds for the historical endpoints from the interval for one new pair. The private archive holds the former continuous-rule table and the comparison with the preliminary CHEST presentation.

The packet's `coauthor-guide.md` links to the clean and tracked Word files, PDF proofs, figures and table-number crosswalk. On the controlled host, run these commands from the repository root to rebuild the six Word files from their pinned immediate predecessors and verify the exhibits.

```sh
PACKET=$(cat .tmp/manuscript-review/current-packet.txt)
EMPTY_PRIVATE_OUT=$(mktemp -d "$PACKET/checks/word-replay.XXXXXXXX")
uv run --locked --group manuscript python "$PACKET/recipe/consolidate.py" "$PWD" "$PACKET/parents" "$EMPTY_PRIVATE_OUT"
uv run --locked --group manuscript python "$PACKET/checks/check_consolidation.py" "$EMPTY_PRIVATE_OUT"
```

The preceding November 28 packet contains the referral and figure inputs for those predecessors. Its verified numerical and editorial recipe is recorded in `.tmp/manuscript-review/verified-referral-recipe.txt`. The November 27 private packet retains its own editorial recipe, checks and manifest. To reproduce that earlier packet, supply the three audited private endpoint drafts, the authenticated independent-tolerance results directory and an empty private output directory.

```sh
uv run --locked --group manuscript python "$PRIVATE_RECIPE/revise_packet.py" "$PARENTS" "$RESULTS" "$OUT"
```

Each comparison uses its immediate audited predecessor. The manifest identifies the sources and outputs. The public Word files remain the approved historical packet. [Archived copies](../works-in-progress/README.md)

### Accuracy and classification without an ABG

In the streamlined private packet, Figure 2 shows All settings and Supplementary Figure 3 shows the four populations. These curves trace the equal-tolerance bands from the all-ABG reference through the exploratory 15% cap. Supplementary Figure 4 selects pooled referral bands at matched expected ABG ceilings under two illustrative error weights. Its dots show posterior means for the labeled bands, and its bars show pointwise 95% credible intervals. [Figure definitions](REFERRAL_POLICY.md#weighted-optimization-at-matched-abg-use)

To regenerate the figure data, supply the authenticated joint-mass cache, the four equal-tolerance reports, the verified independent-tolerance results and an empty private figure directory. The current packet's figure manifest identifies the reviewed PNG and PDF for each exhibit.

```sh
uv run --locked --group manuscript python scripts/manuscript/referral_accuracy.py "$CACHE" "$EQUAL_REPORTS" "$INDEPENDENT_RESULTS" "$FIGURES" --weighted-frontiers
```

The unweighted export uses `figure-3` and `supplementary-figure-6`. The optimized export writes the two panels separately and together, `weighted-frontier-points.csv` with plotted coordinates, and `weighted-frontier-comparisons.csv` with the selected bands at each shared ceiling. The figure manifest records the input and output hashes, the curve lengths, and the between-order differences. Use `--weighted` to reproduce the earlier weighted scores for the fixed set of bands. Keep Word copies, figures and full empirical coordinates in approved private storage.

Run the synthetic optimization acceptance check with `uv run --locked --group manuscript pytest -q tests/workflows/test_referral_independent.py::test_weighted_frontiers_from_authenticated_draws`. Its replayable outputs are in `.pytest_tmp/referral-accuracy/frontier-acceptance/`.

## November 27 audit repairs

The reading copies clarify that Critical Care Billing is an eligibility indicator, define the Short Report's envelope as the outer bounds of separate approximate endpoint confidence intervals, and identify the archived source set as a reanalysis rather than an updated systematic review. Background diagnosis-code ascertainment is qualified to adult ED/inpatient first-day arterial testing. Citation metadata and first-appearance order were repaired. Table values, scientific decisions and embedded figure bytes were retained; the supplement's original package bytes were retained.

The current-code private replay used the existing saved draws, arterial distributions, quadrature orders and precision criteria. All eight joint-mass arrays matched the preserved archived arrays byte-for-byte. All policy estimates, credible limits, contrasts, cutoffs and numerical holds also matched exactly. The new cache records generator, display-integral, predictive-kernel and precision-implementation fingerprints and passes the current reporter. The historical cache was preserved without backfilling its missing fields. No new sampling, cohort extraction or primary-grid rebuild was needed. This closes the implementation-authentication gap; it does not establish clinical calibration or individual coverage.

Apply reading-copy repairs through `scripts/manuscript/inverse_documents.py`, retaining its immutable `e7be2e6` parents and approved figure checks. The immediate comparison copies use the audited November 25 clean packet at `9211aec4`; the cumulative Short Report comparison still uses the December 30 DAB source. Preserve both predecessor and successor projections when refreshing them. The packet regression is `tests/workflows/test_manuscript_audit_repairs.py`.

The private repair workspace retains the source and output hashes, replay commands, array/result comparisons, package preservation checks, PDF extraction and visual-review receipts, and comparison-projection receipts. Lawful publisher access did not permit independent verification of Ruiz's exact table decimals or Tipton and Shuster's full equation text during this repair. The endpoint derivation was subsequently reproduced from the published equations. The Ruiz table check remains open. No replacement numbers were inferred from abstracts or code inspection.

## How to generate
- Stage current public-data agreement estimates for private review with:
  `uv run python scripts/rebuild_artifacts.py --profile public-agreement --input-study-table Data/conway_studies.csv --out .pytest_tmp/endpoint-review --seed 202401 --n-boot 1000 --bootstrap-mode cluster_plus_withinstudy`.
- The five-file release is pinned at `9211aec4`. Build custom-input or
  sensitivity candidates under `.pytest_tmp/`, `.tmp/`, or another noncanonical destination.
- A future full restricted comparison requires an explicit approved source and private output, for
  example: `uv run python scripts/rebuild_artifacts.py --profile full --paco2-path /approved/restricted/source/in_silico_tcco2_db.dta --out /approved/private/workspace/tcco2-corrected-full --seed 202401 --n-boot 1000 --thresholds 45`.
- In-repository full output is accepted only under `.pytest_tmp/` or `.tmp/`; otherwise use an
  external private destination. The full profile is not a promotion command.
- Exact-count and reconstructable restricted-derived outputs, including normalized weights, must be
  written only to `.pytest_tmp/`, `.tmp/`, or an explicitly approved external private workspace.
- The full profile is not authorized for current-wave regeneration, promotion, or unfreezing. Use it
  only with the locked analysis specification, restricted-data authority and separate release authorization.

## Current status
- `artifacts/STATUS.md` is authoritative for corrected versus frozen outputs.
- `artifacts/manuscript_parameters.*` contains corrected-provisional agreement parameters under
  method revision `agreement_natural_log_tau2_direct_v1`.
- The retained PaCO2-dependent aggregates under `artifacts/` remain frozen at the legacy method revision. Files
  removed under the exact-count governance contract are not public manuscript placeholders.
- Frozen values must not be copied into a final manuscript, described as corrected, or used to make
  submission-readiness claims. Unfreezing requires an authorized downstream rebuild and release review.

## Current tracked manuscript-support files
- Error-model parameters: `artifacts/manuscript_parameters.csv` + `artifacts/manuscript_parameters.md`
  - Corrected-provisional; may support method review but not final manuscript promotion.
- Confusion matrix (rounded aggregate): `artifacts/manuscript_confusion_matrix.md`
  - Retained frozen legacy-method comparator; not release-approved.
- Two-stage strategy (rounded aggregate): `artifacts/manuscript_table2_two_stage.md`
  - Retained frozen legacy-method comparator; not release-approved.
- TcCO2 → PaCO2 prediction intervals: `artifacts/manuscript_table3_prediction_intervals.csv` +
  `artifacts/manuscript_table3_prediction_intervals.md`
  - Frozen legacy-method output.
- Results snippets: `artifacts/manuscript_results_snippets.md`
  - Frozen legacy-method output; do not copy into a current manuscript.

Also retained and frozen are `artifacts/simulation_summary.md` and
`artifacts/two_stage_summary.md`. `artifacts/STATUS.md` is the authoritative complete allowlist.

## Removed from the current tracked tree

- Operating-characteristic Table 1 CSV/Markdown.
- Exact/reconstructable confusion-matrix and two-stage CSVs.
- PaCO2 distribution, conditional-classification, misclassification-figure, and inference-demo
  outputs.

These files may be generated only in approved private output locations. Public branch and tag
history is checked against `docs/data_release_contract.json`; independently retained clones,
caches, and historical deployments outside repository-controlled refs may remain.

## Interval definitions
- Parameter summaries (δ/σ²/τ²/LoA): 95% uncertainty interval (bootstrap percentile).
- Forward classification metrics and two-stage metrics: 95% CI (bootstrap percentile).
- Inference outputs: 95% prediction interval (PI).

## November 2026 prediction letter

The frozen legacy catalog above describes the files in `artifacts/`. The public review package and its results are in [Works in progress](../works-in-progress/README.md). The methods supplement describes the cohort, study observation model, hyperpriors, source differences, variance components and numerical checks.

Reproduce the empirical runs inside the private workspace on the mini. Install the private analysis dependencies with `uv sync --locked --group manuscript`. Use `uv run --locked --group manuscript python` to run the scripts below. The eligible-record stage selects source-recorded arterial LOINC 2019-8 and 32771-8 results from encounters matching the original patient/encounter keys and records the input fingerprints. The December Stata file supplies encounter covariates. Use the original All first-day workspace and its verified full-grid receipt as the baseline. The scripts accept explicit private paths and write their full outputs there.

1. Run `cohort.py ORIGINAL STAGE ARCHIVED_DTA PRIVATE_OUTPUT` from `scripts/manuscript/`. The stage contains the arterial candidate parquet and its receipt. Its parent is the original cohort kit with keyed membership parquet. The versioned fingerprints in `private_inputs.py` bind the original private provenance record and manuscript stage receipt before any file digests are accepted. Both stages must identify the same archived Stata member, source and weighting policy. SQL and pandas independently construct the patient-weighted distribution within each setting. Eligibility counts precede first-day selection.
2. Place the accepted ICU, ARF and LFT posterior files under their stratum names in the private output directory. Use the public-adjudicated-v2 manifest and the extended, verified All posterior in the original workspace. Run `predictions.py PRIVATE_OUTPUT ORIGINAL MANIFEST`. The grid evaluator uses the mini’s Accelerate normal-mixture library from the original verified grid; its source is `mixture.c` (build with `clang -O3 -dynamiclib -framework Accelerate mixture.c -o mixture.dylib`). It integrates over the observed arterial support at quadrature orders 32 and 64, preserving contiguous chain batches for MCSE. It rechecks the All results including verified medians and stores numerical evidence privately for all four populations.
3. Run `strategy.py PRIVATE_OUTPUT ORIGINAL MANIFEST` for draw-specific forward classification, followed by `exhibits.py PRIVATE_OUTPUT PRIVATE_EXHIBITS`. Inspect the two rendered PNGs and the two Markdown summary tables before transferring those four exhibits. The full grids, numerical evidence and empirical weights belong in the private output directory. Rebuilding legacy artifacts is a separate workflow.

For the historical forward classification calculation, run `classification_figure.py PRIVATE_OUTPUT ORIGINAL MANIFEST WIP PRIVATE_EXHIBITS` with the manuscript environment. Supply the current WIP directory with the Markdown classification table, Word supplement and archived December classification PNG. The builder integrates each posterior draw over the full patient-weighted arterial support and checks the four confusion-matrix cells in both tables before rendering the figure and its historical comparison. The historical plot spans arterial values of 30–60 mmHg. In the streamlined Original Research, Figure 1 uses observed TcCO₂ on the horizontal axis and Figure 2 uses modeled overall accuracy.

Review scope includes source and model checks, private calculations and rendering. Independent statistical review is complete. External paired validation was outside scope. Journal submission awaits author approval.

Run `verify_grid.py PRIVATE_OUTPUT ORIGINAL MANIFEST` on the mini to independently recompute every integer TcCO₂ reading from 20 through 100 mmHg in all four settings (324 rows). It uses the full arterial support and posterior chains, ordinary-scale Gaussian quadrature, and separate calculations of threshold masses and chain-batch errors. It compares both quadrature orders, each median and interval, both inclusive threshold probabilities, and every decision to withhold an estimate. The 47 mmHg reading remains a worked example. The portable CI acceptance test exercises known mixture predictions across the full grid and detects incorrect holds or missing rows. Run `validate.py PATH_TO_MIXTURE_DYLIB` for the analytic mixture and ABG-referral cases. Public fit provenance is in `models/pages/summary.json`; the All precision extension and original grid receipt are on the mini.

### Reproduce the amended predictions on the private mini

Use the archived interval-precision run and its saved audit certificates. From its approved private output directory, compile `scripts/manuscript/mixture_cache.cpp` with `c++ -O3 -std=c++17 -shared -fPIC` and create a private `cache/` directory. Run `cache_private_grid.py RUN OUTPUT/cache LIBRARY` and then `reporting_grid.py RUN OUTPUT --curves` with the manuscript environment. Both scripts are in `scripts/manuscript/`. Each chart row is checked against the archived full-grid ratio estimates at both thresholds and at the six quantile cuts. The HTML viewer authenticates its accompanying JSON file and opens each of the 324 rows without a network request. Only the named manuscript exhibits go into the WIP package.

The largest saved fits had 16,384,000 retained draws per chain for All, 8,192,000 for ICU, 32,768,000 for ED/inpatient and 65,536,000 for ambulatory patients. The ambulatory sampler target was 0.99. All 48 disjoint-prefix bounding-cut checks passed. The largest endpoint bracket across settings was 0.3 mmHg. Each reported numerical bracket had one whole-unit display value.

The reporting exporter checks each reading against the cached likelihood before producing manuscript exhibits, including when called without `--curves`. That option additionally writes the private chart and viewer.

### Threshold risk and classification given an exact reading

For an exact TcCO₂ reading `t`, each saved draw supplies a density for each candidate PaCO₂ `a` at the signed offset `a − t`. Multiply by the fixed arterial weights and sum over all arterial values to get the draw's marginal density of the reading, `m(t)`. Summing only over `a ≥ h` gives `j(h,t)`. The released line at each threshold is the sum of the joint densities across draws divided by the sum of the marginal densities. For the pointwise 95% credible band, take the 2.5th and 97.5th percentiles of the draw-specific risks `j(h,t)/m(t)`, weighting the draws in proportion to `m(t)`. Thus a draw giving the reading little support contributes less to the conditional band. This band describes uncertainty about the probability for that reading. The PaCO₂ prediction interval describes variation in an individual paired arterial value.

On the mini, use `inverse_figure.py RUN PAGES CHECKS --group GROUP --draws N` for each setting. Use the receipt-bound four chains of the released fit and equally spaced draws in each chain. Compare the full-draw cached density against the approved lookup at every reading and both thresholds (absolute tolerance 2 × 10⁻¹⁰). The smaller selection used for the bands must reproduce the full-draw risk within six chain-batch Monte Carlo standard errors. Within-chain batches give the Monte Carlo error of the weighted CDF at each endpoint. Invert the CDF at the target percentile plus and minus two standard errors to express that error on the risk scale. An endpoint qualifies if the larger outward change plus the absolute difference between 32- and 64-node quadrature is at most 0.1 percentage point, and the quadrature change alone is at most 0.01 percentage point. Shade only readings where both endpoints qualify. The full-draw risk line is available at every supported reading.

| Population | Saved draws used per chain for bands | Qualified bands at PaCO₂ ≥45 | Qualified bands at PaCO₂ ≥52 |
| --- | ---: | ---: | ---: |
| All settings | 32,768 | 81/81 | 81/81 |
| Critical Care Billing | 131,072 | 81/81 | 81/81 |
| ED / inpatient | 262,144 | 81/81 | 81/81 |
| Ambulatory | 262,144 | 37/81 | 34/81 |

For Ambulatory, shading is withheld at observed TcCO₂ 48–59 and 69–100 mmHg for PaCO₂ ≥45, and at 54–100 mmHg for PaCO₂ ≥52. At least one endpoint at those readings exceeded the numerical budget. The released probability lines and the calculator's PaCO₂ prediction intervals qualified at all 324 setting–reading combinations.

Run `inverse_exhibits.py PAGES CHECKS DECEMBER_PNG PRIVATE_EXHIBITS --draws N_ALL N_ICU N_ED N_PFT`. The second figure uses the approved ≥45 line and its complement. Below an observed 45, these are false negatives and true negatives. At and above 45, they are true positives and false positives. Every column sums to one before display rounding. These exact-reading proportions have a different denominator from population-wide counts in the forward tables and from the rounded-display ABG policies. The side-by-side comparison retains the archived December figure with its arterial horizontal axis.

The plotted and Word captions for Figure 2b use the All-settings lookup row at an exact TcCO₂ of 45 mmHg. The number of true positives per 100 is the modeled probability of PaCO₂ ≥45 multiplied by 100 and rounded to a whole number, with ties rounded up. The remaining calls are false positives.

For the Word exhibits, run `inverse_documents.py PARENTS PRIVATE_EXHIBITS PRIVATE_WIP` in the manuscript environment. The default lookup directory is `models/pages`. For an alternative lookup, pass the same `--pages PAGES` directory used to generate the figure. Keep `classification-by-reading.source.json` beside the generated PNG so Word can verify both the image and lookup. The approved PR #26 image also works with its original lookup. The script checks the three clean parent documents against their SHA-256 hashes at Git revision `e7be2e6`. The supplement embeds the probability figure as Figure 2a and the classification bars as Figure 2b. The November 25 redlines used those parents. For the November 27 audit repairs, the immediate redlines use the clean files at `9211aec4`. The cumulative Short Report redline uses the December 30 DAB original. Verify that both text projections recover their respective versions and that the embedded figures match the reviewed PNGs.

### Approved summary export

Create the [pinned historical checkout](FUTURE_SETTING.md#replaying-the-november-17-release). On the controlled host, set `SAVED_RUN` to the absolute path of the archived interval-precision run in its private workspace. Its parent holds the cohort, strategy and four first-day weight files. The run includes the accepted sampler receipts, grids, reporting audit and separate ambulatory fit. Use the four verified density caches from `reporting-v2/cache`. Create a fresh private child of the run for this replay.

```sh
umask 077
LOOKUP_OUT=$(mktemp -d "$SAVED_RUN/lookup-replay.XXXXXXXX")
mkdir "$LOOKUP_OUT/cache"
for setting in all icu ed_inp pft; do
    cp "$SAVED_RUN/reporting-v2/cache/$setting.npz" "$LOOKUP_OUT/cache/"
done
(cd "$HIST_CHECKOUT" && uv run --locked --group manuscript python scripts/manuscript/export_public_lookup.py "$SAVED_RUN" "$LOOKUP_OUT" "$HIST_CHECKOUT")
cmp "$LOOKUP_OUT/conditional-lookup.json" "$HIST_CHECKOUT/models/pages/conditional-lookup.json"
cmp "$LOOKUP_OUT/conditional-release.json" "$HIST_CHECKOUT/models/pages/conditional-release.json"
```

The exporter reconciles all 324 rows and checks the ten model-input fingerprints. The two comparisons verify the released lookup and its receipt. Private caches, full curves and the generated preview stay in the private workspace. To stage the approved assets already on current `main`, use `make stage-web`.

### Whole-mmHg referral policies and encounter-selection replay

The [post hoc specification](REFERRAL_POLICY.md) defines the policies for classifying simultaneous PaCO₂ ≥45. The primary manuscript analyses still predict the arterial interval and the probabilities of ≥45 and ≥52 given an observed TcCO₂. The efficiency outcome is the expected fraction of patient-weighted occasions classified without a reflex ABG, conditional on a usable reading and a timely reference result when referred. The frequency of sensor failures and other reasons for arterial sampling, including pH and oxygenation, is unknown.

Run these commands on the controlled host with the manuscript dependencies. Create private cache, work and review directories outside the checkout. Here `STORE` is the verified manuscript workspace, `ORIGINAL` is the original first-testing-day run and `RUN` is the saved interval-precision run. The commands below refer to scripts in `scripts/manuscript/`.

1. Replay `strategy.py` using the original cohort, manifest and four 2,048-draw-per-chain selections in a private output directory containing the verified input files. Compare its `strategy.json` with the archived continuous analysis.
2. Run `referral_analysis.py STORE ORIGINAL CACHE --setting GROUP --draws N` for each setting at quadrature orders 32 and 64. Use 8,192 retained draws per chain for `all` and `icu`, and 32,768 for `ed_inp` and `pft`. Each cache receipt binds the inputs, output, generator, display integral and predictive kernel. When an implementation hash differs or an older receipt lacks the kernel hash, preserve that cache and start a fresh one for the new run. Run `referral_precision.py STORE ORIGINAL RUN CACHE` to combine the signed bin-integrated likelihood with the high-precision exact-reading control. The report checks the precision script’s hash before using its certificates. If only the precision script changes, rerun that step on the verified arrays. The tables of displayed-reading risks remain private.
3. Run `referral_report.py CACHE WORK` followed by `referral_exhibits.py WORK REVIEW`. For another cap, include the named caps in the list, for example `--caps .01 .025 .05 .10`. Rules use both arterial classes, all 81 display bins and both overflow cells. The chart uses predicted occasions per 100 at each display. Totals are posterior means. The policy tables use medians and pointwise 95% credible intervals. The step plot traces the changes in classified proportion from 1% to 10%.
4. Run `referral_cohort.py HISTORICAL_CANDIDATES PATIENT_CSV STORE ORIGINAL STAGE ARCHIVED_DTA CANONICAL_DB COHORT` in a fresh private directory. Preserve the source snapshot and verify the archived flow. Run `referral_replay_check.py NOTEBOOK_OUTPUTS COHORT ORIGINAL STAGE ARCHIVED_DTA WORK` to compare all 36 saved key sets and all arterial source records on shared encounter keys. Run `referral_cohort_prediction.py RUN COHORT WORK` against the libraries and batch cache of the saved prediction run. It checks the original cache fingerprint, the two integration orders, and the primary 47 mmHg result on the unchanged fit before reporting each pair of comparisons. Run `referral_cohort_tables.py COHORT WORK REVIEW`. The exact first-day weights and membership keys are controlled inputs.
5. In the Word-editing environment with python-docx, run `referral_documents.py PARENTS PRIVATE_WIP REVIEW WORK --editable EDITABLE_PARENT`. Use the three pinned immediate parents and December wording for the cumulative comparison. Render the resulting Word files, check headings, figures and the article limits, and verify the old and new text projections of each redline. The approved source documents and figures are in the WIP index. New tables, rendered figures and manuscripts undergo release review together on the mini.

## Independent referral-tolerance candidates

The November 27 independent-tolerance workflow evaluates nine display policies per population and checks the 12 equal-tolerance summaries against the authenticated replay reports. Run it in the locked manuscript environment with three explicit directories:

```sh
uv run --locked --group manuscript python scripts/manuscript/referral_independent.py CACHE EQUAL_REPORTS EMPTY_PRIVATE_OUTPUT
```

Use an existing empty directory in approved private storage or a dedicated child such as `.tmp/referral-run`. Both the numerical and figure builders check this destination when called from Python or the command line. Each stages its files inside the private parent and renames the complete packet into place after the build succeeds. The empirical builder checks the registry and all four equal-policy reports against fingerprints from the reviewed November 27 replay. Its manifest identifies which absolute medians or credible limits differ between quadrature orders and flags discrepancies at the displayed precision for absolute results and paired comparisons. The manuscript and figure builders also authenticate the numerical reports they consume. [Specification](REFERRAL_POLICY.md#independent-call-tolerances-november-27-2026)

Build the three revised clean Word candidates and native tracked comparisons with:

```sh
uv run --locked --group manuscript python scripts/manuscript/referral_independent_documents.py AUDITED_PARENTS VERIFIED_RESULTS EMPTY_PRIVATE_MANUSCRIPTS
```

The builder pins the audited Original Research, standalone Short Report and supplement files. It checks the result hashes, revises the affected paragraphs, and appends Supplementary Tables 28–31 and Figures 7–8. It verifies the text, tables and images after accepting and rejecting the tracked changes. Fixed ZIP metadata makes the Word files reproducible from the same inputs. The manifest records the source and output hashes and the edited paragraphs. Preserve the December comparison baseline separately. Render all candidates and inspect the affected pages before release review.

The historical public Word and Markdown exhibits are checksum-pinned at their original precision. Regenerated detailed exhibits and Supplementary Table 25C use one decimal for the ambulatory fixed-band probability of a wrong positive call. The current condensed coauthor packet omits this cell. Empirical outputs stay in approved private storage.

The numerical and figure commands accept `--synthetic` for the analytic fixture generated in `tests/workflows/test_referral_independent.py`. Both builders verify the source receipts and SHA-256 hashes of the fixture’s risk certificates and draw arrays in all four settings at orders 32 and 64. The empirical Word builder rejects fixture results. Run `uv run --locked --group manuscript pytest -q tests/workflows/test_referral_independent.py` for the workflow acceptance checks. On the controlled host, set `TCCO2_REVIEWED_REFERRAL_RESULTS` to the reviewed private results directory to include the empirical Word round trip and the check that empirical inputs cannot be labeled synthetic. The repeatable synthetic results are in `.pytest_tmp/referral-independent/synthetic-acceptance/`.

## Importing a newer Word revision

From the Air checkout, run `make manuscript-wip` with Python, Pandoc, GitHub CLI and SSH access to the mini. Both hosts are checked for letter and supplement Word files in the checkout’s top-level `Drafts/` and the older working clone’s top-level `Drafts/`. Subdirectories contain conference material and are outside this import. Identical editable copies named “Current TcCO2 Letter.docx” and “Current TcCO2 Supplement.docx” were placed in both checkout draft folders. New revisions may use dated filenames containing “letter” or “supplement.”

The command compares SHA-256 hashes against current remote main. It prepares visible text and tables in a local Word review copy. Inspect it beside the current public Word file and reconcile changes in Word. Existing approved figures are carried forward by content hash. Other illustrations receive a review marker. Native Word equations retain their mathematical structure. Verify the prose, tables, authorship, graphics and source inventory before using the printed digest to open a draft PR. A changed review copy produces a new digest. Compare divergent edits, stale copies and newly named revisions with current main in Word. Save the reconciled document under the current source filename on its Mac. Keep superseded revisions in a local archive outside the import folders. An unavailable Mac is identified in the command output.

## Endpoint uncertainty review packet

Use the public Conway Figshare v2 RData (file 11409167) and an empty private review directory. The review builder verifies the file checksum, runs the historical and current R replays, compares the current result with Python, and stages the four-stratum website comparison. The Word builder accepts the saved or rebuilt independent-tolerance manuscripts. It checks a pinned digest of every package member's name and content, including figures and relationships. The manifest also records the SHA-256 of the actual input file.

```sh
uv run python scripts/manuscript/endpoint_review.py /private/path/data.Rdata /private/empty-review
uv run --locked --group manuscript python scripts/manuscript/endpoint_documents.py /private/referral/manuscripts-final /private/empty-review /private/empty-manuscripts
```

This step produces the predecessors for the [private coauthor copies](#rebuilding-the-private-coauthor-copies). It uses Python with python-docx, NumPy and lxml. The Short Report gives the historical point limits and the new-pair prediction. The full paper and supplement report the endpoint CIs.
