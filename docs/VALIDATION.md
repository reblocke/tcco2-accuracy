# TcCO2 Accuracy — Validation Targets

The manuscript acceptance path uses the signed exact-reading mixture and independent rounded-bin CDF fixture, then compares the empirical grid, qualified bands, named cutoffs and operating characteristics with the reviewed releases on the controlled host. The workflow test checks the ordered cutoff sequence drawn in both referral panels and the threshold lines drawn in all four prediction panels. At both quadrature orders, widening the fixed interval from 40–50 to 35–55 must add exactly the referrals at displays 35–39 and 51–55 on every draw. The paired count oracle retains its original floating-point tolerance and displayed-precision checks. [Commands and inputs](../REPRODUCE.md#verification)

## Test selection and repeatable evidence
- Prefer E2E tests for complex features. Keep an isolated check only when its assertions detect a
  meaningful failure that the E2E assertions miss, and remove redundant smoke, shape, signature,
  fixture-only, and implementation-mirroring checks. For new isolated tests, enumerate the failure
  modes and write the test before implementing the code, as required by `AGENTS.md`.
- Browser E2E currently covers UI flows and rendering, but does not independently verify numerical
  values, extreme-tail or bin-edge behavior, offline manuscript/rebuild workflows, atomic artifact
  rollback, or repository data-release boundaries. Retained scientific, contract, and workflow
  regressions cover those gaps with independent equations, expected outputs, or failure cases.
- Repeat with `make e2e`. Each run writes `.pytest_tmp/e2e/results.xml` and per-test
  `.pytest_tmp/e2e/browser/<test-directory>/trace.zip` archives, including successful runs. Replay
  them with `uv run python -m playwright show-trace PATH_TO_TRACE`; rerunning replaces the artifacts.

## Corrected agreement method
- The parameter revision is `agreement_natural_log_tau2_direct_v1` and the current endpoint CI method is `tipton_shuster_dl_eq4_12_v1`. Both are provisional.
- Statistical authority: Tipton and Shuster equations 4.4–4.5, 4.12, 4.16 and 5.6
  (PMCID `PMC5585060`). The linked Conway Figshare source and Table 1 are preserved as
  published/legacy comparators, not correctness targets for the corrected equations.
- TCCO2-002 source recovery and checksum documentation are complete: `Data/PROVENANCE.md` records
  the author-supplied Tipton-Shuster R supplement and Conway application archive with authoritative
  links, retrieval dates, file identifiers, SHA-256 values, citations, and license/redistribution
  dispositions. Its deliberate link-and-checksum-only non-retention policy creates no repository,
  private, or retained local copy.
- TCCO2-005 equation tests use a standalone test-only oracle written from the cited equations, a
  one-row hand calculation, coherent natural/base-10 scale equivalence, direct-scale τ²
  uncertainty, a negative raw DL estimate with a zero-truncated production-summary boundary, a
  single-study boundary, and unit-rescaling equivariance. Production numerical functions are not
  imported into the oracle. Closed-form production/reference comparisons use `rtol=0` and
  `atol=1e-12`. All four legacy groups are compared to a quadratic-form oracle.
- Point estimates and LoA are required to remain finite at the τ²=0 boundary. The variance approximation uses an untruncated moments estimator. Coverage near a zero-truncated estimate remains uncertain.
- The published fixture remains numerically immutable; the retained LoA comparison and workflow
  comparator checks use it separately from corrected-method values.
- Final release and downstream promotion require separate authorization. [Release status](../artifacts/STATUS.md)

The 75-row Figshare replay gives Var(estimated tau2) 8.108117 mmHg⁴, endpoint SE 0.751262 mmHg and margin 1.496922 mmHg. Nominal CIs are −11.58 to −8.59 and +8.42 to +11.41 mmHg. The 76-row union has outer bounds −11.61 and +11.39 mmHg. The release parity test executes the pinned November source in isolation with the original seed. Set `CONWAY_RDATA_PATH` to run the external archive export test from private storage.

## Scientific input validation
- Conway table validation fails closed for an empty table, an empty selected subgroup, blank or
  duplicate identifiers after whitespace stripping, non-integer counts, `n_participants <= 1`, or
  `n_pairs < n_participants`.
- Export regressions require missing or blank RData/count identifiers and non-integer observed
  counts to fail even under `--no-strict` or `--allow-missing-counts`.
- Supplied `sd` and `s2` values must be finite and strictly positive. When both are present,
  `sd²` and `s2` must agree at `rtol=1e-10`, `atol=1e-12`. Optional `c` must be finite,
  at least 1, and agree with `n_pairs / n_participants` at the same tolerance.
- Conway study flags may overlap; validation must accept a row selected into multiple Conway
  subgroups. Record-level PaCO2 distribution groups remain mutually exclusive.
- Retained PaCO2 observations and prior support values must be finite and strictly positive.
  Genuinely missing source-distribution observations are dropped before validation; nonnumeric,
  infinite, zero, and negative retained values fail closed. A finite positive value above the
  observed support is accepted because no evidence-based upper validation bound is specified.
- Prepared PaCO2 inputs drop rows with genuinely missing `paco2` before validating the retained
  rows; each retained subgroup must be non-missing and normalize to `pft`, `ed_inp`, or `icu`. Raw
  assignment flags must be binary 0/1 whenever non-missing; only genuinely missing flag values are
  replaced by 0.
- Prior group labels must be non-missing and nonblank and, after normalization, contain exactly
  `pft`, `ed_inp`, `icu`, and `all`, with neither missing nor extra groups.
- Classification thresholds, including the two-stage truth threshold, must be finite and strictly
  positive. Two-stage TcCO2 zone boundaries must be finite and strictly ordered; negative finite
  boundaries remain valid.
- Regression coverage belongs in `tests/core/test_validate_inputs.py` and the affected PaCO2,
  posterior, simulation, two-stage, workflow, and browser-contract tests. These validation changes
  do not authorize regeneration or promotion of frozen PaCO2-dependent artifacts.

## Workflow validation stages

### Corrected agreement comparison
- Purpose: recompute corrected bias/SD/τ²/LoA per subgroup from public Conway inputs and compare
  them with the frozen published values.
- Invariants: LoA identity plus independent equation, dimensional, scaling, and boundary tests in
  `tests/core/`.
- Artifacts: `artifacts/meta_loa_check.md`, `artifacts/conway_table1_fixture_summary.md`.
- Scientific claim: the corrected implementation follows the cited equations; it is expected to
  diverge materially from the inherited Table 1 reproduction because the inherited log transform
  and τ² uncertainty scales were inconsistent.

### Bootstrap uncertainty propagation
- Purpose: propagate δ/σ²/τ² uncertainty with study-level (route-1) bootstrap.
- Invariants: reproducibility, τ² >= 0, method/status metadata, and committed-versus-recomputed
  same-seed checks.
- Artifacts: `artifacts/bootstrap_params.csv`, `artifacts/bootstrap_summary.md`.
- Scientific claim: between-study uncertainty in δ, σ², and τ² is propagated using the
  corrected provisional method.

### PaCO2 distribution ingestion
- Purpose: ingest PaCO2 distributions and assign mutually exclusive subgroups.
- Invariants: subgroup assignment, prepared-label allowlisting, raw binary-flag validation, and
  quantile checks in `tests/core/test_paco2_distribution.py`.
- Artifacts: no restricted-derived distribution summary or prior is tracked. Tests use a clearly
  synthetic prior fixture.
- Status: the former distribution summary and reconstructable prior were removed from the current
  tree under `docs/data_release_contract.json`. Private future rebuilds remain frozen and gated.

### In-memory draw-aligned downstream workflow
- Purpose: prepare aggregate-only downstream summaries from caller-supplied in-memory data without
  reading paths, writing files, changing the browser, or promoting artifacts.
- Invariants: the primary policy selects one earliest provided PaCO2 value per patient within each
  setting and one earliest overall record for pooled All. Missing, blank, mixed-type, tied, duplicate,
  aliased-role, reserved-role, or inconsistent patient/encounter/order fields fail closed; adjacent
  large integer order values retain exact precision. Patient clusters, within-cluster values, and
  Conway effect rows are canonicalized before seeded resampling, with exact regression coverage for
  input-row permutation invariance. Ordinary patient-cluster bootstrap proposals may be redrawn only
  when a truth class is absent, with at most 100 attempts and at most a 1% rejected-proposal fraction
  per setting. Zero or overflowing total variance and non-estimable metrics fail closed.
- Privacy boundary: raw replicate values remain private to the workflow process. The public result
  has only 2.5/50/97.5 summaries, aggregate stability diagnostics, and a manifest without patient
  identifiers, encounter identifiers, order values, target values, bins, weights, or counts. The
  target revision must be a bounded opaque token; path-like, free-text, control-character, and
  overlength inputs fail before manifest construction, while excluding identifiers remains the
  caller's responsibility.
- Monte Carlo gate: exactly one predetermined independent repeat is retained. Every combined
  batch-quantile MCSE must be no greater than one tenth of reporting precision; two-MCSE agreement is
  descriptive. Same-sized seed retries are not permitted.
- Coverage: `tests/core/test_downstream.py`, `tests/core/test_bootstrap.py`, and
  `tests/workflows/test_downstream_workflow.py` use synthetic inputs for deterministic and hand-
  calculated summaries, ordinary prevalence resampling, redraw limits, setting-specific indexing,
  publication clustering, row-permutation invariance, strict workflow controls, input validation,
  exact output schemas, parameter routing, aggregate-only output, manifest serialization,
  development-contract labeling, and stability pass/failure behavior.
- Synthetic scale check (2026-08-07): 600 synthetic patients, the canonical public Conway table,
  10,000 primary draws, and one independent repeat completed in 524.4 seconds with approximately
  183 MiB maximum resident memory and no degenerate target redraws. This passes the predefined
  30-minute/2-GB performance threshold, so no optimization was added. Only 172 of 756 result
  components met the combined-MCSE precision threshold. The diagnostic run set
  `require_stability=False` only so those aggregate diagnostics could be inspected; the normal hard-
  gated workflow would raise and require more draws. The MCSE tolerance was not widened.

### Forward simulation
- Purpose: propagate bootstrap parameters through TcCO2 accuracy metrics.
- Invariants: moment/interval checks plus finite analytic likelihood-ratio comparisons at normal
  z values of ±8 and ±12 in `tests/core/test_simulation.py`. Survival and LR calculations are
  performed without `1-cdf` subtraction.
- Artifacts: `artifacts/simulation_summary.md`.
- Status: retained as a frozen aggregate legacy-method comparator; it is not corrected or
  release-approved.

### Inverse inference
- Purpose: compute TcCO2 → PaCO2 posterior intervals and exceedance probabilities.
- Invariants: likelihood/prior checks, exact survival-tail checks at z values of ±8 and ±12 in
  `tests/core/test_inference.py`, and determinism in `tests/workflows/test_workflows.py`.
- Artifacts: the detailed inference demo was removed. Prediction-interval CSV/Markdown files remain
  tracked only as frozen aggregate legacy-method comparators.
- Status: no current corrected-method or release-approved downstream claim is made.

### Conditional misclassification curves
- Purpose: summarize conditional TN/FP/FN/TP probabilities by true PaCO2 bin.
- Invariants: probability mass, raw-value truth assignment, half-open edge handling, legacy-display
  independence, decimal-width exact-edge handling, and 44.49/44.50/44.99/45.00/45.01 mmHg boundary checks in
  `tests/core/test_hybrid_bootstrap_and_conditional.py`. `paco2_bin` and `paco2_bin_upper`
  identify `[lower, upper)`; truth is never derived from either edge.
- Artifacts: detailed conditional-classification CSV/Markdown files were removed from the current
  tracked tree.
- Status: future private regeneration remains frozen; no current corrected-method claim is made.

### Two-stage probability stability
- Purpose: calculate lower, reflex, and upper-zone probabilities without normal-tail cancellation.
- Invariants: zone mass, stable `[8 SD, 12 SD)` interval probability, positive mass for an ordered
  interval only `1e-16` SD wide, nonzero 12-SD survival, and finite extreme-tail LR checks in
  `tests/core/test_two_stage.py`.
- Status: implementation corrected for future private rebuilds; retained rounded
  `artifacts/two_stage_summary.md` and `artifacts/manuscript_table2_two_stage.md` remain frozen,
  were not regenerated, and are not release-approved. Their detailed CSVs were removed.

### Manuscript reporting outputs
- Purpose: generate manuscript-ready tables, figures, and results snippets.
- Invariants: smoke test in `tests/workflows/test_manuscript_workflow.py`.
- Artifacts: retained files are enumerated in `artifacts/STATUS.md`; detailed Table 1 and selected
  exact/reconstructable CSV outputs were removed under the release contract.
- Status: frozen at the legacy agreement-method wave. These values must not be copied into a final
  manuscript or described as corrected until the downstream regeneration gate is complete.

### Browser contract and static app
- Purpose: check that the public views use the approved summary releases and that
  the advanced calculator calls the Python source of truth through a JSON-safe contract.
- Invariants: `tests/contracts/test_browser_contract.py` compares contract outputs to
  `predict_paco2_from_tcco2`, verifies likelihood-only default behavior, requires an explicit
  synthetic prior for prior-weighted mode, and rejects malformed study/prior uploads and stale
  parameter provenance. Direct Python API tests retain default-mode and missing-prior checks
  because the browser supplies or validates those arguments before calling the API.
- Staging: `tests/contracts/test_stage_web_python.py` enforces the public-data allowlist, removes
  stale private priors, and checks lookup, plot, and policy bytes against the release contract.
- Browser checks cover the four-stratum table without JavaScript, exact lookup selection, inclusive 45 and 52 mmHg tails, range and threshold highlighting, legacy lookup compatibility, input invalidation, client-side privacy, and Python-worker parity with twenty offline conditional reference cases.
- The research companion tests cover linked readings and settings, partially held predictions,
  likelihood scaling across zoom ranges, the arterial reference density beside the prediction
  interval, and failed release checks. Policy checks use invented display histograms to exercise
  the seven rules across four settings, 81 on-grid bars, both grouped tails, error hatching and marker movement.
  The tests measure bar heights against the labeled axis, compare the accessible table with the
  fixture and use the pooled policy controls while the histogram request is pending. Separate
  cases cover failures of the policy and prediction assets. The staging checks reject extra
  fields, unneeded error portions and mismatched release receipts before copying a histogram.
  The repository and Git history checks recognize the exporter's private verification record
  even under a different filename.
- On the controlled host, compare the histogram candidate at both reviewed integration orders.
  Check the 83 unrounded bins against 100 per setting, sum the classified and referred bins
  against draw-level means for each strategy, and compare the six outcomes, referrals and ABGs averted against
  manuscript Tables 1 and S4. Monte Carlo variation in bar heights can cross the last displayed
  hundredth. The public summaries retain the manuscript’s reporting precision.
- After a Pages release, use the [live smoke test](DEPLOY_PAGES.md#verify-the-live-deployment)
  to check the deployed user paths and approved asset bytes. At both viewport widths, the test
  selects Ambulatory, changes strategy and checks the referral band, both tail actions and the outcome estimates with their credible limits.
  These checks establish software behavior. Independent prediction coverage, threshold calibration,
  and clinical impact remain unmeasured.
- Scientific claim: browser-facing outputs are a serialization of the authoritative Python model, not
  a separate JavaScript implementation.
- Version gate: canonical parameter assets must contain exactly one current method revision and
  provisional status. Missing, stale, or mixed metadata fail closed. Both Pages views identify research use and describe the evidence gap for individual prediction interval coverage and threshold calibration.
- Routing gate: grouped parameter inputs must contain the requested mapped group. Missing groups
  fail closed in Python and Pages, clear any prior browser result, and expose no pooled fallback.
  Successful outputs record `requested_group` and `parameter_group_used`; uploaded subgroup-specific
  study calculations are marked `single_model`.

## Artifact and release gates
- `docs/data_release_contract.json` rejects prohibited tracked paths and exact or reconstructable
  restricted-derived schemas, verifies the public Pages data allowlist and pinned lookup bytes, and
  preserves exact hashes for the five canonical agreement artifacts and eight retained frozen
  downstream comparators. Alternate known output extensions and prohibited CSV/TSV/XLSX schemas
  are covered so a format change does not bypass the gate. Legacy binary `.xls` is unsupported and
  prohibited from the tracked tree because the locked environment cannot inspect it reliably.
- `docs/restricted_data_provenance.template.json` retains `HUMAN REVIEW REQUIRED` for unresolved
  ownership, IRB/protocol, waiver, DUA/authorization, extract, source-system, observation-unit,
  repeated-patient, permissions, and retention fields.
- The public agreement profile writes five Conway-derived outputs to an explicit scratch
  destination. Tests check that this profile cannot load restricted PaCO₂ data and rejects the
  repository `artifacts/` destination, including filesystem aliases, before starting a rebuild.
- The release replay uses the [pinned checkout and settings](../artifacts/STATUS.md#corrected-provisional-artifacts).
  Tests compare its five outputs with the release files and check CSV/XLSX parity. Browser
  staging checks the approved prediction assets separately. A regression test interrupts a
  candidate write and checks that the destination returns to its previous state.
- `--profile full` requires an explicit restricted source and a scratch/private output directory.
  It remains a legacy comparison workflow. The separate in-memory TCCO2-006 workflow implements
  the specified setting-specific/pool index rules, publication-cluster bootstrap, ordinary patient-
  cluster resampling, draw-aligned joint uncertainty, aggregate-only run manifest, 10,000-draw
  minimum, and target-scale Monte Carlo stability checks.
  It accepts in-memory data only, writes nothing, and does not alter this legacy profile or public
  artifacts.
- Restricted-derived prior or exact-count regeneration is allowed only under `.pytest_tmp/`,
  `.tmp/`, or an explicitly approved external private workspace. [Public staging allowlist](data_release_contract.json)
- Retained rounded/aggregate downstream files remain frozen historical comparators, not
  release-approved outputs. No PaCO2-dependent result was regenerated, promoted, or unfrozen in
  this governance wave.
- Public branch and tag history is rewritten and checked against the release contract. Independently
  retained clones, caches, and historical deployments outside repository-controlled refs may remain.
- Final tag, removal of provisional copy, manuscript unfreeze, submission-readiness claims, and
  final downstream promotion require separate authorization, the locked analysis specification and completed restricted-data authority and provenance review.

### TCCO2-008

Run `make future-setting-recovery` for the independent Gaussian likelihood checks, transformed-unit posterior contrasts, fixed-seed generative study, forward/inverse comparison with independently integrated truth, and fixed index selection. The run directory includes scientific_checks.json and recovery.json. Run `make future-setting-fit` for the per-stratum diagnostics, predictive checks, Monte Carlo and quadrature records, and candidate tables. The [acceptance protocol](../models/future_setting/acceptance.md) sets the thresholds.

The November 15 candidate run `public-adjudicated-v2` passed for ICU (16 units), acute respiratory failure (14), and lung function (4). That run held the main fit pending review of Simon 2003. The three accepted fits had four chains, zero post-warmup divergences and zero maximum-treedepth hits. CmdStan reported five rejected proposals during warmup across these three accepted fits. The largest continuous endpoint Monte Carlo SE, including pointwise endpoint interval bounds, was 0.0243 mmHg. The largest threshold-probability Monte Carlo SE was 0.000225. Quadrature orders 32 and 64 agreed on every discrete quantile.

After the [Simon adjudication](../models/future_setting/README.md#original-report-decisions) in `017bfe6`, run `public-main-simon-2003` fit the overall stratum at revision `5126cb7` with 75 units from 73 publications. For one paired observation in a new comparable setting, the predictive arterial-minus-transcutaneous median was −0.34 mmHg and the central 95% interval was −11.49 to +11.19 mmHg (width 22.68). The variance contributions were 26.47 mmHg² within settings, 5.21 mmHg² from between-setting bias and 0.081 mmHg² from uncertainty in the overall mean bias. The observed means, SDs and correlation of the study summaries fell within their respective 95% replicated intervals.

The first four-chain attempt passed with 4,000 retained draws per chain. The largest rank-normalized R-hat was 1.00074, the smallest bulk ESS was 20,904 and the smallest tail ESS was 11,366. Nine nonfinite proposals were rejected before retained sampling. There were zero post-warmup divergences or maximum-treedepth hits. The maximum Monte Carlo SE was 0.02334 mmHg across the reported continuous endpoints and 0.000197 for threshold probability (rounded up). All 15 synthetic-prior conditional quantiles resolved to a support point. Quadrature orders 32 and 64 agreed to within 0.000001 mmHg for predictive endpoints and 0.000001 for threshold probabilities. The candidate tables and diagnostics are under `.pytest_tmp/future-setting/public-main-simon-2003/`.

In `recovery-adjudicated-v2`, the largest absolute predictive endpoint error against the generating model was 0.418 mmHg. The fitted interval contained 95.26% of the independently integrated generating distribution. All 15 conditional quantiles matched their true support points. The largest absolute threshold-probability error was 0.0269. The fixed-seed rerun `recovery-main-simon-2003` reproduced both the scientific-check and recovery receipts byte for byte. These are results of one prespecified simulation. [Private application and Pages lookup release record](../models/pages/conditional-release.json)

### Future-setting Pages preview

The comparison uses the two completed candidate runs above. Browser parity covers all 20 synthetic-prior cases across four source strata. The overall case at TcCO₂ of 45 mmHg gives a PaCO₂ median of 49, a central 95% interval from 41 to 57 mmHg, and P(PaCO₂ ≥45) of 0.6316. Additional native comparisons on five off-grid offsets per stratum, including ±47.875 mmHg, found maximum absolute log-density error below 0.000001 and CDF error below 0.000001. Quantiles obtained by inverting the compact CDF differed from the uncompressed predictive endpoints by less than 0.000007 mmHg. All four evaluators withheld a deliberately unresolved median. The stored grid bounds apply to arterial minus transcutaneous CO₂.

Use `make verify` for the browser and scientific regression cases. Use `make visual-qa` for desktop and mobile-emulated Chromium renders and a cold-start measurement on the largest compressed kernel. The approved four-setting public lookup is documented in the [release record](../models/pages/conditional-release.json). These engineering checks do not measure individual coverage or clinical threshold calibration.

The advanced calculator downloads Pyodide and its numerical packages on first use. Browser verification allows five minutes for the first calculation and checks the returned numerical results against the offline references. The visual QA report records the actual elapsed time.

The dense-prior previews for the opening view and the 47 mmHg synthetic example are written by `make visual-qa` under `.pytest_tmp/e2e/prediction-interval-preview/`. Browser checks cover equality, independently withheld tails, local version-1 summaries, prediction-band endpoints, threshold-invariant interpretations, setting-specific wording, and full-range inspection.

The offline private-preview E2E uses invented index frequencies and an independently calculated Gaussian reference at TcCO₂ 47 mmHg. The release checks reject the private chart format at the summary promotion path, including when its digest is pinned, and recognize the file after a rename in Git history.
