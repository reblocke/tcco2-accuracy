# Historical TcCO₂ analyses

The reproducible predecessor is [d491fbdff24d21d4eb13daa3501bc0fa18b8ae14](https://github.com/reblocke/tcco2-accuracy/tree/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14). The November 28 paper, standalone letter and supplement are coauthor records. Their private review packet includes the immediate Word parents, final sources, checks, analysis register and package manifest. Preserve author edits separately. The approved public reading copies remain checksum-bound at their original paths.

## Route and dependency inventory

Names below refer to `scripts/manuscript/` at the predecessor revision. Each row lists the consumer and the disposition of its inputs or products.

| Consumer | Sources at the pinned revision | Disposition in the lean workflow |
| --- | --- | --- |
| Four patient-weighted first-day distributions | `cohort.py`, `private_inputs.py` | Authenticate the existing cohort checks, flows and prior files. Re-extraction is an explicit private reproduction step. Share the digest and output-directory safeguards. |
| Qualified exact-reading grid | `cache_private_grid.py`, `reporting_grid.py`, `verify_grid.py`, `direct_density.py`, `mixture.c`, `mixture_cache.cpp` | Reuse the accepted full-draw densities, full support, independent cuts and quadrature receipts. Keep the acceleration and independent integration for explicit recomputation. |
| Credible bands for threshold risks | `inverse_draws.py`, `inverse_figure.py`, `inverse_exhibits.py` | Use the qualified pointwise endpoints in Figure 1. Preserve generation, draw selection and checksum evidence. |
| Rounded-display joint probabilities | `referral_analysis.py`, `referral_precision.py`, `referral_report.py`, `referral_provenance.py`, `referral_quadrature.py` | Share certificates, both integration orders, provenance and design cutoffs. The legacy report also computes reference-class policies. |
| Accuracy figure and asymmetric comparisons | `referral_independent.py`, `referral_accuracy.py`, `referral_exhibits.py` | The lean route evaluates selected policies directly on common draws. Replay the 36-policy, 72-comparison packet separately. |
| Matched-budget weighted optimizations | `referral_weighted_frontier.py` and `referral_accuracy.py --weighted-frontiers` | Both pooled threefold-weighted optimizations are archived, with the selected intervals, figure sources, tests and private replay. |
| Arterial-code, encounter-order and transport checks | `referral_cohort.py`, `referral_cohort_prediction.py`, `referral_cohort_tables.py`, `referral_replay_check.py` | Cite the adjudicated cohort and selected saved sensitivity results. The full reconstructions and factorial comparisons are explicit replays. |
| Earlier prediction and continuous policies | `predictions.py`, `exhibits.py`, `strategy.py`, `validate.py` | The single 45 cutoff and continuous 40–50 rule are historical. Keep the shared draw loader needed by the display-integral generator. |
| Exact-reading classification displays | `classification_example.py`, `classification_figure.py`, `classification_plot.py` | Historical publication figures and their parity/caption checks. |
| Historical agreement endpoints | `endpoint_review.py`, `overall-envelope.R` | Use the verified Eq. 4.12 result for the 75 archived summaries in S2. Preserve Eq. 4.13 replay and independent code. |
| Word generation and revisions | `inverse_documents.py`, `endpoint_documents.py`, `referral_documents.py`, `referral_independent_documents.py` | Pinned editorial routes. Existing callers and round-trip tests can still exercise their immediate predecessors. Word is outside the lean build. |
| Release, source inventory and Word import | `export_public_lookup.py`, `export_prediction_plots.py`, `check_package.py`, `sources.py`, `wip.py` | Separate release consumers. Keep all public asset checks and source import guards. |

The Bayesian agreement fit, pure future-setting, conditional-reporting and referral functions remain scientific dependencies. The staged browser consumes additional package modules and its immutable release inputs. Keep the bootstrap, two-stage and simulation compatibility routes and Stata sources for their offline/browser callers; the manuscript has no dependency on running those analyses. Predictive variance, single-cutoff metrics, the reference-class FNR/FPR optimization, preliminary CHEST comparisons and Word redlines are historical reporting products. Source adjudication and the two citable conference abstracts remain available.

## Replay

Use a separate checkout at the full revision above with its `uv.lock`. The [pinned reproduction guide](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md) gives the environment, arguments, input receipts and reference outputs for each route. On the controlled host the archived private packet's recipe and checker reproduce the reviewed Word/PDF exhibits. Use fresh private output directories and the recorded immediate parents. Exact priors, posterior draws, certificates, full curves and unpublished tables stay on the controlled host. The [artifact promotion contract](../artifacts/STATUS.md) identifies the five pinned agreement files. The dated [decisions](../docs/DECISIONS.md) explain the scientific differences among these generations.

## Shared package and release consumers

| Components under `src/tcco2_accuracy/` | Consumer and disposition |
| --- | --- |
| `core/future_setting`, `_posterior`, `conditional_reporting`, `pages_prediction` | Keep the agreement kernel, exact conditioning, quantile convention, brackets and display rounding shared with the released calculator. |
| `core/referral_policy`, `core/referral_tradeoffs`, `reporting/referral_tradeoffs` | Active integer-bin law, cutoffs, draw-wise evaluation and paired ratios. The class-level and expanded report functions retain historical callers. |
| `core/referral_frontier`, `reporting/referral_accuracy` | Historical optimization and accuracy exhibits. Both weighted optimizations have an explicit replay at the predecessor revision. |
| `workflows/future_setting_data`, `future_setting_fit`, `future_setting_inverse`, `conditional_lookup` | Explicit scientific recomputation, recovery and release preparation. The manuscript authenticates saved fits and input identities. |
| `core/conway_meta`, `bland_altman`, `bootstrap`, `two_stage`, `conditional`, `inference`, `downstream`, `paco2`, `simulation`; related `workflows/` and compatibility wrappers | Retain historical agreement reconstruction, downstream APIs, frozen artifacts and browser consumers. The repeat adjustment in `core/conway_meta` also serves the agreement-fit preparer. |
| `workflows/private_chart`, `private_preview_html`, `_private_output`; public export and staging scripts | Separate viewer, private-output and release consumers. Browser source membership is explicit in [the staging script](../scripts/stage_web_python.py). The manuscript writes its own private exhibits. |

## Size of the reporting routes

The table compares the predecessor with the commit that introduced `analysis/run.py` on `main`. To reproduce it from the root of a full clone on `main`, run

```sh
refactor_commit=$(git log -1 --first-parent --diff-filter=A --format=%H -- analysis/run.py)
python3 scripts/measure_manuscript_routes.py --current "$refactor_commit" --list
```

To measure the current checkout, omit `--current "$refactor_commit"`. The script reads both revisions with Git. It follows repository-local Python imports, including package initializers and imports inside functions, and includes scientific source files checked by digest. It excludes the synthetic-only branch from the empirical route. Lines include comments and blank lines. Third-party packages, tests, private editorial scripts, data, and the internal content of binary inputs are outside the count.

| Route | Reporting entry points | Manuscript-specific files / lines | Whole local Python closure, files / lines |
| --- | ---: | ---: | ---: |
| Predecessor figures and tables from cached inputs | 5 | 18 / 3,144 | 67 / 10,313 |
| Predecessor figures, tables and the four public Word predecessor builders | 9 | 22 / 4,703 | 71 / 11,872 |
| Empirical figures and tables when the refactor entered `main` | 1 | 17 / 2,268 | 40 / 5,198 |

The earlier directory inventory contained 42 files and 7,193 lines, including fit utilities, release scripts, R and compiled-source helpers. It was larger than the dependency set for a routine reporting run. Most of the reduction comes from removing Word and expanded policy reporting from the manuscript route. The shared source and receipt checks, package initialization and independently callable browser impose a floor on the file count. Both the earlier route and the current route retain their numerical audit trails.
