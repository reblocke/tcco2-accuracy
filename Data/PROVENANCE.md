# Data Provenance

## Conway study table

- Canonical Conway table: `Data/conway_studies.csv` supplies the artifact promotion workflow.
  The human-editable mirror is `Data/conway_studies.xlsx`. Contract tests require semantic
  equality within `1e-12`.
- Template for future additions: `Data/conway_studies_template.xlsx`.
- Count fallback for the Conway export workflow: `Data/data_counts.csv`.
- Source article: Conway A, Tipton E, Liu W-H, Conway Z, Soalheira K,
  Sutherland J, Fingleton J. *Accuracy and precision of transcutaneous carbon
  dioxide monitoring: a systematic review and meta-analysis.* Thorax.
  2019;74(2):157-163. doi:10.1136/thoraxjnl-2017-211466.
- Source data/code record: https://figshare.com/articles/dataset/Accuracy_of_TcCO2_monitoring_meta-analysis/6244058
- Statistical-method authority for the corrected agreement equations: Tipton E, Shuster J.
  *A framework for the meta-analysis of Bland-Altman studies based on a limits of agreement
  approach.* Statistics in Medicine. 2017;36(23):3621-3635. doi:10.1002/sim.7352;
  PMCID: PMC5585060. Equations 4.4–4.5, 4.12, and 4.16 establish the natural-log
  within-study variance transform and the direct-scale between-study variance contribution.
- Author-supplied Tipton-Shuster R supplement retrieved 2026-08-07 from the
  [PMC article record](https://pmc.ncbi.nlm.nih.gov/articles/PMC5585060/) as
  [`NIHMS880429-supplement-Supp_code.R`](https://pmc.ncbi.nlm.nih.gov/articles/instance/5585060/bin/NIHMS880429-supplement-Supp_code.R):
  2,521 bytes; SHA-256
  `b4196571366158af1f0f32d9afaf93df10d069ce4d54fbb294ea31d0b853fac9`.
  Wiley lists the corresponding supporting item as
  [`sim7352-sup-0001-BA_Final_R_code_SHARING.R`](https://onlinelibrary.wiley.com/action/downloadSupplement?doi=10.1002%2Fsim.7352&file=sim7352-sup-0001-BA_Final_R_code_SHARING.R).
  No explicit redistribution license was identified, so the repository links to but does not
  redistribute the file. TCCO2-002's archival disposition is link-and-checksum-only:
  no repository copy, private archive, or retained local copy is maintained. This deliberate
  non-retention completes the ticket; reviewers can retrieve and verify the source from the
  recorded URLs and SHA-256 value. The supplement confirms the natural-log transform and `exp()`
  back-transform; it is methodological provenance rather than independent validation or production
  code. Its example has a function-name mismatch and does not apply the repository's production
  zero-truncation policy for a negative raw DL estimate, so it is not treated as a release oracle.
- Source comparison retrieved 2026-08-03 from Figshare record version 2 (CC BY 4.0):
  - `TcCO2 meta-analysis.Rmd`, Figshare file ID `11643593`, SHA-256
    `238bccbaf92c3cdea715db6960c1d585431423782b48c376ad9281864c29f100`.
  - `data.Rdata`, Figshare file ID `11409167`, SHA-256
    `7c195f92f96bce3667bd90a2a55702ad51c88c40ce3ae11772ca4d6c6ef2a935`.
- The Figshare implementation is used as legacy provenance, not as the corrected equation
  authority: it stores base-10 log-variance values while applying a natural-log correction and
  later uses a natural-exponential back-transform; it also pairs direct-scale `Var(tau2)` with a
  log-scale coefficient in the analytic LoA interval.
- No external RData, R Markdown source archive, or article PDF is redistributed in this repository.
  Stable identifiers and checksums are recorded so reviewers can obtain and verify the originals.
- Public-branch rule: keep the curated CSV/XLSX inputs and cite/link the source
  records. Do not mirror third-party PDFs, duplicated supplement folders, or
  binary RData source archives in the public branch tip.

## Restricted PaCO2 source and derived distributions

- Source: a restricted local in-silico PaCO2 distribution used by private project workflows. The
  source is not redistributed; local paths may include `Data/in_silico_tcco2_db.dta` or
  `Data/In Silico TCCO2 Database.dta`.
- Release status: ownership, IRB/protocol, waiver, DUA/authorization, extract date, source system,
  unit of observation, repeated-patient handling, included fields, permissions, and retention have
  not been authoritatively resolved in this public repository. Start from
  [`docs/restricted_data_provenance.template.json`](../docs/restricted_data_provenance.template.json);
  every unresolved field remains `HUMAN REVIEW REQUIRED`.
- Derived-data rule: exact counts, binned distributions, and normalized weights derived from this
  source are restricted-derived. A normalized weight vector may reconstruct the exact source
  histogram even when its `count` column is omitted, so weight-only output is not automatically
  public-safe.
- Current-tree disposition: `Data/paco2_public_prior.csv`, exact prior bins, and count-bearing or
  reconstructable downstream tables are intentionally absent from the tracked branch tip and are
  not staged to Pages.
- Private regeneration requires explicit input and output paths, for example:

```bash
uv run python scripts/build_paco2_prior_bins.py \
  --input /approved/restricted/source/in_silico_tcco2_db.dta \
  --output /approved/private/workspace/paco2_prior_bins.csv --include-counts
```

  In-repository outputs are permitted only under `.pytest_tmp/` or `.tmp/`; otherwise the output
  must be an explicitly approved external private workspace.
- Machine-readable governance authority:
  [`docs/data_release_contract.json`](../docs/data_release_contract.json). It governs the current
  tracked tree, deployed Pages assets, and public branch/tag history. Independently retained
  clones, caches, and historical deployments outside repository-controlled refs are not asserted
  removed.
- Human-readable governance reference: see
  [`docs/DATA_GOVERNANCE.md`](../docs/DATA_GOVERNANCE.md).

The [future-setting ledger](../models/future_setting/source_ledger.csv) derives from the checksummed Figshare v2 source objects and cited original reports. It records each selected analysis unit, clinical membership, source variance, overlap ruling and corrections. [Decision notes and primary-source links](../models/future_setting/README.md) describe the overlay and the unresolved overall fit.

## Approved public prediction summaries — November 17, 2026

The investigator explicitly approved publishing the four-setting summary lookup on GitHub Pages. `models/pages/conditional-release.json` records the export provenance and `docs/data_release_contract.json` pins the approved bytes. The underlying population is the original TriNetX cohort over its full observation period, with equal patient weight split across eligible draws on the first testing day independently within each setting. The export contains quantiles, inclusive threshold probabilities and numerical brackets, not the exact prior, records or full curves. Those remain on the mini. This authorization covers the summary file and destination; it does not change access terms for the underlying data.

## Approved pooled reflex ABG summary

The December 9, 2026 v1 pooled release reported four outcomes from Table 1 and referred both display tails. The v2 summary uses the same seven inclusive on-grid intervals and the same empirical draws. The corrected manuscript partitions each draw by direct call or ABG result and reports all six outcomes, total referrals and potential ABGs averted. The release record identifies the source revision and exact public bytes. [Pooled policy provenance](../models/pages/pooled-reflex-abg-release.json)

## Rounded policy histogram source

The four histograms use the same patient-weighted populations and rounded-display frequencies as the first December 12 release. The selective strategies now require the arterial-positive error portion in the low tail and the arterial-negative error portion in the high tail. The exporter checks the earlier and active manuscript packets, both integration orders, all 83 bins per population and the reported precision of Tables 1 and S4. Exact masses, saved draws and private verification records stay on the mini. [Exporter](../scripts/manuscript/export_policy_histograms.py) · [Histogram release record](../models/pages/reflex-abg-histograms-release.json) · [Release contract](../docs/data_release_contract.json)
