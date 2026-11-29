# Methods and reproducibility checks

Current endpoint confidence intervals use Eq. 4.12. The Eq. 4.13 calculation below records the earlier 75-row replay. Validating individual prediction coverage and calibration requires contemporaneous paired observations. Measuring changes in ABG use requires an impact study. [Project scope](../docs/DECISIONS.md#manuscript-scope-and-endpoint-inference-november-27-2026)

The primary estimand is simultaneous arterial CO₂ given a transcutaneous reading in a patient like those undergoing arterial blood gas testing. The forward classification analysis estimates policy outcomes across eligible testing occasions. [Original Research](original-research.docx) · [Supplement](supplement.docx) · [Short Report](letter.docx)

| Question | Evidence |
| --- | --- |
| Does a patient with total weight one, split over eligible results on the first testing day, represent the intended occasion? Evaluate independent All construction, overlapping setting memberships, the encounter selection window and the eligibility definition for Critical Care Billing. | Specimen linkage and within-day ordering are unavailable. Compare date windows, eligible and first-day counts, and threshold estimates before and after restricting to ordinary arterial results. [Cohort characteristics](cohort-and-prediction.md) · [Arterial record definitions and counts](manuscript-aggregate-tables.md#reference-measurement-and-population) |
| Does each selected agreement summary inform a single-occasion paired difference? Review the 75 overall units from 73 publications, 35 baseline Maniscalco pairs, disjoint cohorts, repeated observations and studies with incompletely described averaging, calibration or pairing. | [Source appraisal](study-appraisal.csv) · [Adjudicated units and original reports](../models/future_setting/README.md) |
| Can one signed disagreement distribution within setting be transported across arterial values and populations? Consider Ruiz’s arterial-level subgroup findings, reference-based grouping, sparse extremes, device failures, and mixed-age and inpatient contributions. | Examine the 48 combinations, changing one input at a time, and the differences of differences relative to All. [Crossed population and fit tables](manuscript-aggregate-tables.md#arterial-population-and-agreement-fit) |
| How much do the four ambulatory source studies and the log-variance prior influence the predictions? Review the omission of each study, particularly Maniscalco, the four-study half-normal scale of 0.4, and the precision of the resulting estimates. | [Post hoc contrasts recorded before computation](manuscript-contrasts.json) · [Ambulatory estimates, ranges and sampler diagnostics](manuscript-aggregate-tables.md#four-unit-ambulatory-evidence) |
| How did the historical Eq. 4.13 replay calculate the envelope on the same 75 rows? | Supplementary Table 2 and [replay script](overall-envelope.R). The three contributions are 0.0883, 0.1516 and 0.0996 mmHg². Their sum gives SE 0.5827 mmHg. With 74 degrees of freedom, 0.5827 × 1.9925 = 1.161 mmHg per side. The two confidence intervals describe uncertainty in the estimated agreement endpoints. |
| Are the forward strategy denominators, paired differences and uncertainty appropriate? Recalculate referrals and residual errors per 100 eligible weighted occasions, performance conditional on classification without an ABG, and whole-strategy performance assuming a timely ABG from 40 to 50 inclusive. | [Classification and credible intervals](classification.md) · [Within-draw strategy differences](manuscript-aggregate-tables.md#modeled-strategy-differences) |
| How do the pointwise credible bands and classification bars condition on the observed reading? | Each draw’s weight is proportional to the density of that reading under the draw and the fixed arterial distribution. The bars use all occasions with that exact reading as their denominator and count 45 mmHg as a positive call. [Risk curves](classification-figure.png) · [Classification bars](classification-by-reading.png) · [Band calculation](../scripts/manuscript/inverse_figure.py) |
| Are inversion and numerical qualification adequate for the reporting precision? Check the signed arterial-minus-transcutaneous likelihood, posterior averaging before normalization, discrete quantiles, equality at both cutoffs, chain-aware MCSE and separate quadrature error. | [Reporting rule](../src/tcco2_accuracy/core/conditional_reporting.py) · [Four-setting predictions](paired-prediction.png). All 324 assigned combinations reproduced on the mini. Clinical coverage, clinical threshold calibration and accuracy of longitudinal change require individual paired observations. |

Coauthors will review authorship, ethics and disclosures, and decide which article type to pursue. AI-assisted drafting and programming have been recorded. The authors must substantively review and take responsibility for the work and assess the journal’s rules on generated submissions before submission. [Journal requirements](https://journals.sagepub.com/author-instructions/RSP) · [Sage AI policy](https://www.sagepub.com/journals/publication-ethics-policies/artificial-intelligence-policy)

## Displayed readings and cohort reconstruction

1. For each displayed mmHg, integrate the signed disagreement CDF across both half-unit boundaries. Check the posterior-integrated ratio, the high-precision exact-reading control, chain-batch error, numerical holds and longest consecutive call regions. Could the rounding correction or an isolated risk reversal change a named cutoff?
2. Check the denominator for potential classification without ABG. Each eligible testing occasion has a usable contemporaneous sensor reading. Both out-of-grid tails go to ABG. How should the paper describe failed readings and arterial samples requested for pH or oxygenation?
3. Compare risks at the boundary and across each definitive region with residual errors per 100. Separately verify the least-referring policies restricted by whole-strategy FNR and FPR. Are the conditional denominators, undefined rates and within-draw comparisons reported correctly?
4. Audit the before- and after-screen keys for six indications in three settings. Which differences reflect selection order, which reflect upstream definitions, and which remain unresolved because the May 2025 producer is unidentified? Compare the independent first-day populations on the same agreement fit at 47 mmHg.
5. Reconcile the four policy panels and the efficiency steps with the tables. The bars sum to 100 with both overflow cells. The figure uses posterior means and the operating table uses posterior medians with pointwise intervals. Assess the cap as a model-based decision preference and the need for validation on both sides of the referral band.

## Numerical reporting audit

Each entry counts whole-mmHg TcCO₂ readings eligible for display out of 81 (20–100). Each cell gives the earlier count followed by the count under the current precision amendment. These checks concern uncertainty in the numerical calculation.

| Population | Both interval endpoints | Probability ≥45 | Probability ≥52 |
| --- | --- | --- | --- |
| All settings | 69 → 81 | 81 → 81 | 81 → 81 |
| Critical Care Billing | 48 → 81 | 81 → 81 | 81 → 81 |
| ED / inpatient | 62 → 81 | 81 → 81 | 81 → 81 |
| Ambulatory | 51 → 81 | 81 → 81 | 76 → 81 |

[Earlier example table with editorial markup](https://github.com/reblocke/tcco2-accuracy/blob/4903a7fc381b2f42094889e018d497c5157509c1/works-in-progress/cohort-and-prediction.md)
