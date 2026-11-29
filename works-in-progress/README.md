# Historical manuscript review packet

These are the approved historical Word copies and exhibits. Original Research and its supplement lead current coauthor review in the private workspace. The Short Report is a standalone alternative. The private drafts incorporate the approved wording changes and the Eq. 4.12 endpoint confidence intervals. [Current handoff](../docs/MANUSCRIPT_OUTPUTS.md#next-steps-for-manuscript-review)

## Archived reading copies and comparisons

| Draft | Clean reading copy | Changes |
| --- | --- | --- |
| Original Research | [Read the full paper](original-research.docx) | [Compare with the preceding full paper](original-research-review.docx) |
| Short Report | [Read the standalone report](letter.docx) | [Compare with the preceding Short Report](letter-review.docx) · [Compare with December 30](letter-december-comparison.docx) |
| Supplement to Original Research | [Read the supplement](supplement.docx) | [Compare with the preceding supplement](supplement-review.docx) |

Bold text marks additions and strikethrough marks deletions in the comparison copies. The immediate comparisons use the November 25 packet reviewed in the November 27 audit; the cumulative Short Report comparison retains the December 30 baseline. The clean manuscripts use double-spaced body text and references, including Table 2 in Original Research. The Short Report includes two figures. Figure 1 shows PaCO₂ predictions across settings, and Figure 2 compares referral policies in All settings. The supplement accompanies the full paper only. The private December originals retain their Word comments and Zotero fields.

The November 27 repairs clarify the billing-defined population, separate endpoint confidence bounds from individual prediction, identify the historical agreement source set, and correct citation and pagination issues. A fresh private saved-draw replay authenticated the displayed-reading policies: all eight joint-mass arrays were byte-identical to the archived arrays, and every policy estimate, cutoff, numerical hold and contrast matched. Reported results and figure bytes are unchanged. [Maintenance and verification](../docs/MANUSCRIPT_OUTPUTS.md#november-27-audit-repairs)

**Earlier drafts.** [December 24 BWL](december-2025/2025-12-24-BWL-letter.docx) · [December 30 DAB](december-2025/2025-12-30-letter.docx) · [Preceding GitHub letter](https://github.com/reblocke/tcco2-accuracy/blob/c35d1b0ee2d7fc958b0ab47b5ce91c5a9cd5a4b3/works-in-progress/letter.docx)

The private manuscript archive preserves the intermediate drafts and their redlines, including the supplement that introduced the 75-row agreement audit.

## Evidence and questions for review

| Read in this order | Question |
| --- | --- |
| [Arterial distribution](arterial-distribution.png) · [Cohort and prediction tables](cohort-and-prediction.md) | Who underwent ABG testing, and how common was hypercapnia before a TcCO₂ reading? |
| [Four-setting prediction figure](paired-prediction.png) · [24 example predictions](cohort-and-prediction.md#given-observed-tcco) | Given TcCO₂, what simultaneous PaCO₂ values are plausible? What are the probabilities of ≥45 and ≥52 mmHg? |
| [Agreement limits and endpoint audit](agreement.md) · [Study appraisal](study-appraisal.csv) · [Source ledger](../models/future_setting/source_ledger.csv) | How much can a paired difference vary in a new setting? How much uncertainty surrounds the estimated agreement limits? |
| [Threshold probabilities and credible bands](classification-figure.png) | Given this exact TcCO₂ reading, how likely is simultaneous PaCO₂ to be ≥45 or ≥52 mmHg? The bands describe uncertainty in each probability. |
| [Classification at each observed reading](classification-by-reading.png) · [Side by side with December](classification-comparison.png) | If TcCO₂ ≥45 counts as positive, what would a paired ABG show? Each bar represents 100 occasions **with that reading**. The December original grouped occasions by arterial CO₂. |
| [Population-wide classification and continuous 40–50 strategy](classification.md) | Across eligible occasions, what are the sensitivity and specificity of the single cutoff, and how many referrals does the continuous 40–50 rule generate per 100 eligible occasions? |
| **Whole-number device policies** · [All settings](referral-all.png) · [Critical Care Billing](referral-icu.png) · [ED/noncritical inpatient](referral-ed_inp.png) · [Ambulatory](referral-pft.png) · [Efficiency](referral-efficiency.png) · [Referral tables](referral-tables.md) | Per 100 eligible occasions, how many does the model refer for an ABG and how many does it classify directly? Each percentage policy allows at most the stated chance of error at each display it classifies. Compare with fixed 40–50 mmHg. |
| [Sensitivity analyses](manuscript-aggregate-tables.md) · [Encounter selection](encounter-selection.md) · [Prespecified contrasts for the post hoc analyses](manuscript-contrasts.json) | How do the arterial record definition, population, agreement fit, and four ambulatory studies influence the results? |
| [Questions for the biostatistician](reviewer-questions.md) · [Endpoint calculation](overall-envelope.R) | Which questions did the statistical review address about patient weighting, transport, endpoint uncertainty and referral denominators? |

Critical Care Billing identifies eligible inpatient encounters with a critical-care billing indicator. ICU bed location was unavailable. The matched agreement evidence comes from ICU studies.

The independent statistical review is complete. The archived agreement exhibit and replay use Eq. 4.13. The private packet uses Eq. 4.12 for current endpoint inference. External validation was outside the project's scope. Actual ABG use and punctures were unmeasured. [December source inventory](source-revisions.json) · [Manuscript maintenance and Word import](../docs/MANUSCRIPT_OUTPUTS.md#importing-a-newer-word-revision)
