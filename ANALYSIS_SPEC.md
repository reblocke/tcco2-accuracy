# TcCO₂ manuscript analysis

## Simultaneous arterial prediction

For an observed TcCO₂, estimate the median simultaneous PaCO₂, its central 95% prediction interval, and the probabilities of PaCO₂ ≥45 and ≥52 mmHg. The target population comprises historically ABG-tested patients selected for possible hypercapnia. The unit is an eligible, patient-weighted testing occasion.

Use archived encounter membership and source-recorded arterial LOINCs 2019-8 and 32771-8 with convertible pressure units and finite values strictly between 2 and 250 mmHg. Within a target, each eligible patient contributes total weight one across eligible arterial result records on the first testing calendar day. A result record can share a specimen with another record. The data do not establish intraday order. Index All settings independently. Patients can appear in more than one setting-specific population. [Cohort and selection evidence](works-in-progress/encounter-selection.md)

| Target arterial distribution | Agreement evidence used |
| --- | --- |
| All settings | Overall adjudicated studies |
| Critical Care Billing | Intensive care studies |
| ED/noncritical inpatient | Acute respiratory failure studies |
| Ambulatory | Lung function studies |

Billing defines the critical-care population. The ambulatory model borrows four lung-function study units. Both mappings require transport assumptions. The source ledger records direction, repeated-measure adjustments, analysis units, overlap and source decisions. [Agreement model](docs/FUTURE_SETTING.md) · [Source ledger](models/future_setting/README.md)

Write the signed difference as D = PaCO₂ − TcCO₂. At an exact reading t, weight each arterial support value a by its empirical mass times the posterior predictive density of D at a − t. Average the likelihood across agreement draws before normalizing on the full arterial support. Report each integer reading from 20 to 100 mmHg. The predictive interval describes an individual arterial value. Pointwise credible bands describe uncertainty in its threshold probability, with each draw weighted by the evidence for that reading. Show the probability line at each qualified reading and shade only where both band endpoints pass. Display rounding follows the saved numerical brackets. [Precision and qualification](docs/CONDITIONAL_REPORTING.md)

Figure 1 uses the Bayesian agreement models fitted to the adjudicated Conway studies and each setting’s fixed TriNetX arterial distribution. At a given TcCO₂, the upper panel shows the median and central 95% posterior predictive interval for simultaneous PaCO₂. The horizontal lines at 45 and 52 mmHg match the probability curves below. Lower shading shows pointwise 95% credible intervals for those probabilities.

## Modeled implications for arterial sampling

Round the device reading to its nearest integer using floor(T + 0.5). Integrate the signed-difference distribution over each one-mmHg display bin, retaining the mass below 20 and above 100 mmHg. For the percentage policies, choose consecutive negative- and positive-call regions within 20–100 mmHg using numerical bounds on the estimated arterial risk. An unresolved display interrupts the qualifying region. The interval between the two call regions defines the referral band.

Compare seven strategies on the same posterior draws. ABG for all refers every eligible testing occasion. Four strategies use 1%, 5%, 10% or 15% wrong-call targets to select their bands within the evaluated grid. Two use fixed inclusive bands of 40–50 and 35–55 mmHg. Freeze each band across draws. For every selective strategy, obtain an ABG inside the band, call lower usable displays negative and higher displays positive. This includes both tails, even when no interior display on that side qualifies. The percentage target was evaluated only from 20 through 100 mmHg.

Report six outcomes per 100 patient-weighted testing occasions with a usable TcCO₂. Four classify from TcCO₂ alone (true negative, false negative, true positive, false positive). Two refer for an ABG (arterial PaCO₂ <45 or ≥45 mmHg). Within each draw the six outcomes sum to 100. The four direct-call outcomes give ABGs potentially averted relative to testing everyone. Summarize each outcome, referrals and ABGs averted by its posterior median and pointwise 95% credible interval. Figure 2 connects the pooled equal-tolerance policies to the ABG-for-all reference and gives each fixed rule a separate marker. The key gives the inclusive referral band for each policy. [Policy methods](docs/REFERRAL_POLICY.md)

Two pooled contrasts tighten one cap from 10% to 5% while holding the opposite cap at 5%. Sum the newly referred bins on the same draws at both integration orders. The negative-call contrast counts misses avoided. The positive-call contrast counts false positives avoided. Report the paired ABGs per error avoided and label the ratio of posterior means separately. Retain explicit undefined and unbounded cases. The policies assume a timely definitive ABG for referred occasions. Predictive calibration, actual ABG use and clinical impact remain unmeasured. [Referral specification](docs/REFERRAL_POLICY.md)

## Retained evidence

Figure 1 reports conditional prediction. Figure 2 and Table 1 report policy consequences. Tables S1–S4 document the cohort, agreement model, transport checks and setting-specific policies. The historical 75-row agreement calculation uses Tipton–Shuster Eq. 4.12 on the direct variance scale. Its approximate endpoint confidence intervals and the hierarchical new-pair prediction interval answer different questions. [Exhibit crosswalk](manuscript/README.md) · [Reproduction](REPRODUCE.md) · [Earlier analyses](archive/README.md)
