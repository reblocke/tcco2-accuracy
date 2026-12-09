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

Round the device reading to its nearest integer using floor(T + 0.5). At each display, integrate the signed-difference distribution over the corresponding one-mmHg bin and retain both overflow cells. A negative call requires the numerical upper bound on P(PaCO₂ ≥45) to meet the negative-call cap. A positive call requires the numerical lower bound on that probability to reach one minus the positive-call cap. Extend calls consecutively inward from each end of the grid. Refer held, off-grid and other unclassified displays for an ABG.

Compare seven strategies on the same posterior draws. The reference obtains an ABG for everyone. Four rules allow at most 1%, 5%, 10% or 15% modeled risk of a wrong call at each display classified negative or positive. Two fixed rules trigger an ABG when the displayed TcCO₂ lies in 40–50 or 35–55 mmHg, inclusive. Freeze each strategy’s cutoffs across draws. Under the wider fixed rule, on-grid displays of 20–34 call negative and 56–100 call positive.

For each setting, report posterior medians and pointwise 95% credible intervals for ABG referrals, ABGs potentially averted relative to testing everyone, missed arterial positives and false-positive calls per 100 eligible occasions with a usable TcCO₂. Figure 2 shows the pooled exploratory comparison. Its line connects successive equal-tolerance policies from the ABG-for-all reference. Each fixed rule has a separate marker. The policy key pairs each tolerance with the resulting inclusive interval for ABG confirmation. For example, a 1% tolerance triggers an ABG at 31–71 mmHg in All settings. [Reviewed cutoffs](works-in-progress/referral-tables.md#all-settings)

Two pooled contrasts tighten one cap from 10% to 5% while holding the opposite cap at 5%. Sum the newly referred bins on the same draws at both integration orders. The negative-call contrast counts misses avoided. The positive-call contrast counts false positives avoided. Report the paired ABGs per error avoided and label the ratio of posterior means separately. Retain explicit undefined and unbounded cases. The policies assume a timely definitive ABG for referred occasions. Predictive calibration, actual ABG use and clinical impact remain unmeasured. [Referral specification](docs/REFERRAL_POLICY.md)

## Retained evidence

Figure 1 reports conditional prediction. Figure 2 and Table 1 report policy consequences. Tables S1–S4 document the cohort, agreement model, transport checks and setting-specific policies. The historical 75-row agreement calculation uses Tipton–Shuster Eq. 4.12 on the direct variance scale. Its approximate endpoint confidence intervals and the hierarchical new-pair prediction interval answer different questions. [Exhibit crosswalk](manuscript/README.md) · [Reproduction](REPRODUCE.md) · [Earlier analyses](archive/README.md)
