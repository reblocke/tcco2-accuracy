# Release of the pooled reflex ABG comparison

**Historical v1 release, approved December 9, 2026.** The [current policy specification](../ANALYSIS_SPEC.md#modeled-implications-for-arterial-sampling) records the subsequent change to off-grid calls.

This release provides the seven All settings policy rows for the research companion. Each policy classifies a whole-number TcCO₂ display or refers it for an ABG. The comparison estimates how often each strategy would refer for an ABG, miss a PaCO₂ ≥45 mmHg or make a false-positive call. The display histograms and subgroup policy rows were released separately on December 12, 2026. [v1 histogram receipt](https://github.com/reblocke/tcco2-accuracy/blob/bf967c699684308a51547b9736964ca5d6cc2606/models/pages/reflex-abg-histograms-release.json) · [v1 pooled receipt](https://github.com/reblocke/tcco2-accuracy/blob/bf967c699684308a51547b9736964ca5d6cc2606/models/pages/pooled-reflex-abg-release.json) · [Current app guide](WEB_APP.md#reflex-abg-strategies)

## Approved asset

The `pooled_reflex_abg_v1` file draws on the seven pooled Table 1 rows in `referral.json` under `all.policies`. The strategies are ABG for all, four equal wrong-call caps (1%, 5%, 10% and 15%) and the fixed inclusive 40–50 and 35–55 mmHg referral windows. Each record contains the following fields. [v1 manuscript exhibit crosswalk](https://github.com/reblocke/tcco2-accuracy/blob/bf967c699684308a51547b9736964ca5d6cc2606/manuscript/README.md)

- A strategy identifier and the inclusive runs of whole-number TcCO₂ displays giving a negative or positive call. Each policy refers all remaining displays, including holds and both off-grid tails. ABG for all refers every display.
- ABG referrals, ABGs potentially averted relative to testing everyone, missed arterial positives and false-positive calls, each per 100 eligible, patient-weighted testing occasions with a usable TcCO₂. Each outcome retains its reported median, pointwise 95% credible limits and reporting precision.

The repository published v1 at `models/pages/pooled-reflex-abg.json` and Pages staged it at `web/assets/data/pooled-reflex-abg.json`. The research page checked its SHA-256 before showing the selector. Patient records, weights, joint bin masses, draws and full curves stay private. [Archived v1 asset](https://github.com/reblocke/tcco2-accuracy/blob/bf967c699684308a51547b9736964ca5d6cc2606/models/pages/pooled-reflex-abg.json) · [Release contract](data_release_contract.json) · [Governance](DATA_GOVERNANCE.md)

## Reader disclosure

> These strategies use a whole-number device display. The model integrates over the readings that round to that display. Each strategy assumes a usable TcCO₂ and a timely, definitive ABG whenever it calls for referral. Outcomes are modeled per 100 eligible testing occasions. Actual ABG use, arterial punctures, calibration and clinical impact were unmeasured.

The private review compared the candidate with both the structured and rendered forms of Table 1 at the reported precision. It checked all 81 on-grid displays, holds and both off-grid regions for each strategy. The release covers the exact file, its disclosed Pages presentation and screenshots of the comparison in the draft PR. [v1 release record](https://github.com/reblocke/tcco2-accuracy/blob/bf967c699684308a51547b9736964ca5d6cc2606/models/pages/pooled-reflex-abg-release.json)
