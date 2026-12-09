# Proposed release for a pooled reflex ABG comparison

**Awaiting release review.** The research page currently links the reviewed policy exhibits. The proposed selector would compare how many ABG referrals each strategy could avert and how often it would miss a PaCO₂ ≥45 mmHg or make a false-positive call. The population would be **All settings**. [Current analysis specification](../ANALYSIS_SPEC.md#modeled-implications-for-arterial-sampling) · [Earlier public exhibits](../works-in-progress/README.md)

## Proposed asset

Request one JSON summary in a proposed `pooled_reflex_abg_v1` schema. The manuscript crosswalk identifies `referral.json` → `all.policies` as the source for the pooled Table 1 rows. Its seven strategies cover ABG-for-all, equal wrong-call caps of 1%, 5%, 10% and 15%, and the fixed inclusive 40–50 and 35–55 mmHg referral intervals. Each proposed record would contain two kinds of information. [Manuscript exhibit crosswalk](../manuscript/README.md)

- A strategy identifier and the approved inclusive runs of whole-number TcCO₂ displays giving a negative or positive call. The policy strip would refer all remaining displays, including held or unclassified values and both off-grid tails. ABG-for-all has no direct-call region.
- ABG referrals, ABGs potentially averted relative to testing everyone, missed arterial positives and false-positive calls, each per 100 eligible, patient-weighted testing occasions with a usable TcCO₂. Use each outcome's reported median and pointwise 95% credible limits at the approved precision, preserving any unavailable limits.

The proposed repository destination is `models/pages/pooled-reflex-abg.json`, staged at `web/assets/data/pooled-reflex-abg.json` for the research page. The candidate would contain only the display regions and rounded summaries needed for this comparison. Patient records, weights, joint bin masses, draws and full curves stay private. Current permissions cover named review exhibits and prediction assets. [Release contract](data_release_contract.json) · [Governance](DATA_GOVERNANCE.md)

## Wording and release decision

**Proposed wording for readers**

> These strategies use a whole-number device display. The model integrates over the readings that round to that display. Each strategy assumes a usable TcCO₂ and a timely, definitive ABG whenever it calls for referral. Outcomes are modeled per 100 eligible testing occasions. Actual ABG use, arterial punctures, calibration and clinical impact were unmeasured.

Before staging, the custodian and investigator would review the exact candidate bytes in the approved private workspace. Record the producing source revision and approved result identity, schema version, complete-file SHA-256, repository and Pages destinations, disclosure wording and authorization in the release record. Verify the seven strategies and four outcomes against the current manuscript source, including both fixed boundaries, off-grid referral and the all-referral reference. The receipt, allowlist and tests would bind the authorized bytes to those destinations. Until that decision, the reviewed exhibits remain the public source for the policy comparison. [Analysis and governance requirements](DATA_GOVERNANCE.md)
