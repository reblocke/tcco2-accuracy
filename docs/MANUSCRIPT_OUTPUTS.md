# Manuscript outputs

Build the current conditional-prediction and referral exhibits with `make manuscript`. The public fixture runs with `make manuscript-smoke`. The packet contains figures, tables, source rows, statistics for text and a provenance manifest. [Reproduction guide](../REPRODUCE.md) · [Exhibit crosswalk](../manuscript/README.md)

## Next steps for manuscript review

Original Research and its supplement lead coauthor review. The Short Report is a standalone alternative. Integrate the candidate exhibits into a working copy, reconcile text against its source statistics and proof the final Word document. The authors select the submission format and confirm authorship, affiliations, ethics and disclosures. Individual prediction coverage and threshold calibration in a contemporaneously paired external cohort, actual ABG use and patient impact remain unmeasured.

### Rebuilding the private coauthor copies

The November 28, 2026 packet preserves the previously circulated manuscripts, immediate Word parents, figures, change history and verifier. On the controlled host, read its current private pointer and check the saved packet:

```sh
packet=$(cat .tmp/manuscript-review/current-packet.txt)
uv run --locked --group manuscript python "$packet/checks/verify_packet.py" "$PWD"
```

Use the reviewed predecessor checkout and recipe to regenerate those Word copies. The published reading copies and current author-edited drafts have separate provenance. [Pinned Word instructions](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#rebuilding-the-private-coauthor-copies) · [Public review index](../works-in-progress/README.md)

## Historical reproduction index

The links below open the command, inputs, interpretation and checks at the revision where they applied. Use the current specification when preparing a new exhibit. [Historical dependencies](../archive/README.md) · [Current analysis](../ANALYSIS_SPEC.md)

- <a id="accuracy-and-classification-without-an-abg"></a>[Accuracy and classification without an ABG](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#accuracy-and-classification-without-an-abg)
- <a id="november-27-audit-repairs"></a>[November 27 audit repairs](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#november-27-audit-repairs)
- <a id="how-to-generate"></a>[How to generate](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#how-to-generate)
- <a id="current-status"></a>[Current status](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#current-status)
- <a id="current-tracked-manuscript-support-files"></a>[Current tracked manuscript-support files](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#current-tracked-manuscript-support-files)
- <a id="removed-from-the-current-tracked-tree"></a>[Removed from the current tracked tree](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#removed-from-the-current-tracked-tree)
- <a id="interval-definitions"></a>[Interval definitions](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#interval-definitions)
- <a id="november-2026-prediction-letter"></a>[November 2026 prediction letter](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#november-2026-prediction-letter)
- <a id="reproduce-the-amended-predictions-on-the-private-mini"></a>[Reproduce the amended predictions on the private mini](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#reproduce-the-amended-predictions-on-the-private-mini)
- <a id="threshold-risk-and-classification-given-an-exact-reading"></a>[Threshold risk and classification given an exact reading](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#threshold-risk-and-classification-given-an-exact-reading)
- <a id="approved-summary-export"></a>[Approved summary export](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#approved-summary-export)
- <a id="whole-mmhg-referral-policies-and-encounter-selection-replay"></a>[Whole-mmHg referral policies and encounter-selection replay](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#whole-mmhg-referral-policies-and-encounter-selection-replay)
- <a id="independent-referral-tolerance-candidates"></a>[Independent referral-tolerance candidates](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#independent-referral-tolerance-candidates)
- <a id="importing-a-newer-word-revision"></a>[Importing a newer Word revision](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#importing-a-newer-word-revision)
- <a id="endpoint-uncertainty-review-packet"></a>[Endpoint uncertainty review packet](https://github.com/reblocke/tcco2-accuracy/blob/d491fbdff24d21d4eb13daa3501bc0fa18b8ae14/docs/MANUSCRIPT_OUTPUTS.md#endpoint-uncertainty-review-packet)
