# Codex AGENTS

## Purpose
- This repository contains the TcCO2 to PaCO2 agreement meta-analysis, uncertainty simulation, static GitHub Pages app, validation artifacts, and manuscript support files.
- Keep it as a stabilized monorepo. Do not split app, analysis, data, or manuscript assets in this wave.
- The importable Python package is `tcco2_accuracy` under `src/`.

## Repo Map
- `analysis/run.py` builds the two manuscript analyses. `ANALYSIS_SPEC.md` defines their estimands and exhibits. `REPRODUCE.md` gives the empirical and synthetic commands. `archive/README.md` indexes historical readers and replays.
- `src/tcco2_accuracy/core/` - pure numerical/statistical code and input validation; no filesystem, web, artifact, or test dependencies.
- `src/tcco2_accuracy/reporting/` - reviewer/manuscript table, figure-data, and snippet builders.
- `src/tcco2_accuracy/workflows/` - workflow entry points and command-facing orchestration wrappers.
- `src/tcco2_accuracy/` - compatibility wrappers, file/data I/O, browser contract, and UI API.
- `tests/core/`, `tests/contracts/`, `tests/workflows/`, and `tests/e2e/` - purpose-specific QA/test code.
- `web/` - static GitHub Pages app; generated staged Python/data assets are created under `web/assets/` by `make stage-web`.
- `scripts/stage_web_python.py` - stages Python and data assets for the browser app.
- `Data/` - canonical public CSV/XLSX reference inputs and data provenance notes; restricted-derived
  PaCO2 priors are not public-tree assets.
- `artifacts/` - small derived outputs intended for review/manuscript workflows.
- `Code/` - Stata reference code; `Code/Legacy/` is read-only reference material.
- `llms.txt` and `web/llms.txt` - machine-readable repository and app indexes.
- `data_dictionary.md` and `data_dictionary.csv` - public/restricted input and artifact dictionary.
- `.agents/skills/` - focused local workflows for recurring agent tasks.

## Commands
- Manuscript smoke: `make manuscript-smoke`
- Empirical manuscript exhibits: `make manuscript CONFIG=/approved/private/config.json OUT=/approved/private/empty-directory`
- Install locked environment: `uv sync --locked`
- Stage browser assets: `make stage-web`
- Python tests: `make test`
- Browser E2E: `make e2e`
- Visual QA screenshots: `make visual-qa`
- Full local gate: `make verify`
- Serve static app: `make serve`
- Stage public-data agreement estimates for review: `uv run python scripts/rebuild_artifacts.py --profile public-agreement --input-study-table Data/conway_studies.csv --out .pytest_tmp/endpoint-review --seed 202401 --n-boot 1000 --bootstrap-mode cluster_plus_withinstudy`
- Rebuild full restricted outputs to scratch: `uv run python scripts/rebuild_artifacts.py --profile full --paco2-path PATH --out .pytest_tmp/full-artifacts`
- Build a restricted-derived prior only to an approved private destination:
  `uv run python scripts/build_paco2_prior_bins.py --input PATH --output /approved/private/path/paco2_prior_bins.csv`

## Authority
1. Conway Thorax 2019 paper, Figshare source record, and repository provenance docs.
2. `docs/SPEC.md`, `docs/VALIDATION.md`, `docs/CONWAY_DATA_SCHEMA.md`,
   `docs/DATA_GOVERNANCE.md`, and `docs/DECISIONS.md`.
3. Stata code in `Code/` as reference only; `Code/Legacy/` may contain bugs.
4. Existing Python code, tests, browser contract tests, and artifacts.

Use the paper/docs to identify discrepancies in the Stata reference. If a discrepancy affects the statistical model, accepted outputs, or scientific interpretation, resolve it through an explicit scientific decision before changing behavior. Record authorized divergences in `docs/DECISIONS.md` or an ADR.

## Working Rules
- An implementation request covers local edits, applicable safe verification, and fixing regressions caused by the change. Resolve material scientific, scope, data-access, cost, or publication decisions before dependent work.
- Keep changes small and directly tied to the request; do not make drive-by refactors.
- Do not modify `Code/Legacy/` unless the user explicitly asks for legacy Stata reference changes.
- Public manuscript review copies are limited to the named assets in `works-in-progress/` and `docs/data_release_contract.json`. Exact empirical weights and full posterior curves stay private.
- Do not add `Drafts/`, editable poster decks, Word lock files, third-party article PDFs, or publisher-formatted full text to the public branch.
- Current citable project outputs are abstracts only: CHEST 2025 `10.1016/j.chest.2025.07.3877` and ATS 2025 `10.1164/ajrccm.2025.211.Abstracts.A2683`.
- Do not add full manuscript Markdown until a submitted preprint, accepted author manuscript, or explicit public manuscript source is supplied.
- Do not commit patient-level or large raw extracts. Use small, de-identified fixtures under `tests/fixtures/`.
- Do not commit exact count-bearing or reconstructable restricted-derived PaCO2 outputs. Normalized
  weights can preserve an exact restricted distribution even without a count column. Write them
  only under `.pytest_tmp/`, `.tmp/`, or an explicitly approved external private workspace.
- Do not commit external RData source archives or mirrored publisher PDFs. Link DOI/Figshare records instead.
- Keep core math pure and isolate I/O in package I/O, workflow modules, or the browser contract.
- Do not edit generated `web/assets/py/` or `web/assets/data/` by hand; stage them from canonical sources.
- Python remains the single numerical source of truth. JavaScript may manage UI state, uploads, worker calls, and plotting, but must not reimplement the statistical model.
- Browser app changes must keep user-entered values client-side: no backend, telemetry, persistence, or PHI-bearing URLs unless explicitly approved.
- The browser defaults to the checksum-approved four-setting TriNetX summary lookup.
  Exact empirical priors and full curves remain private on the mini. Stage only the approved
  summary bytes; advanced prior uploads are processed client-side.
- Keep `pyproject.toml` and `uv.lock` authoritative for dependencies.
- Generated scratch outputs belong in `.pytest_tmp/` or `.tmp/` and should not be tracked.
- The repository `artifacts/` destination accepts only the promotion contract in
  `artifacts/STATUS.md`; custom study tables or bootstrap settings must use scratch output.
- Keep `README.md`, `llms.txt`, `web/llms.txt`, `CITATION.cff`, and the data dictionary internally consistent after repository-surface changes.
- Keep human documentation aligned with `docs/data_release_contract.json`; use
  `docs/restricted_data_provenance.template.json` before any restricted-data rebuild or release review.

## Task-specific workflows
Use only the route needed for the current task.
- For substantial code/contract verification, use `.agents/skills/code-change-verification/SKILL.md` when its workflow is needed.
- Updating docs after behavior/workflow changes: `.agents/skills/docs-sync/SKILL.md`.
- Static Pages/Pyodide/browser contract work: `.agents/skills/static-browser-pyodide-verification/SKILL.md`.
- Reviewing numerical/statistical behavior: `.agents/skills/scientific-validation/SKILL.md`.
- Reviewing clinical, privacy, public-copy, provenance, or app surfaces: use the matching focused skill in `.agents/skills/`.

## Testing rules
- Never write unit tests after you write code.
- Highly prefer E2E tests as the sole testing mechanism. Use them to verify complex features work. At the end of E2E tests, produce a verifiable and repeatable artifact.
- If you must test a system in isolation, first write down all the ways it could fail, then write the code.
- Retain an isolated test only when it catches a concrete, meaningful failure that E2E assertions miss. Exercising a code path without checking its result is not coverage of that result. Remove redundant smoke checks, implementation mirrors, and checks already subsumed by stronger tests.
- `make e2e` writes its result report and replayable browser traces under `.pytest_tmp/e2e/`; record that artifact location and the repeatable command in the verification report.

## Done Criteria
- Documentation-only changes need affected-reference checks and `git diff --check`; code, browser, numerical, and release checks below apply when their behavior or claims are affected.
- Relevant tests pass locally.
- `make stage-web` succeeds after browser-contract or package changes.
- Browser contract outputs match Python reference behavior for canonical cases.
- Validation targets and small artifacts are updated when behavior changes.
- Decisions, divergences, browser-runtime choices, and data provenance changes are documented.
- Public/restricted data boundaries remain aligned with `docs/DATA_GOVERNANCE.md` and `Data/PROVENANCE.md`.
- Contract checks reject prohibited tracked paths and exact or reconstructable restricted-derived
  schemas, while preserving the five canonical agreement-artifact hashes.
- `CITATION.cff` validates with CFF tooling after citation edits.
- Static hygiene checks find no placeholder ORCID, stale "no DOI" wording, generic LLM appendix, tracked drafts, tracked third-party PDFs, `.Rhistory`, `data.Rdata`, local `.dta`, or tracked generated `web/assets/py` and `web/assets/data`.
- The final report names changed files, verification commands, warnings, skips, and remaining risks.

The public calculator displays the approved summary lookup together with separate rounded fixed-grid drawing coordinates from `models/pages/prediction-plots.json`. The private source curves remain on the mini.
