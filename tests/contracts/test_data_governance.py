from __future__ import annotations

import csv
import fnmatch
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "docs" / "data_release_contract.json"
PROVENANCE_TEMPLATE_PATH = ROOT / "docs" / "restricted_data_provenance.template.json"
HISTORY_CHECK_PATH = ROOT / "scripts" / "check_public_history.py"
CONWAY_CSV = ROOT / "Data" / "conway_studies.csv"
CONWAY_XLSX = ROOT / "Data" / "conway_studies.xlsx"
HUMAN_REVIEW_REQUIRED = "HUMAN REVIEW REQUIRED"


_HISTORY_CHECK_SPEC = importlib.util.spec_from_file_location(
    "check_public_history",
    HISTORY_CHECK_PATH,
)
assert _HISTORY_CHECK_SPEC is not None
assert _HISTORY_CHECK_SPEC.loader is not None
_HISTORY_CHECK_MODULE = importlib.util.module_from_spec(_HISTORY_CHECK_SPEC)
sys.modules[_HISTORY_CHECK_SPEC.name] = _HISTORY_CHECK_MODULE
_HISTORY_CHECK_SPEC.loader.exec_module(_HISTORY_CHECK_MODULE)


def _contract() -> dict[str, Any]:
    return json.loads(CONTRACT_PATH.read_text())


def _tracked_existing_files() -> list[str]:
    return [
        relative for relative in _git("ls-files").stdout.splitlines() if (ROOT / relative).is_file()
    ]


def test_public_history_contract_includes_branch_remote_and_tag_refs() -> None:
    contract = _contract()

    assert contract["history"]["public_ref_prefixes"] == [
        "refs/heads/",
        "refs/remotes/origin/",
        "refs/tags/",
    ]


def test_prohibited_paths_are_not_in_the_current_tracked_tree() -> None:
    contract = _contract()
    tracked = _tracked_existing_files()
    hash_locked = {
        *contract["canonical_agreement_artifacts"],
        *contract["retained_frozen_aggregate_artifacts"],
    }
    violations = sorted(
        relative
        for relative in tracked
        if relative not in hash_locked
        if any(
            fnmatch.fnmatchcase(relative, pattern)
            for pattern in contract["prohibited_tracked_globs"]
        )
    )

    assert violations == []


@pytest.mark.parametrize(
    "relative",
    [
        "Data/paco2_public_prior.xlsx",
        "artifacts/manuscript_table1.xlsx",
        "artifacts/conditional_classification_t60.tsv",
        "tests/fixtures/paco2_distribution_summary.xlsx",
    ],
)
def test_known_restricted_output_stems_are_format_independent(relative: str) -> None:
    assert any(
        fnmatch.fnmatchcase(relative, pattern)
        for pattern in _contract()["prohibited_tracked_globs"]
    )


def test_private_output_paths_are_ignored() -> None:
    for relative in _contract()["ignored_private_paths"]:
        result = _git("check-ignore", "--no-index", "--", relative)
        assert result.returncode == 0, f"Private output path is not ignored: {relative}"


def test_prohibited_structured_schemas_are_absent_from_public_tracked_roots() -> None:
    contract = _contract()
    violations: list[str] = []
    for relative in _tracked_existing_files():
        path = ROOT / relative
        if path.suffix.lower() not in contract["structured_schema_extensions"]:
            continue
        violations.extend(_prohibited_schema_violations(relative, path, contract))

    assert violations == []


def test_uninspectable_legacy_xls_is_not_tracked() -> None:
    prohibited = set(_contract()["prohibited_tracked_extensions"])

    assert prohibited == {".xls"}
    assert [
        relative
        for relative in _tracked_existing_files()
        if (ROOT / relative).suffix.lower() in prohibited
    ] == []


def test_structured_schema_scanner_checks_tsv_and_every_xlsx_sheet(tmp_path: Path) -> None:
    contract = _contract()
    tsv_path = tmp_path / "renamed.tsv"
    tsv_path.write_text("subgroup\tcount\tpaco2_q500\nall\t42\t45\n")
    xlsx_path = tmp_path / "renamed.xlsx"
    with pd.ExcelWriter(xlsx_path) as writer:
        pd.DataFrame({"safe": [1]}).to_excel(writer, sheet_name="safe", index=False)
        pd.DataFrame({"group": ["all"], "count": [42], "paco2_q025": [30]}).to_excel(
            writer, sheet_name="restricted", index=False
        )

    assert _prohibited_schema_violations("Data/renamed.tsv", tsv_path, contract) == [
        "Data/renamed.tsv: table: paco2_subgroup_count_summary"
    ]
    assert _prohibited_schema_violations("artifacts/renamed.xlsx", xlsx_path, contract) == [
        "artifacts/renamed.xlsx: restricted: paco2_group_count_summary"
    ]


@pytest.mark.parametrize(
    ("header", "expected_rule"),
    [
        ("paco2_bin,count", "exact_paco2_bin_counts"),
        ("paco2_bin,weight", "reconstructable_prior_weights"),
        ("n_encounters,value", "restricted_encounter_denominator"),
    ],
)
def test_structured_schema_scanner_normalizes_utf8_bom(
    tmp_path: Path,
    header: str,
    expected_rule: str,
) -> None:
    path = tmp_path / "renamed.csv"
    path.write_bytes(b"\xef\xbb\xbf" + f"{header}\n1,1\n".encode())

    assert _prohibited_schema_violations("renamed.csv", path, _contract()) == [
        f"renamed.csv: table: {expected_rule}"
    ]


def test_group_count_schema_requires_paco2_context(tmp_path: Path) -> None:
    path = tmp_path / "benign.csv"
    path.write_text("group,count\ncontrol,42\n")

    assert _prohibited_schema_violations("benign.csv", path, _contract()) == []


def test_synthetic_fixture_exemption_is_path_and_rule_specific() -> None:
    contract = _contract()
    relative = "tests/fixtures/synthetic_paco2_prior.csv"
    path = ROOT / relative

    assert contract["synthetic_fixture_schema_exemptions"] == {
        relative: ["reconstructable_prior_weights"]
    }
    assert _prohibited_schema_violations(relative, path, contract) == []
    assert _prohibited_schema_violations("tests/fixtures/renamed_prior.csv", path, contract) == [
        "tests/fixtures/renamed_prior.csv: table: reconstructable_prior_weights"
    ]
    assert contract["synthetic_fixture_artifacts"] == {
        relative: "08fcfa76380157cb8f613d19559dea29289d71d70cd5e661893b7a6248419e46"
    }
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == contract["synthetic_fixture_artifacts"][relative]
    )


def test_paco2_group_count_markdown_signature_is_specific() -> None:
    patterns = [
        re.compile(pattern, flags=re.IGNORECASE | re.DOTALL)
        for pattern in _contract()["prohibited_text_patterns"]
    ]

    assert any(pattern.search("| Group | Count | PaCO2 q2.5 |") for pattern in patterns)
    assert not any(pattern.search("| Group | Count | Mean age |") for pattern in patterns)


def test_prohibited_exact_count_text_schemas_are_absent() -> None:
    contract = _contract()
    patterns = [
        re.compile(pattern, flags=re.IGNORECASE | re.DOTALL)
        for pattern in contract["prohibited_text_patterns"]
    ]
    violations: list[str] = []
    for relative in _tracked_existing_files():
        path = ROOT / relative
        if path.suffix.lower() not in contract["prohibited_text_extensions"]:
            continue
        text = path.read_text()
        for pattern in patterns:
            if pattern.search(text):
                violations.append(f"{relative}: {pattern.pattern}")

    assert violations == []


def test_public_branch_and_tag_history_satisfies_release_contract() -> None:
    result = subprocess.run(
        [sys.executable, str(HISTORY_CHECK_PATH), "--repo", str(ROOT)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_public_history_scans_deleted_ancestor_and_tag_only_blobs(tmp_path: Path) -> None:
    repo = tmp_path / "history-repo"
    repo.mkdir()
    _git_in_repo(repo, "init", "-q", "--initial-branch", "main")
    _git_in_repo(repo, "config", "user.email", "test@example.invalid")
    _git_in_repo(repo, "config", "user.name", "Release Contract Test")

    safe = repo / "README.md"
    safe.write_text("safe\n")
    _git_in_repo(repo, "add", "README.md")
    _git_in_repo(repo, "commit", "-qm", "Initial safe commit")

    restricted = repo / "Data" / "paco2_public_prior.csv"
    restricted.parent.mkdir()
    restricted.write_text("paco2_bin,weight\n40,1\n")
    _git_in_repo(repo, "add", "Data/paco2_public_prior.csv")
    _git_in_repo(repo, "commit", "-qm", "Add historical restricted fixture")
    _git_in_repo(repo, "tag", "ancestor-with-restricted-blob")
    restricted.unlink()
    _git_in_repo(repo, "add", "-u")
    _git_in_repo(repo, "commit", "-qm", "Delete historical restricted fixture")

    _git_in_repo(repo, "switch", "-qc", "tag-only")
    tag_only = repo / "artifacts" / "inference_demo.md"
    tag_only.parent.mkdir()
    tag_only.write_text("Subgroup priors: all (n=12)\n")
    _git_in_repo(repo, "add", "artifacts/inference_demo.md")
    _git_in_repo(repo, "commit", "-qm", "Add tag-only restricted output")
    _git_in_repo(repo, "tag", "tag-only-restricted-output")
    _git_in_repo(repo, "switch", "-q", "main")
    _git_in_repo(repo, "branch", "-D", "tag-only")

    violations = _HISTORY_CHECK_MODULE.public_history_violations(repo, _contract())

    paths = {violation.relative_path for violation in violations}
    assert "Data/paco2_public_prior.csv" in paths
    assert "artifacts/inference_demo.md" in paths


@pytest.mark.parametrize(
    ("version", "with_curves", "can_promote"),
    [
        ("conditional_lookup_v2", False, True),
        ("conditional_lookup_private_chart_v1", True, False),
        ("conditional_lookup_v2", True, False),
    ],
)
def test_private_lookup_in_ancestor_requires_exact_release_path_and_hash(
    tmp_path, version, with_curves, can_promote
):
    repo = tmp_path / "lookup-history"
    repo.mkdir()
    _git_in_repo(repo, "init", "-q", "--initial-branch", "main")
    _git_in_repo(repo, "config", "user.email", "test@example.invalid")
    _git_in_repo(repo, "config", "user.name", "Release Contract Test")
    canonical = "models/pages/conditional-lookup.json"
    renamed = "archived-review.backup"
    from tcco2_accuracy.workflows.conditional_lookup import GROUPS, READINGS, lookup_document

    document = lookup_document("trinetx")
    document["version"] = version
    for target in GROUPS:
        document["groups"][target] = dict(
            prior_interval=[40, 50],
            posterior="a" * 64,
            rows=[dict(interval=None, variance=None, tails=[None, None]) for _ in READINGS],
        )
    if with_curves:
        document["groups"]["all"].update(support=[40, 50], prior=[0.5, 0.5])
    content = json.dumps(document).encode()
    (repo / canonical).parent.mkdir(parents=True)
    for relative in [canonical, renamed]:
        (repo / relative).write_bytes(content)
    _git_in_repo(repo, "add", ".")
    _git_in_repo(repo, "commit", "-qm", "Illustrative private lookup and renamed copy")
    _git_in_repo(repo, "rm", "-q", canonical, renamed)
    _git_in_repo(repo, "commit", "-qm", "Remove both copies")

    contract = _contract()

    def violations():
        return {
            v.relative_path for v in _HISTORY_CHECK_MODULE.public_history_violations(repo, contract)
        }

    assert violations() == {canonical, renamed}
    if "web/assets/data/conditional-lookup.json" not in contract["pages_data_allowlist"]:
        contract["pages_data_allowlist"].append("web/assets/data/conditional-lookup.json")
    contract["approved_conditional_lookup_sha256"] = "0" * 64
    assert violations() == {canonical, renamed}
    contract["approved_conditional_lookup_sha256"] = hashlib.sha256(content).hexdigest()
    assert violations() == ({renamed} if can_promote else {canonical, renamed})
    contract["pages_data_allowlist"].remove("web/assets/data/conditional-lookup.json")
    assert violations() == {canonical, renamed}


def test_public_policy_requires_approved_source_and_bytes_in_current_tree_and_history(tmp_path):
    contract = _contract()
    policy = contract["pooled_reflex_abg"]
    approved = (ROOT / policy["source"]).read_bytes()
    changed = json.loads(approved)
    changed["policies"][0]["outcomes"]["misses"][1] = "4.27"
    altered = json.dumps(changed).encode()
    check = _HISTORY_CHECK_MODULE.public_export_rule
    assert check(policy["source"], approved, contract) is None
    assert check(policy["receipt"], (ROOT / policy["receipt"]).read_bytes(), contract) is None

    rejected = {
        policy["source"]: b"unrelated contents",
        policy["receipt"]: b"unreviewed replacement receipt",
        "renamed-policy.backup": approved,
        "reformatted-policy": altered,
        "unlabeled-row.backup": json.dumps(changed["policies"][0]).encode(),
        policy["staged"]: approved,  # Generated Pages assets are never tracked.
    }
    for path, data in rejected.items():
        assert check(path, data, contract) == "unapproved_pooled_reflex_abg"

    _git_in_repo(tmp_path, "init", "-q", "--initial-branch", "main")
    _git_in_repo(tmp_path, "config", "user.email", "test@example.invalid")
    _git_in_repo(tmp_path, "config", "user.name", "Release Contract Test")
    for path, data in rejected.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    _git_in_repo(tmp_path, "add", ".")
    _git_in_repo(tmp_path, "commit", "-qm", "Stage unsafe policy copies in temporary fixture")
    _git_in_repo(tmp_path, "rm", "-qr", ".")
    _git_in_repo(tmp_path, "commit", "-qm", "Remove the files")
    actual = _HISTORY_CHECK_MODULE.public_history_violations(tmp_path, contract)
    assert {v.relative_path for v in actual if v.rule_id == "unapproved_pooled_reflex_abg"} == set(
        rejected
    )


def test_superseded_policy_bytes_are_limited_to_their_historical_paths():
    contract = _contract()
    source = "models/pages/pooled-reflex-abg.json"
    old = b'{"version":"pooled_reflex_abg_v1","policies":[]}'
    contract["history"]["superseded_policy_sha256"] = {source: [hashlib.sha256(old).hexdigest()]}
    assert (
        _HISTORY_CHECK_MODULE.public_export_rule(source, old, contract)
        == "unapproved_pooled_reflex_abg"
    )
    assert _HISTORY_CHECK_MODULE._blob_rule_ids(source, old, contract) == []
    for path, content in (("renamed.json", old), (source, old + b" ")):
        assert "unapproved_pooled_reflex_abg" in _HISTORY_CHECK_MODULE._blob_rule_ids(
            path, content, contract
        )


def test_histogram_exports_are_checked_in_the_tree_and_after_deletion(tmp_path):
    contract = _contract()
    contract.pop("reflex_abg_histograms", None)
    wrapped = {"version": "reflex_abg_histograms_v1", "groups": {"all": {}}}
    invented = {"total": [120], "missed": [None], "falsePositive": [3]}
    paths = {
        "models/pages/reflex-abg-histograms.json": b"unapproved",
        "models/pages/reflex-abg-histograms-release.json": b"unreviewed",
        "web/assets/data/reflex-abg-histograms.json": b"generated",
        "outside.json": json.dumps(wrapped).encode(),
        "new-wrapper.json": json.dumps({**wrapped, "version": "reflex_abg_histograms_v2"}).encode(),
        "rename.backup": json.dumps([invented]).encode(),
    }
    expected = dict.fromkeys(paths, "unapproved_reflex_abg_histograms")
    verification = {
        "status": "private_candidate_pending_release_review",
        "exporter_sha256": "1" * 64,
        "packet_manifest_sha256": "2" * 64,
        "rounded_registry_sha256": "3" * 64,
        "pooled_policy_sha256": "4" * 64,
        "groups": {
            "all": {
                "draws_per_order": 8,
                "max_quadrature_difference_per_100": 0.001,
                "independently_rounded_bin_sum_per_100": 100.01,
            },
        },
    }
    for name, record in (
        ("models/pages/verification.json", verification),
        ("archived-notes.backup", {"records": [verification]}),
    ):
        paths[name] = json.dumps(record).encode()
        expected[name] = "private_reflex_abg_histogram_verification"
    # A filename, pending status, or ordinary verification fields do not identify this export.
    paths["checks/verification.json"] = json.dumps(
        {
            "status": verification["status"],
            "packet_manifest_sha256": "2" * 64,
            "groups": {"all": {"draws_per_order": 8}},
        }
    ).encode()
    _git_in_repo(tmp_path, "init", "-q", "--initial-branch", "main")
    _git_in_repo(tmp_path, "config", "user.email", "test@example.invalid")
    _git_in_repo(tmp_path, "config", "user.name", "Release Contract Test")
    for path, content in paths.items():
        dest = tmp_path / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    _git_in_repo(tmp_path, "add", ".")
    _git_in_repo(tmp_path, "commit", "-qm", "Invented histogram copies")
    current = {
        path: rule
        for path in _git_in_repo(tmp_path, "ls-files").stdout.splitlines()
        if (
            rule := _HISTORY_CHECK_MODULE.public_export_rule(
                path, (tmp_path / path).read_bytes(), contract
            )
        )
    }
    _git_in_repo(tmp_path, "rm", "-qr", ".")
    _git_in_repo(tmp_path, "commit", "-qm", "Remove copies")
    actual = _HISTORY_CHECK_MODULE.public_history_violations(tmp_path, contract)
    assert (set(current.items()), {(v.relative_path, v.rule_id) for v in actual}) == (
        set(expected.items()),
        set(expected.items()),
    )


def test_detached_checkout_scans_candidate_ancestry_without_unrelated_scratch_refs(tmp_path):
    repo = tmp_path
    _git_in_repo(repo, "init", "-q", "--initial-branch", "main")
    _git_in_repo(repo, "config", "user.email", "test@example.invalid")
    _git_in_repo(repo, "config", "user.name", "Release Contract Test")
    _git_in_repo(repo, "commit", "-qm", "Public base", "--allow-empty")
    _git_in_repo(repo, "switch", "-q", "--detach")
    path = "candidate-review.json"
    (repo / path).write_text(
        json.dumps(dict(version="conditional_lookup_v2", source="trinetx", groups={}))
    )
    _git_in_repo(repo, "add", path)
    _git_in_repo(repo, "commit", "-qm", "Illustrative lookup on candidate ancestry")
    _git_in_repo(repo, "rm", "-q", path)
    _git_in_repo(repo, "commit", "-qm", "Remove lookup before review")
    _git_in_repo(repo, "update-ref", "refs/scratch/candidate", "HEAD")

    contract = _contract()
    violations = _HISTORY_CHECK_MODULE.public_history_violations(repo, contract)
    assert [(v.relative_path, v.rule_id) for v in violations] == [
        (path, "unapproved_conditional_lookup")
    ]
    _git_in_repo(repo, "switch", "-q", "main")
    assert _HISTORY_CHECK_MODULE.public_history_violations(repo, contract) == []


def test_current_tracked_files_respect_export_approval():
    contract = _contract()
    assert [
        (name, rule)
        for name in _tracked_existing_files()
        if (
            rule := _HISTORY_CHECK_MODULE.public_export_rule(
                name, (ROOT / name).read_bytes(), contract
            )
        )
    ] == []


def test_renamed_manuscript_exports_are_detected_before_and_after_deletion(tmp_path):
    # Invented values only. A filename or a user-edited source label is not approval.
    repo = tmp_path
    _git_in_repo(repo, "init", "-q", "--initial-branch", "main")
    _git_in_repo(repo, "config", "user.email", "test@example.invalid")
    _git_in_repo(repo, "config", "user.name", "Release Contract Test")
    (repo / "manuscript").mkdir()
    grid = "manuscript/grid.backup"
    policies = "manuscript/results"
    statistics = "manuscript/summary.json"
    safe = "manuscript/description.json"
    (repo / grid).write_text(
        '\ufeff"p_ge45_cri_high",setting,tc_mmhg,p_ge45_cri_low,source_kind\n'
        "0.75,invented,46,0.25,synthetic\n"
    )
    point = dict(
        cuts=[30, 60], places={}, referral=[20] * 3, efficiency=[80] * 3, FN=[1] * 3, FP=[2] * 3
    )
    (repo / policies).write_text(
        json.dumps(
            {
                "nested": [
                    {
                        "all": {
                            "policies": {"5%": point},
                            "curve": [],
                            "comparisons": [],
                            "source_kind": "empirical",
                        }
                    }
                ]
            }
        )
    )
    (repo / statistics).write_text(
        json.dumps(
            {
                "simultaneous_paco2_at_tc47": [],
                "pooled_equal_5_percent": point,
                "paired_pooled_changes": [],
                "source_kind": "synthetic",
            }
        )
    )
    (repo / safe).write_text(json.dumps({"description": list(point), "setting": "invented"}))
    workbook = repo / "manuscript/predictions.xlsx"
    with pd.ExcelWriter(workbook) as writer:
        pd.DataFrame({"label": ["invented"]}).to_excel(writer, sheet_name="cover", index=False)
        pd.read_csv(repo / grid).to_excel(writer, sheet_name="readings", index=False)
    disguised = "manuscript/workbook.backup"
    (repo / disguised).write_bytes(workbook.read_bytes())
    manifest = "manuscript/run-receipt"
    (repo / manifest).write_text(
        json.dumps(
            dict(
                schema=1,
                inputs={},
                exhibit_sources={},
                source_files={},
                lock_sha256="invented",
                outputs={},
                revision="invented",
            )
        )
    )
    (repo / "manuscript/ordinary-manifest.json").write_text(
        json.dumps({"inputs": {}, "outputs": {}})
    )
    panel_headers = [
        [
            "Population",
            "Policy",
            "On-grid TcCO₂ for ABG (mmHg, inclusive)",
            "Receives ABG",
            "ABGs potentially averted",
            "Missed PaCO₂ ≥45",
            "False-positive calls",
        ],
        [
            "Call tightened",
            "Extra ABGs per 100",
            "Errors avoided per 100",
            "Additional ABGs per error avoided (paired)",
            "Ratio of posterior means",
        ],
        [
            "Population",
            "Policy",
            "TcCO₂ for ABG (mmHg, inclusive)",
            "Receives ABG",
            "ABGs potentially averted",
            "Missed PaCO₂ ≥45",
            "False-positive calls",
            "True-negative calls",
            "True-positive calls",
            "ABG with PaCO₂ ≥45",
            "ABG with PaCO₂ <45",
        ],
    ]
    table = dict(
        title="Referral across settings and paired changes in pooled policies",
        sections=[dict(title="Invented", columns=h, rows=[["1"] * len(h)]) for h in panel_headers],
        notes="Invented",
        source_kind="synthetic",
    )
    bundle = "manuscript/packet-copy"
    single = "manuscript/single-table"
    (repo / bundle).write_text(
        json.dumps(
            {key: table for key in ("table-1", "table-s1", "table-s2", "table-s3", "table-s4")}
        )
    )
    (repo / single).write_text(json.dumps(table))
    panels = ["manuscript/isolated-panel.json", "manuscript/paired-changes.tsv"]
    (repo / panels[0]).write_text(json.dumps(table["sections"][0]))
    (repo / panels[1]).write_text(
        "\t".join(panel_headers[1]) + "\n" + "\t".join(["1"] * len(panel_headers[1]))
    )
    for i, header in enumerate(panel_headers):
        path = f"manuscript/panel-{i}.backup"
        panels.append(path)
        (repo / path).write_text(
            "\n".join(
                "| " + " | ".join(row) + " |"
                for row in (header, ["---"] * len(header), ["1"] * len(header))
            )
        )
    ordinary = "| Heading | Value |\n| --- | --- |\n| Example | 1 |\n"
    (repo / "manuscript/ordinary.md").write_text(
        "# Transport and population sensitivity\n\n## Example\n\n" + ordinary
    )
    standalone = "manuscript/supplement.copy"
    (repo / standalone).write_text(
        "# Transport and population sensitivity\n\n"
        "## Ordinary arterial code alone minus both primary codes, pooled differences\n\n"
        + ordinary
    )
    _git_in_repo(repo, "add", "manuscript")
    contract = _contract()
    expected = {
        grid: "private_manuscript_prediction",
        policies: "private_manuscript_referral",
        statistics: "private_manuscript_statistics",
        "manuscript/predictions.xlsx": "private_manuscript_prediction",
        disguised: "private_manuscript_prediction",
        manifest: "private_manuscript_manifest",
        **dict.fromkeys([bundle, single, standalone, *panels], "private_manuscript_table"),
    }
    assert {
        name: rule
        for name in _git_in_repo(repo, "ls-files").stdout.splitlines()
        if (
            rule := _HISTORY_CHECK_MODULE.public_export_rule(
                name, (repo / name).read_bytes(), contract
            )
        )
    } == expected
    # A fixture exemption belongs only to the reviewed bytes at the reviewed path.
    pinned = _contract()
    content = (repo / grid).read_bytes()
    pinned["synthetic_fixture_artifacts"][grid] = hashlib.sha256(content).hexdigest()
    pinned["synthetic_fixture_schema_exemptions"][grid] = [expected[grid]]
    check = _HISTORY_CHECK_MODULE.public_export_rule
    assert check(grid, content, pinned) is None
    payload = workbook.read_bytes()
    pinned["synthetic_fixture_artifacts"][disguised] = hashlib.sha256(payload).hexdigest()
    pinned["synthetic_fixture_schema_exemptions"][disguised] = [expected[disguised]]
    assert check(disguised, payload, pinned) is None
    assert check("unreviewed.backup", payload, pinned) == expected[disguised]
    assert (
        check("copy.csv", content, pinned) == check(grid, content + b"\n", pinned) == expected[grid]
    )
    _git_in_repo(repo, "commit", "-qm", "Invented manuscript exports")
    _git_in_repo(repo, "rm", "-q", *expected)
    _git_in_repo(repo, "commit", "-qm", "Retain only the description")
    assert {
        v.relative_path: v.rule_id
        for v in _HISTORY_CHECK_MODULE.public_history_violations(repo, contract)
    } == expected


def test_history_hash_allowlist_is_exact_path_and_content() -> None:
    contract = _contract()
    safe_path = "artifacts/manuscript_confusion_matrix.md"
    safe_content = (ROOT / safe_path).read_bytes()

    assert not any(
        rule.startswith("historical_path:")
        for rule in _HISTORY_CHECK_MODULE._blob_rule_ids(safe_path, safe_content, contract)
    )
    assert any(
        rule.startswith("historical_path:")
        for rule in _HISTORY_CHECK_MODULE._blob_rule_ids(
            safe_path,
            safe_content + b"\n",
            contract,
        )
    )


def test_canonical_agreement_artifacts_are_unchanged() -> None:
    for relative, expected_sha256 in _contract()["canonical_agreement_artifacts"].items():
        path = ROOT / relative
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha256


def test_retained_frozen_aggregates_are_hash_locked() -> None:
    contract = _contract()
    retained = contract["retained_frozen_aggregate_artifacts"]

    assert retained
    assert set(retained).isdisjoint(contract["canonical_agreement_artifacts"])
    for relative, expected_sha256 in retained.items():
        path = ROOT / relative
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha256


def test_restricted_data_provenance_template_is_complete_and_unresolved() -> None:
    template = json.loads(PROVENANCE_TEMPLATE_PATH.read_text())
    record = template["record"]

    assert template["status"] == HUMAN_REVIEW_REQUIRED
    assert {
        "dataset_name",
        "ownership",
        "irb_or_protocol",
        "consent_or_waiver",
        "dua_or_authorization",
        "extract",
        "unit_of_observation",
        "repeated_patients",
        "fields_included",
        "permissions",
        "retention",
    }.issubset(record)
    assert set(_leaf_values(record)) == {HUMAN_REVIEW_REQUIRED}


def test_conway_csv_and_xlsx_mirrors_are_semantically_equal() -> None:
    pd.testing.assert_frame_equal(
        pd.read_csv(CONWAY_CSV),
        pd.read_excel(CONWAY_XLSX),
        check_dtype=False,
        check_exact=False,
        rtol=0,
        atol=1e-12,
    )


def _leaf_values(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaf_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaf_values(item)
    else:
        yield value


def _prohibited_schema_violations(
    relative: str,
    path: Path,
    contract: dict[str, Any],
) -> list[str]:
    violations: list[str] = []
    exempt_rule_ids = set(contract["synthetic_fixture_schema_exemptions"].get(relative, []))
    for table_name, columns in _structured_column_sets(path):
        for rule in contract["prohibited_structured_schemas"]:
            if rule["id"] in exempt_rule_ids:
                continue
            if not any(relative.startswith(root) for root in rule["roots"]):
                continue
            required = {column.lower() for column in rule["required_columns"]}
            required_prefixes = {
                prefix.lower() for prefix in rule.get("required_column_prefixes", [])
            }
            prefixes_present = all(
                any(column.startswith(prefix) for column in columns) for prefix in required_prefixes
            )
            if required.issubset(columns) and prefixes_present:
                violations.append(f"{relative}: {table_name}: {rule['id']}")
    return violations


def _structured_column_sets(path: Path) -> list[tuple[str, set[str]]]:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(newline="", encoding="utf-8-sig") as handle:
            columns = {
                column.strip().lower()
                for column in next(csv.reader(handle, delimiter=delimiter), [])
            }
        return [("table", columns)]
    if suffix == ".xlsx":
        sheets = pd.read_excel(path, sheet_name=None, nrows=0)
        return [
            (str(sheet_name), {str(column).strip().lower() for column in frame.columns})
            for sheet_name, frame in sheets.items()
        ]
    raise AssertionError(f"Unsupported structured schema extension in contract: {suffix}")


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def _git_in_repo(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=True,
    )


def test_public_manuscript_text_requires_the_reviewed_bytes(tmp_path):
    import shutil
    import subprocess
    import sys

    shutil.copytree(ROOT / "works-in-progress", tmp_path / "works-in-progress")
    (tmp_path / "docs").mkdir()
    shutil.copy(CONTRACT_PATH, tmp_path / "docs")
    target = "works-in-progress/cohort-and-prediction.md"
    (tmp_path / "scripts/manuscript").mkdir(parents=True)
    script = tmp_path / "scripts/manuscript/check_package.py"
    shutil.copy(ROOT / "scripts/manuscript/check_package.py", script)
    # Synthetic proxy for an inadvertent export at an otherwise approved text path.
    altered = b"| paco2_bin | weight | posterior_mass |\n|---|---|---|\n| 40 | 1 | 1 |\n"
    (tmp_path / target).write_bytes(altered)
    check = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert check.returncode != 0 and target in check.stderr
    assert "unreviewed_manuscript_asset" in _HISTORY_CHECK_MODULE._blob_rule_ids(
        target, altered, _contract()
    )
