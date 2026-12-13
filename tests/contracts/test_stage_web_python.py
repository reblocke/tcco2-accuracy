from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from scripts.stage_web_python import stage_web_python

ROOT = Path(__file__).resolve().parents[2]


def test_stage_web_python_enforces_public_data_allowlist_and_clears_stale_priors(
    tmp_path: Path,
) -> None:
    web_dir = tmp_path / "web"
    data_dir = web_dir / "assets" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("paco2_public_prior.csv", "paco2_prior_bins.csv"):
        (data_dir / filename).write_text("group,paco2_bin,count\nall,40,1\n")

    manifest = stage_web_python(ROOT, web_dir=web_dir)
    release_contract = json.loads((ROOT / "docs" / "data_release_contract.json").read_text())
    expected_data = {
        relative.removeprefix("web/") for relative in release_contract["pages_data_allowlist"]
    }

    assert set(manifest["data"]) == expected_data
    assert not (web_dir / "assets" / "data" / "paco2_public_prior.csv").exists()
    assert (web_dir / "assets" / "data" / "main.npz").read_bytes() == (
        ROOT / "models/pages" / "main.npz"
    ).read_bytes()
    assert not (web_dir / "assets" / "data" / "paco2_prior_bins.csv").exists()

    policy = release_contract["pooled_reflex_abg"]
    name = "pooled-reflex-abg.json"
    staged = (web_dir / "assets/data" / name).read_bytes()
    assert staged == (ROOT / policy["source"]).read_bytes()
    assert hashlib.sha256(staged).hexdigest() == policy["sha256"]
    assert (web_dir / "index.html").read_bytes() == (web_dir / "research.html").read_bytes()
    for page, expected in [("index.html", policy["sha256"]), ("calculator.html", None)]:
        hashes = re.search(r'id="lookup-hashes">(.*?)</script>', (web_dir / page).read_text())
        assert hashes and json.loads(hashes[1]).get(name) == expected


@pytest.fixture
def checkout(tmp_path):
    repo = tmp_path / "checkout"
    repo.mkdir()
    (repo / "src").symlink_to(ROOT / "src", target_is_directory=True)
    (repo / "docs").mkdir()
    (repo / "web").mkdir()
    shutil.copy(ROOT / "web/index.html", repo / "web")
    shutil.copy(ROOT / "web/calculator.html", repo / "web")
    shutil.copy(ROOT / "web/pyodide_worker.js", repo / "web")
    (repo / "web/assets/js").mkdir(parents=True)
    shutil.copy(ROOT / "web/assets/js/app.js", repo / "web/assets/js")
    contract = json.loads((ROOT / "docs/data_release_contract.json").read_bytes())
    # Candidate fixtures can change the pooled bytes. Start without a histogram tied to them.
    if hist := contract.pop("reflex_abg_histograms", None):
        contract["pages_data_allowlist"].remove(hist["staged"])
    (repo / "docs/data_release_contract.json").write_text(json.dumps(contract))
    shutil.copytree(ROOT / "models/pages", repo / "models/pages")
    return repo


def test_stage_rejects_substituted_lookup_even_with_valid_schema(checkout):
    repo = checkout
    file = repo / "models/pages/synthetic-lookup.json"
    doc = json.loads(file.read_text())
    doc["groups"]["all"]["rows"][25]["interval"] = [None] * 3
    doc["groups"]["all"]["rows"][25]["report"]["quantiles"] = [None] * 3
    file.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="whole-file"):
        stage_web_python(repo)
    assert not (repo / "web/assets/data/synthetic-lookup.json").exists()


def test_pinned_private_chart_at_summary_path_never_reaches_pages(checkout):
    contract_file = checkout / "docs/data_release_contract.json"
    contract = json.loads(contract_file.read_text())
    private = json.dumps(
        {
            "version": "conditional_lookup_private_chart_v1",
            "source": "trinetx",
            "target": "all",
            "support": [42.0, 47.0],
            "prior": [0.25, 0.75],
        }
    ).encode()
    (checkout / contract["conditional_lookup_public_source"]).write_bytes(private)
    contract["approved_conditional_lookup_sha256"] = hashlib.sha256(private).hexdigest()
    contract["pages_data_allowlist"].append("web/assets/data/conditional-lookup.json")
    contract_file.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="summary lookup version"):
        stage_web_python(checkout)
    assert not (checkout / "web/assets/data/conditional-lookup.json").exists()


@pytest.mark.parametrize(
    "defect",
    [
        "changed_bytes",
        "source",
        "staged",
        "receipt",
        "receipt_identity",
        "disclosure",
        "missing_disclosure",
    ],
)
def test_policy_staging_rejects_unapproved_bytes_paths_or_receipt(checkout, tmp_path, defect):
    contract_path = checkout / "docs/data_release_contract.json"
    contract = json.loads(contract_path.read_text())
    policy = contract["pooled_reflex_abg"]
    source = checkout / policy["source"]
    receipt_file = checkout / policy["receipt"]
    receipt = json.loads(receipt_file.read_text())
    if defect == "changed_bytes":
        source.write_bytes(source.read_bytes() + b" ")
    elif defect == "source":
        source.rename(source.with_suffix(".backup"))
        policy["source"] = source.with_suffix(".backup").relative_to(checkout).as_posix()
    elif defect == "staged":
        contract["pages_data_allowlist"].remove(policy["staged"])
        policy["staged"] = "web/assets/data/other.json"
        contract["pages_data_allowlist"].append(policy["staged"])
    elif defect == "receipt":
        receipt["sha256"] = "0" * 64
    elif defect == "receipt_identity":
        receipt["source_revision"] = "f" * 40
    elif defect == "disclosure":
        page = checkout / "web/index.html"
        page.write_text(page.read_text().replace(receipt["disclosure"], "A different statement."))
    elif defect == "missing_disclosure":
        page = checkout / "web/index.html"
        page.write_text(page.read_text().replace('id="policy-disclosure"', 'id="other-note"'))
    if defect in {"receipt", "receipt_identity"}:
        receipt_file.write_text(json.dumps(receipt))
        if defect != "receipt_identity":
            policy["receipt_sha256"] = hashlib.sha256(receipt_file.read_bytes()).hexdigest()
    contract_path.write_text(json.dumps(contract))
    published = tmp_path / "review-site"
    with pytest.raises(ValueError, match="(?i)(policy|pooled|disclosure)"):
        stage_web_python(checkout, web_dir=published)
    assert not (published / "assets/data/pooled-reflex-abg.json").exists()
    assert not (published / "assets/data/other.json").exists()


@pytest.mark.parametrize(
    ("field", "replacement", "allowed"),
    [
        ("extra_data", [1, 3], False),
        ("negative", list(range(20, 101)), False),
        ("positive", [True, 100], False),
        ("negative", [20.0, 33], False),
        ("positive", [44, 101], False),
        ("negative", [40, 30], False),
        ("misses", ["0.01"] * 40, False),
        ("misses", ["0.11", "0.123", "0.20"], False),
        ("misses", ["99.0", "100.0", "100.01"], False),
        ("misses", ["2.10", "1.00", "2.30"], False),
        ("misses", ["0.00", None, "1.00"], False),
        ("misses", [None, "1.0", "1.30"], True),
        ("misses", ["0.90", "1.00", None], True),
    ],
)
def test_pooled_policy_nested_fields_remain_aggregate_after_repinning(
    checkout, tmp_path, field, replacement, allowed
):
    contract_file = checkout / "docs/data_release_contract.json"
    contract = json.loads(contract_file.read_bytes())
    release = contract["pooled_reflex_abg"]
    source = checkout / release["source"]
    receipt_file = checkout / release["receipt"]
    receipt = json.loads(receipt_file.read_bytes())
    document = json.loads(source.read_bytes())
    row = document["policies"][1]
    target = row["outcomes"] if field == "misses" else row
    target[field] = replacement
    content = json.dumps(document).encode()
    source.write_bytes(content)
    release["sha256"] = receipt["sha256"] = hashlib.sha256(content).hexdigest()
    receipt["bytes"] = len(content)
    receipt_file.write_text(json.dumps(receipt))
    release["receipt_sha256"] = hashlib.sha256(receipt_file.read_bytes()).hexdigest()
    contract_file.write_text(json.dumps(contract))
    site = tmp_path / "review-site"
    destination = site / "assets/data/pooled-reflex-abg.json"
    if allowed:
        stage_web_python(checkout, web_dir=site)
        assert destination.read_bytes() == content
    else:
        with pytest.raises(ValueError, match="(?i)pooled policy"):
            stage_web_python(checkout, web_dir=site)
        assert not destination.exists()


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "bytes",
        "receipt",
        "pooled_hash",
        "excess_precision",
        "extra_field",
        "wrong_denom",
        "omitted_error",
        "unneeded_error",
        "missing_low_tail_error",
        "missing_high_tail_error",
        "wrong_tail_class",
        "cutoffs",
    ],
)
def test_histogram_staging_requires_reviewed_masked_integer_bins(checkout, tmp_path, defect):
    contract_file = checkout / "docs/data_release_contract.json"
    contract = json.loads(contract_file.read_bytes())
    pooled = contract["pooled_reflex_abg"]
    rows = json.loads((checkout / pooled["source"]).read_bytes())["policies"]
    name = "reflex-abg-histograms.json"
    release = {
        "version": "reflex_abg_histograms_v2",
        "source": "models/pages/" + name,
        "staged": "web/assets/data/" + name,
        "receipt": "models/pages/reflex-abg-histograms-release.json",
    }
    # Invented, nearly uniform bars and zero errors. The public pooled rows supply valid ranges.
    groups = {}
    for key in ("all", "icu", "ed_inp", "pft"):
        group = {"total": [160, *([120] * 82)]}
        for field, side in (("missed", "negative"), ("falsePositive", "positive")):
            group[field] = [
                0 if any(r[side] and r[side][0] <= t <= r[side][1] for r in rows) else None
                for t in range(19, 102)
            ]
        if key != "all":
            group["policies"] = json.loads(json.dumps(rows))
        groups[key] = group
    doc = {
        "version": release["version"],
        "pooled_policy_sha256": pooled["sha256"],
        "groups": groups,
    }
    for g in groups.values():
        g["missed"][0] = 1
        g["falsePositive"][-1] = 2
    group = groups["pft"]
    if defect == "pooled_hash":
        doc["pooled_policy_sha256"] = "0" * 64
    elif defect == "excess_precision":
        group["total"][1] = 120.01
    elif defect == "extra_field":
        group["unrounded"] = group["total"]
    elif defect == "wrong_denom":
        group["total"] = [20] * 83
    elif defect == "omitted_error":
        group["missed"][1] = None
    elif defect == "unneeded_error":
        group["missed"][81] = 0
    elif defect == "missing_low_tail_error":
        group["missed"][0] = None
    elif defect == "missing_high_tail_error":
        group["falsePositive"][-1] = None
    elif defect == "wrong_tail_class":
        group["falsePositive"][0] = 0
    elif defect == "cutoffs":
        group["policies"][0]["negative"] = [20, 21]
    content = json.dumps(doc).encode()
    digest = hashlib.sha256(content).hexdigest()
    (checkout / release["source"]).write_bytes(content + (b" " if defect == "bytes" else b""))
    receipt = json.loads((checkout / pooled["receipt"]).read_bytes())
    receipt.update(
        version=release["version"],
        repository_path=release["source"],
        staged_path=release["staged"],
        sha256=digest,
        bytes=len(content),
    )
    receipt_bytes = json.dumps(receipt).encode()
    (checkout / release["receipt"]).write_bytes(receipt_bytes)
    release.update(sha256=digest, receipt_sha256=hashlib.sha256(receipt_bytes).hexdigest())
    if defect == "receipt":
        release["receipt_sha256"] = "0" * 64
    contract["reflex_abg_histograms"] = release
    if release["staged"] not in contract["pages_data_allowlist"]:
        contract["pages_data_allowlist"].append(release["staged"])
    contract_file.write_text(json.dumps(contract))
    site = tmp_path / "site"
    if defect:
        with pytest.raises(ValueError, match="(?i)(histogram|policy)"):
            stage_web_python(checkout, web_dir=site)
        assert not (site / "assets/data" / name).exists()
    else:
        stage_web_python(checkout, web_dir=site)
        assert (site / "assets/data" / name).read_bytes() == content
        assert digest in (site / "index.html").read_text()
        assert digest not in (site / "calculator.html").read_text()
