"""End-to-end acceptance of independent display-call tolerances.

Failure modes fixed before implementation: swapped caps; averaged draw risks
instead of joint masses; reselected cutoffs within draws; opposite-side calls
changing; off-grid mass classified; numerical holds bridged; empty call rates
reported as zero; percentile ratios scaled by 100 or replaced by ratios of
means; zero-benefit draws dropped; stale inputs accepted; partial success
published; or manuscript fields, previous repairs and unrelated parts lost.

The analytic fixture has 81 equally weighted grid bins and two overflow bins.
Five newly referred negative bins have error probability .06 on 3/4 of draws
and .14 on 1/4. Thus their median ABG/FN ratio is 1/.06, while the ratio of
expected counts is 1/.08. These expectations do not use the new selector.
"""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/manuscript/referral_independent.py"
DOCUMENTS = ROOT / "scripts/manuscript/referral_independent_documents.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def invoke(*args, ok=True):
    run = subprocess.run(
        [sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True
    )
    assert (run.returncode == 0) == ok, run.stdout + run.stderr
    return run


def synthetic_cache(folder, monkeypatch, *, perturb_coarse=True, shared_shift=False):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/manuscript"))
    import referral_analysis
    import referral_report

    cache, reference = folder / "cache", folder / "reference"
    cache.mkdir()
    reference.mkdir()
    q = np.repeat([0.005, 0.03, 0.08, 0.4, 0.92, 0.97, 0.995], [10, 5, 5, 31, 10, 10, 10])
    q[20] = 0.125  # The 15% cap adds display 40 to the negative region.
    entries = {}
    for group in referral_report.GROUPS:
        risk = np.broadcast_to(q, (4, 32, 81)).copy()
        shift = np.tile(np.r_[np.full(24, -0.02), np.full(8, 0.06)], (4, 1))
        risk[..., 15:20] += shift[..., None]
        risk[..., 51:61] -= shift[..., None]
        risk[..., 40] += 5 * shift
        if group == "pft":
            risk[..., 15:20] = 0  # Qualified numerical hold can move an error-free band.
        joint = np.zeros((4, 32, 2, 83))
        joint[..., 0, 1:-1] = (1 - risk) * (0.98 / 81)
        joint[..., 1, 1:-1] = risk * (0.98 / 81)
        joint[..., :, [0, -1]] = 0.005
        center = joint.mean(axis=(0, 1))[:, 1:-1]
        point = center[1] / center.sum(axis=0)
        lower, upper = point.copy(), point.copy()
        upper[5] = 0.008  # The first five negative displays qualify before the rest.
        if group == "icu":
            upper[2] = 0.015
            lower[-2] = 0.985
        if group == "ed_inp":
            lower[:] = 0
            upper[:] = 1
        if group == "pft":
            upper[15:20] = 0.08
            lower[-1] = 0.98
        sources = {}
        for order in (32, 64):
            path = cache / f"{group}-32-{order}.npy"
            masses = joint.copy()
            if group == "all" and order == 32 and perturb_coarse:
                # One tail draw changes the mean benefit but none of the printed percentiles.
                masses[0, -1, 0, 16:21] = 0.10 * 0.98 / 81
                masses[0, -1, 1, 16:21] = 0.90 * 0.98 / 81
            if group == "all" and order == 32 and shared_shift:
                # Move the same 0.4 per 100 from a negative call to overflow for every policy.
                masses[..., 0, 1] -= 0.004
                masses[..., 0, 0] += 0.004
            np.save(path, masses)
            receipt = {
                "inputs": {
                    **referral_analysis.numerical_sources(),
                    "per_chain": 32,
                    "order": order,
                    "theta": "synthetic",
                    "prior": "synthetic",
                    "manifest": "synthetic",
                    "selection": "synthetic four-chain fixture",
                },
                "output": digest(path),
            }
            (cache / f"{group}-32-{order}.json").write_text(json.dumps(receipt))
            sources[str(order)] = receipt
        certificate = cache / f"{group}-bin-certificate.npz"
        np.savez(
            certificate,
            q=point,
            lower=lower,
            upper=upper,
            quadrature=np.zeros(81),
            per_chain=32,
        )
        entries[group] = {
            "output": digest(certificate),
            "sources": sources,
            "precision_code": digest(ROOT / "scripts/manuscript/referral_precision.py"),
        }
    (cache / "bin-certificates.json").write_text(json.dumps(entries))
    referral_report.report(cache, reference)
    return cache, reference


def test_complete_independent_policy_and_manuscript_workflow(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    cache, reference = synthetic_cache(tmp_path, monkeypatch, shared_shift=True)
    output, manuscripts = tmp_path / "output", tmp_path / "manuscripts"
    for path in (output, manuscripts):
        path.mkdir()
    assert "receipt" in invoke(SCRIPT, cache, reference, output, ok=False).stderr
    assert not any(output.iterdir())
    invoke(SCRIPT, cache, reference, output, "--synthetic")
    manifest_path = output / "manifest.json"
    synthetic_receipt = manifest_path.read_bytes()
    manifest = json.loads(synthetic_receipt)
    assert manifest["source_kind"] == "synthetic"
    assert manifest["counts"] == {"policies": 36, "equal": 12, "asymmetric": 24, "comparisons": 72}
    assert all(manifest["checks"].values())
    assert any("negative-5_positive-5 referral" in w for w in manifest["warnings"])
    assert not manifest["absolute_quadrature"]["ed_inp"]["differences"]
    for name, expected in manifest["outputs"].items():
        assert digest(output / name) == expected
    all_results = json.loads((output / "all-independent.json").read_text())
    rows = {(r["negative_cap"], r["positive_cap"]): r for r in all_results["policies"]}
    assert rows[0.05, 0.1]["cuts"] == [34, 71]
    assert rows[0.1, 0.05]["cuts"] == [39, 81]
    comparisons = [
        c
        for c in all_results["comparisons"]
        if c["direction"] == "negative" and (c["loose_cap"], c["strict_cap"]) == (0.1, 0.05)
    ]
    assert len(comparisons) == 3
    for c in comparisons:
        assert c["extra_referrals_per_100"]["median_cri"] == pytest.approx([500 * 0.98 / 81] * 3)
        assert c["abgs_per_error_avoided"]["median_cri"][1] == pytest.approx(1 / 0.06)
        assert c["abgs_per_error_avoided"]["ratio_of_expected_counts"]["value"] == pytest.approx(
            1 / 0.08
        )
        coarse = c["quadrature"]["coarse_ratio"]
        assert coarse["median_cri"] == pytest.approx(c["abgs_per_error_avoided"]["median_cri"])
        assert coarse["ratio_of_expected_counts"]["value"] == pytest.approx(
            1 / (0.08 + (0.90 - 0.14) / 128)
        )
        assert not c["quadrature"]["printed_summaries_match"]
        assert any(
            f"negative 0.1 to 0.05 held {c['held_cap']}" in warning
            for warning in all_results["warnings"]
        )
    held = json.loads((output / "icu-independent.json").read_text())
    strict = next(r for r in held["policies"] if r["negative_cap"] == r["positive_cap"] == 0.01)
    assert strict["cuts"] == [21, 100]
    assert strict["numerical_holds"] == {"negative": [22], "positive": [99]}
    empty = json.loads((output / "ed_inp-independent.json").read_text())
    assert all(r["median_cri"]["negative_wrong"] is None for r in empty["policies"])
    assert all(c["abgs_per_error_avoided"]["status"] == "undefined" for c in empty["comparisons"])
    pft = json.loads((output / "pft-independent.json").read_text())
    assert any(c["abgs_per_error_avoided"]["status"] == "unbounded" for c in pft["comparisons"])
    tables = (output / "independent-referral-tables.md").read_text()
    assert "posterior means" in tables and "95% credible" in tables
    assert "Not applicable" in tables and "Unbounded" in tables

    assert "Synthetic fixture" in tables
    parents = ROOT / "works-in-progress"
    assert "synthetic" in invoke(DOCUMENTS, parents, output, manuscripts, ok=False).stderr.lower()
    manifest["source_kind"] = "empirical"
    manifest_path.write_text(json.dumps(manifest))
    assert "reviewed" in invoke(DOCUMENTS, parents, output, manuscripts, ok=False).stderr
    assert not any(manuscripts.iterdir())
    manifest_path.write_bytes(synthetic_receipt)
    artifact = ROOT / ".pytest_tmp/referral-independent/synthetic-acceptance"
    artifact.mkdir(parents=True, exist_ok=True)
    shutil.copytree(output, artifact / "results", dirs_exist_ok=True)
    (artifact / "reproduce.txt").write_text(
        "uv run --locked --group manuscript pytest -q tests/workflows/test_referral_independent.py\n"
    )


def test_reviewed_empirical_manuscripts(tmp_path, monkeypatch):
    """A synthetic fixture cannot certify reproducibility of the reviewed Word handoff."""
    source = os.environ.get("TCCO2_REVIEWED_REFERRAL_RESULTS")
    if not source:
        pytest.skip("Requires the private reviewed referral results")
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import referral_independent_documents
    from docx import Document

    parents, results = ROOT / "works-in-progress", Path(source)
    manuscripts, replay = tmp_path / "manuscripts", tmp_path / "replay"
    manuscripts.mkdir()
    replay.mkdir()
    invoke(DOCUMENTS, parents, results, manuscripts)
    with patch("time.time", return_value=946684800):
        referral_independent_documents.run(parents, results, replay)
    receipt = json.loads((manuscripts / "manifest.json").read_text())
    assert receipt["checks"]["verified_result_inputs"]
    for stem in ("letter", "original-research", "supplement"):
        before, after = parents / f"{stem}.docx", manuscripts / f"{stem}.docx"
        doc = Document(after)
        text = "\n".join(p.text for p in doc.paragraphs)
        assert "from 41–60 to 39–60 mmHg" in text
        if stem == "supplement":
            cells = [c.text for table in doc.tables for row in table.rows for c in row.cells]
            assert "5.0 (0.9–21.8)" in cells and "5.01 (0.91–21.82)" not in cells
        else:
            assert "at 39–60 under equal 5% tolerances" in text
        with ZipFile(before) as old, ZipFile(after) as new:
            for name in old.namelist():
                if name not in {"word/document.xml", "word/_rels/document.xml.rels"}:
                    assert old.read(name) == new.read(name), name
        for name in (f"{stem}.docx", f"{stem}-review.docx"):
            assert (replay / name).read_bytes() == (manuscripts / name).read_bytes()
    # Relabeling a substituted report and recalculating its own receipt cannot authorize it.
    altered, rejected = tmp_path / "altered", tmp_path / "rejected"
    shutil.copytree(results, altered)
    rejected.mkdir()
    path = altered / "all-independent.json"
    data = json.loads(path.read_bytes())
    data["policies"][0]["cuts"][0] += 1
    path.write_text(json.dumps(data))
    receipt_path = altered / "manifest.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt.update(schema_version=2, source_kind="empirical")
    receipt.setdefault("reviewed_replay_sha256", digest(results / "manifest.json"))
    receipt["outputs"][path.name] = digest(path)
    receipt_path.write_text(json.dumps(receipt))
    assert "reviewed" in invoke(DOCUMENTS, parents, altered, rejected, ok=False).stderr
    assert not any(rejected.iterdir())


def test_common_quadrature_shift_is_reported_for_absolute_cells(tmp_path, monkeypatch):
    cache, reference = synthetic_cache(
        tmp_path, monkeypatch, perturb_coarse=False, shared_shift=True
    )
    from referral_independent import evaluate_group

    entries = json.loads((cache / "bin-certificates.json").read_bytes())
    report, absolute = evaluate_group(cache, reference, "all", entries["all"])
    assert absolute["intervals_checked"] == 110  # 9 policies and the fixed rule, 11 measures.
    changed = [
        d
        for d in absolute["differences"]
        if d["policy"] == "negative-5_positive-5" and d["metric"] == "referral"
    ]
    assert {d["bound"] for d in changed} == {"lower", "median", "upper"}
    assert all(
        not d["printed_match"] and d["order_32"] - d["order_64"] == pytest.approx(0.4)
        for d in changed
    )
    assert all(c["quadrature"]["printed_summaries_match"] for c in report["comparisons"])


def test_ambulatory_fixed_interval_at_both_printed_precisions(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from referral_quadrature import differences

    changes = differences(
        "pft",
        "fixed",
        {"positive_wrong": [0.909, 5.049, 21.81485]},
        {"positive_wrong": [0.909, 5.051, 21.81527]},
    )
    assert [(d["bound"], d["places"], d["printed_match"]) for d in changes] == [
        ("median", 1, False),
        ("upper", 1, True),
    ]


@pytest.mark.parametrize("substitution", ["source", "draws", "certificate"])
def test_synthetic_mode_requires_the_authored_fixture(tmp_path, monkeypatch, substitution):
    """A mixed cache with self-consistent hashes must not earn a synthetic label."""
    cache, reference = synthetic_cache(tmp_path, monkeypatch)
    import referral_independent
    import referral_report

    registry = cache / "bin-certificates.json"
    entries = json.loads(registry.read_bytes())
    pft = entries["pft"]
    if substitution == "source":
        for order, receipt in pft["sources"].items():
            receipt["inputs"]["prior"] = "unrecognized-prior"
            (cache / f"pft-32-{order}.json").write_text(json.dumps(receipt))
    elif substitution == "draws":
        path = cache / "pft-32-32.npy"
        draws = np.load(path)
        # Preserve the fine-order calculations and the coarse probability partition.
        draws[0, 0, 0, 0] += 0.001
        draws[0, 0, 0, -1] -= 0.001
        np.save(path, draws)
        receipt = pft["sources"]["32"]
        receipt["output"] = digest(path)
        path.with_suffix(".json").write_text(json.dumps(receipt))
    else:
        path = cache / "pft-bin-certificate.npz"
        with np.load(path) as cert:
            arrays = dict(cert)
        arrays["quadrature"][0] = 0.0001
        np.savez(path, **arrays)
        pft["output"] = digest(path)
    registry.write_text(json.dumps(entries))
    referral_report.report(cache, reference)
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(ValueError, match="fixture"):
        referral_independent.run(cache, reference, output, synthetic=True)
    assert not any(output.iterdir())


def test_empirical_inputs_and_relabelled_receipt_rejected_in_synthetic_mode(tmp_path, monkeypatch):
    source = os.environ.get("TCCO2_REVIEWED_REFERRAL_RESULTS")
    if not source:
        pytest.skip("Requires the private reviewed referral results")
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import referral_accuracy
    import referral_independent

    results = tmp_path / "relabelled"
    shutil.copytree(source, results)
    path = results / "manifest.json"
    receipt = json.loads(path.read_bytes())
    receipt.update(schema_version=2, source_kind="synthetic")
    receipt.pop("reviewed_replay_sha256", None)
    path.write_text(json.dumps(receipt))
    cache, reference = (Path(receipt["inputs"][k]) for k in ("cache", "equal_reports"))
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(ValueError, match="fixture"):
        referral_independent.run(cache, reference, output, synthetic=True)
    assert not any(output.iterdir())
    with pytest.raises(ValueError, match="fixture"):
        referral_accuracy.run(cache, reference, results, output, synthetic=True)
    assert not any(output.iterdir())


def test_accuracy_run_checks_its_destination_before_reading_inputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import private_inputs
    import referral_accuracy

    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    public = checkout / "public"
    public.mkdir()
    monkeypatch.setattr(
        private_inputs, "__file__", str(checkout / "scripts/manuscript/private_inputs.py")
    )
    missing = tmp_path / "missing-inputs"
    with pytest.raises(ValueError, match="private workspace"):
        referral_accuracy.run(missing, missing, missing, public)
    assert not any(public.iterdir())
    private = tmp_path / "private"
    private.mkdir()
    saved = private / "accuracy-points.csv"
    saved.write_text("previous report")
    with pytest.raises(ValueError, match="empty private"):
        referral_accuracy.run(missing, missing, missing, private)
    assert saved.read_text() == "previous report"


def test_accuracy_figures_from_authenticated_draws(tmp_path, monkeypatch):
    """Catch dropped sub-1% transitions, an absent 15% policy, incorrect all-ABG
    coordinates, off-curve markers, lost aliases, reselected or misweighted bands,
    and publication of unauthenticated inputs.
    """
    pytest.importorskip("matplotlib")
    cache, reference = synthetic_cache(tmp_path, monkeypatch)
    independent, figures = tmp_path / "independent", tmp_path / "figures"
    independent.mkdir()
    figures.mkdir()
    invoke(SCRIPT, cache, reference, independent, "--synthetic")
    builder = ROOT / "scripts/manuscript/referral_accuracy.py"
    assert (
        "synthetic"
        in invoke(builder, cache, reference, independent, figures, ok=False).stderr.lower()
    )
    assert not any(figures.iterdir())
    invoke(builder, cache, reference, independent, figures, "--weighted", "--synthetic")
    receipt = json.loads((figures / "manifest.json").read_bytes())
    assert receipt["source_kind"] == "synthetic"
    helper = "scripts/manuscript/referral_inputs.py"
    parent = json.loads((independent / "manifest.json").read_bytes())
    assert [m["producers"].get(helper) for m in (parent, receipt)] == [digest(ROOT / helper)] * 2
    for name, checksum in receipt["outputs"].items():
        assert digest(figures / name) == checksum
    for stem in (
        "figure-3",
        "supplementary-figure-6",
        "weighted-referral",
        "weighted-fn-three",
        "weighted-fp-three",
    ):
        assert (figures / (stem + ".pdf")).read_bytes().startswith(b"%PDF")
        assert (figures / (stem + ".png")).read_bytes().startswith(b"\x89PNG")
    with (figures / "accuracy-points.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert not any("call_accuracy" in key for key in rows[0])
    for group in ("all", "icu", "ed_inp", "pft"):
        points = [r for r in rows if r["setting"] == group]
        assert len({r["referral_band_mmhg"] for r in points}) == len(points)
        policies = [key for r in points for key in r["policies"].split("|") if key]
        assert sorted(policies) == sorted(
            ["abg-for-all", "fixed", "15/15", *[f"{n}/{p}" for n in (1, 5, 10) for p in (1, 5, 10)]]
        )
        curve = sorted((r for r in points if r["curve_order"]), key=lambda r: int(r["curve_order"]))
        assert "abg-for-all" in curve[0]["policies"].split("|")
        assert "15/15" in curve[-1]["policies"].split("|")
        for q in ("low", "median", "high"):
            assert float(curve[0][f"classified_pct_{q}"]) == 0
            assert float(curve[0][f"strategy_accuracy_pct_{q}"]) == 100
        for r in points:
            names = set(r["policies"].split("|"))
            equal = names & {"abg-for-all", "1/1", "5/5", "10/10", "15/15"}
            assert bool(r["figure_label"]) == bool(equal or "fixed" in names)
            if equal:
                assert int(r["curve_order"]) > 0
    sub_one = next(r for r in rows if r["setting"] == "all" and r["referral_band_mmhg"] == "25–90")
    assert any(0 < float(t) < 1 for t in sub_one["equal_tolerance_knots_pct"].split("|"))
    assert float(sub_one["classified_pct_median"]) == round(100 * 15 * 0.98 / 81, 2)
    symmetric = next(
        r for r in rows if r["setting"] == "all" and "10/10" in r["policies"].split("|")
    )
    assert symmetric["referral_band_mmhg"] == "40–70"
    assert symmetric["figure_label"] == "40–70 (10% cap)"
    assert (
        next(r for r in rows if r["setting"] == "all" and "fixed" in r["policies"])["figure_label"]
        == "40–50 (fixed)"
    )
    assert float(symmetric["classified_pct_median"]) == round(100 * 50 * 0.98 / 81, 2)
    for suffix, errors in [("median", 1.45), ("low", 2.65)]:
        assert float(symmetric[f"strategy_accuracy_pct_{suffix}"]) == round(
            100 * (1 - errors * 0.98 / 81), 2
        )
    with (figures / "weighted-accuracy-points.csv").open() as f:
        weighted = list(csv.DictReader(f))
    keys = ("curve_order", "referral_band_mmhg")
    expected = {
        tuple(r[k] for k in keys): r
        for r in rows
        if r["setting"] == "all" and (r["curve_order"] or "fixed" in r["policies"].split("|"))
    }
    assert len(weighted) == len(expected) == receipt["weighted"]["evaluated_bands"]
    assert {tuple(r[k] for k in keys) for r in weighted} == set(expected)
    for row in weighted:
        assert row["setting"] == "all"
        original = expected[tuple(row[k] for k in keys)]
        for suffix in ("low", "median", "high"):
            assert row[f"classified_pct_{suffix}"] == original[f"classified_pct_{suffix}"]
            if "abg-for-all" in row["policies"].split("|"):
                assert float(row[f"weighted_fn_three_per_100_{suffix}"]) == 0
                assert float(row[f"weighted_fp_three_per_100_{suffix}"]) == 0
    weighted_ten = next(r for r in weighted if "10/10" in r["policies"].split("|"))
    # The fixture has median error masses of .50 (FN) and .95 (FP).
    for metric, errors in (("fn", 3 * 0.50 + 0.95), ("fp", 0.50 + 3 * 0.95)):
        assert float(weighted_ten[f"weighted_{metric}_three_per_100_median"]) == round(
            100 * errors * 0.98 / 81, 2
        )
    exploratory = next(
        r for r in rows if r["setting"] == "all" and "15/15" in r["policies"].split("|")
    )
    assert exploratory["figure_label"] == "41–70 (15% cap)"
    assert float(exploratory["classified_pct_median"]) == round(100 * 51 * 0.98 / 81, 2)
    assert float(exploratory["strategy_accuracy_pct_median"]) == round(
        100 * (1 - (1.45 + 0.125) * 0.98 / 81), 2
    )
    all_referrals = next(
        r for r in rows if r["setting"] == "ed_inp" and "1/1" in r["policies"].split("|")
    )
    assert all_referrals["figure_label"] == "ABG for all (1%, 5%, 10%, 15% caps)"
    assert receipt["named_policies_checked"] == 40
    assert receipt["exploratory_cap_percent"] == 15
    assert receipt["abg_for_all_references"] == receipt["exploratory_policies_evaluated"] == 4
    assert receipt["quadrature_orders"] == [32, 64]
    assert receipt["curve_knots_checked"] == sum(
        len(json.loads(p.read_bytes())["efficiency_curve"]) for p in reference.glob("*-policy.json")
    )
    failed = tmp_path / "tamper-test"
    failed.mkdir()
    import referral_accuracy

    def interrupted(groups, labels, stage, **kwargs):
        assert (stage / "accuracy-points.csv").is_file()
        raise RuntimeError("interrupted during rendering")

    with patch.object(referral_accuracy.exhibits, "export_figures", interrupted):
        with pytest.raises(RuntimeError, match="interrupted during rendering"):
            referral_accuracy.run(cache, reference, independent, failed, synthetic=True)
    assert not any(failed.iterdir())
    # Rehashing the live registry and the parent receipt cannot change the source of the draws.
    registry = cache / "bin-certificates.json"
    parent_path = independent / "manifest.json"
    registry_bytes, parent_bytes = registry.read_bytes(), parent_path.read_bytes()
    entries = json.loads(registry_bytes)
    for source in entries["icu"]["sources"].values():
        source["inputs"]["theta"] = "unrecognized-fit"
    registry.write_text(json.dumps(entries))
    parent = json.loads(parent_bytes)
    parent["inputs"]["registry_sha256"] = digest(registry)
    parent_path.write_text(json.dumps(parent))
    with pytest.raises(ValueError, match="fixture"):
        referral_accuracy.run(cache, reference, independent, failed, synthetic=True)
    assert not any(failed.iterdir())
    registry.write_bytes(registry_bytes)
    parent_path.write_bytes(parent_bytes)
    with (independent / "pft-independent.json").open("a") as f:
        f.write(" ")
    invoke(builder, cache, reference, independent, failed, "--weighted", "--synthetic", ok=False)
    assert not any(failed.iterdir())
    artifact = ROOT / ".pytest_tmp/referral-accuracy/acceptance"
    shutil.copytree(figures, artifact, dirs_exist_ok=True)
    (artifact / "reproduce.txt").write_text(
        "uv run --locked --group manuscript pytest -q "
        "tests/workflows/test_referral_independent.py::test_accuracy_figures_from_authenticated_draws\n"
    )


def test_weighted_frontiers_from_authenticated_draws(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    cache, reference = synthetic_cache(tmp_path, monkeypatch, perturb_coarse=False)
    independent, figures = tmp_path / "independent", tmp_path / "figures"
    independent.mkdir()
    figures.mkdir()
    invoke(SCRIPT, cache, reference, independent, "--synthetic")
    builder = ROOT / "scripts/manuscript/referral_accuracy.py"
    invoke(builder, cache, reference, independent, figures, "--weighted-frontiers", "--synthetic")
    receipt = json.loads((figures / "manifest.json").read_bytes())
    assert receipt["weighted_frontiers"]["setting"] == "all"
    assert receipt["weighted_frontiers"]["candidate_bands"] == 3403
    for name, checksum in receipt["outputs"].items():
        assert digest(figures / name) == checksum
    for stem in (
        "weighted-referral-frontiers",
        "weighted-fn-three-frontier",
        "weighted-fp-three-frontier",
    ):
        assert (figures / (stem + ".pdf")).read_bytes().startswith(b"%PDF")
        assert (figures / (stem + ".png")).read_bytes().startswith(b"\x89PNG")
    with (figures / "weighted-frontier-comparisons.csv").open() as f:
        comparisons = list(csv.DictReader(f))
    with (figures / "weighted-frontier-points.csv").open() as f:
        points = list(csv.DictReader(f))
    assert len(comparisons) == 8
    for weights, band, last_negative, first_positive in [
        ("3:1", "30–75", 29, 76),
        ("1:3", "40–85", 39, 86),
    ]:
        rows = [row for row in comparisons if row["fn_fp_weights"] == weights]
        assert {float(row["reference_cap_pct"]) for row in rows} == {1, 5, 10, 15}
        winner = next(row for row in rows if float(row["reference_cap_pct"]) == 5)
        assert winner["referral_band_mmhg"] == band
        assert int(winner["last_negative_mmhg"]) == last_negative
        assert int(winner["first_positive_mmhg"]) == first_positive
        selected = [row for row in points if row["fn_fp_weights"] == weights]
        assert {row["setting"] for row in selected} == {"all"}
        origin = next(row for row in selected if row["curve_order"] == "1")
        assert float(origin["mean_weighted_errors_per_100"]) == 0
        assert float(origin["mean_classified_pct"]) == 0
        assert any(
            row["fixed_comparator"] == "1" and row["referral_band_mmhg"] == "40–50"
            for row in selected
        )
        for row in rows:
            assert float(row["mean_referrals_per_100"]) <= float(row["abg_ceiling_per_100"]) + 1e-9
    saved = ROOT / ".pytest_tmp/referral-accuracy/frontier-acceptance"
    shutil.copytree(figures, saved, dirs_exist_ok=True)
    (saved / "reproduce.txt").write_text(
        "uv run --locked --group manuscript pytest -q "
        "tests/workflows/test_referral_independent.py::test_weighted_frontiers_from_authenticated_draws\n"
    )


def test_stale_inputs_and_reference_results_fail_closed(tmp_path, monkeypatch):
    cache, reference = synthetic_cache(tmp_path, monkeypatch)
    output = tmp_path / "output"
    output.mkdir()
    reference_file = reference / "all-policy.json"
    original = reference_file.read_bytes()
    wrong = json.loads(original)
    wrong["policies"]["cap 5%"]["median_cri"]["FN"][1] += 0.01
    reference_file.write_text(json.dumps(wrong))
    assert (
        "Equal-policy reference differs"
        in invoke(SCRIPT, cache, reference, output, "--synthetic", ok=False).stderr
    )
    assert not list(output.iterdir())
    reference_file.write_bytes(original)
    registry = cache / "bin-certificates.json"
    original = registry.read_bytes()
    stale = json.loads(original)
    stale["pft"]["precision_code"] = "0" * 64
    registry.write_text(json.dumps(stale))
    assert (
        "precision implementation"
        in invoke(SCRIPT, cache, reference, output, "--synthetic", ok=False).stderr
    )
    assert not list(output.iterdir())
    registry.write_bytes(original)
    source = cache / "all-32-64.npy"
    with source.open("ab") as stream:
        stream.write(b"stale")
    assert (
        "differs from certificate"
        in invoke(SCRIPT, cache, reference, output, "--synthetic", ok=False).stderr
    )
    assert not list(output.iterdir())


def test_ratio_edge_cases_retain_undefined_and_unbounded_draws():
    # These rare zero-mass cases need an isolated oracle: positive-mass workflow
    # fixtures cannot test partially undefined draw quantiles or infinity interpolation.
    from tcco2_accuracy.reporting.referral_tradeoffs import summarize_ratio

    summary = summarize_ratio(np.array([2.0, 4.0]), np.ones(2))
    assert summary["median_cri"] == pytest.approx([2.05, 3, 3.95])
    mixed = summarize_ratio(np.array([1.0, 2.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert mixed["status"] == "partially_undefined"
    assert mixed["median_cri"] is None
    assert mixed["draw_counts"] == {"finite": 1, "unbounded": 1, "undefined": 1}
    assert mixed["ratio_of_expected_counts"] == {"value": 3.0, "status": "finite"}
    infinite = summarize_ratio(np.ones(2), np.zeros(2))
    assert infinite["status"] == "unbounded"
    assert infinite["median_cri"] == [None, None, None]
    assert infinite["quantile_status"] == ["unbounded"] * 3


@pytest.mark.parametrize("bad", [0, -0.01, 0.5, 1, float("nan"), float("inf")])
def test_invalid_independent_tolerances_are_rejected(bad):
    # Workflow's fixed grid cannot exercise invalid caller-supplied API tolerances.
    from tcco2_accuracy.core.referral_tradeoffs import independent_display_policy

    q = np.linspace(0.005, 0.995, 81)
    for side in ("negative_cap", "positive_cap"):
        args = {"negative_cap": 0.05, "positive_cap": 0.05, side: bad}
        with pytest.raises(ValueError):
            independent_display_policy(q, q, **args)
