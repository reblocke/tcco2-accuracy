"""End-to-end checks fixed before implementation.

Failures addressed: wrong sign or normalization at an exact reading; modeling a
point density for an integer display; dropping, referring, or swapping either tail;
merging a selective 20–100 band with ABG for all; losing either arterial class
among referrals; combining marginal summaries instead of draw-level counts; either fixed band joined to the cap path; mismatched threshold
lines; incomplete sampler evidence; fixture sources mistaken for empirical evidence.
"""

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]


def command(*args):
    return subprocess.run(
        [sys.executable, "-m", "analysis.run", *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_lean_synthetic_packet(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(str(ROOT / "scripts/manuscript"))
    from analysis import exhibits, fixture, run

    # Inspect the artists sent to the exporter as well as the saved files.
    figures = {}
    save = exhibits._save

    def capture(fig, directory, name):
        figures[name] = fig
        save(fig, directory, name)

    monkeypatch.setattr(exhibits, "_save", capture)
    out = tmp_path / "packet"
    out.mkdir()
    run.run(out, synthetic=True)
    record = json.loads((out / "manifest.json").read_bytes())
    assert record["source_kind"] == "synthetic"
    for name, digest in record["outputs"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    for name in ("table-s1", "table-s2", "table-s3"):
        assert "fixture" in record["exhibit_sources"][name].lower()

    with (out / "prediction.csv").open() as f:
        grid = list(csv.DictReader(f))
    assert len(grid) == len({(r["setting"], r["tc_mmhg"]) for r in grid}) == 324
    a, w = np.array([32, 45, 52, 68]), np.array([0.45, 0.30, 0.20, 0.05])
    # Known two-component synthetic disagreement model, equal draw weights.
    means = np.array([-1.0, 1.0])[:, None]
    at_47 = w * norm.pdf(a - 47, means, 5).mean(axis=0)
    at_47 /= at_47.sum()
    row = next(r for r in grid if r["setting"] == "all" and r["tc_mmhg"] == "47")
    np.testing.assert_allclose(
        [float(row["p_ge45"]), float(row["p_ge52"])],
        [at_47[a >= h].sum() for h in (45, 52)],
        atol=1e-12,
        rtol=0,
    )
    # Use both sides of the analytic mixture. A tiny complementary tail can
    # survive even when the floating-point probability above threshold is 1.
    for row in grid:
        i = ("all", "icu", "ed_inp", "pft").index(row["setting"])
        masses = w * norm.pdf(a - int(row["tc_mmhg"]), means + i / 4, 5 + i / 2).mean(axis=0)
        for h in (45, 52):
            below, above = masses[a < h].sum(), masses[a >= h].sum()
            assert below > 0 and above > 0
            percent = int(np.floor(100 * above / (above + below) + 0.5))
            expected = {0: "<1%", 100: ">99%"}.get(percent, f"{percent}%")
            assert row[f"p_ge{h}_display"] == expected, (row["setting"], row["tc_mmhg"], h)
    summary = json.loads((out / "referral.json").read_bytes())
    policies = summary["all"]["policies"]
    names = ["all_abg", "1%", "5%", "10%", "15%", "fixed", "fixed_35_55"]
    assert all(list(setting["policies"]) == names for setting in summary.values())
    assert policies["all_abg"]["referral"] == [100, 100, 100]
    assert policies["all_abg"]["FN"] == policies["all_abg"]["FP"] == [0, 0, 0]
    assert policies["fixed"]["cuts"] == [39, 51]
    assert policies["fixed_35_55"]["cuts"] == [34, 56]
    for i, report in enumerate(summary.values()):
        for name, policy in report["policies"].items():
            last_negative, first_positive = policy["cuts"]
            centers = a - (means + i / 4)
            sd = 5 + i / 2
            low = w * norm.cdf(last_negative + 0.5, centers, sd)
            high = w * norm.sf(first_positive - 0.5, centers, sd)
            if name == "all_abg":
                low = np.zeros_like(low)
                high = np.zeros_like(high)
            referred = w - low - high
            for key, values in {
                "TN": low[:, a < 45].sum(axis=1),
                "FN": low[:, a >= 45].sum(axis=1),
                "TP": high[:, a >= 45].sum(axis=1),
                "FP": high[:, a < 45].sum(axis=1),
                "ABG_positive": referred[:, a >= 45].sum(axis=1),
                "ABG_negative": referred[:, a < 45].sum(axis=1),
                "referral": referred.sum(axis=1),
                "efficiency": (low + high).sum(axis=1),
            }.items():
                np.testing.assert_allclose(
                    policy[key],
                    100 * np.array([min(values), np.mean(values), max(values)]),
                    atol=1e-12,
                    rtol=0,
                    err_msg=f"{i} {name} {key}",
                )
    assert len(summary["all"]["comparisons"]) == 2
    # Independently walk in from both grid edges at every certified change in risk.
    _, _, _, lower, upper, _ = fixture.setting("all")
    risks = np.unique(np.r_[0, upper, 1 - lower])
    caps = [np.nextafter(risk, 1) for risk in risks if 0 <= risk < 0.15] + [0.15]
    expected = []
    high_end = list(reversed(list(enumerate(lower, 20))))
    for cap in caps:
        last_negative = next((t - 1 for t, bound in enumerate(upper, 20) if bound > cap), 100)
        first_positive = next((t + 1 for t, bound in high_end if bound < 1 - cap), 20)
        if not expected or (last_negative, first_positive) != expected[-1]:
            expected.append((last_negative, first_positive))
    curve = summary["all"]["curve"]
    assert curve[0] == {**policies["all_abg"], "equal_caps_percent": []}
    assert [tuple(point["cuts"]) for point in curve[1:]] == expected
    for ax, metric in zip(figures["figure-2-referral"].axes[:2], ("FN", "FP"), strict=True):
        [line] = [line for line in ax.lines if line.get_linestyle() == "-"]
        np.testing.assert_array_equal(line.get_xdata(), [p[metric][1] for p in curve])
        np.testing.assert_array_equal(line.get_ydata(), [p["efficiency"][1] for p in curve])
        for marker, name in zip(ax.containers, names, strict=True):
            np.testing.assert_array_equal(marker.lines[0].get_xdata(), [policies[name][metric][1]])
            np.testing.assert_array_equal(
                marker.lines[0].get_ydata(), [policies[name]["efficiency"][1]]
            )
    prediction = figures["figure-1-prediction"]
    for group, top, bottom in zip(summary, prediction.axes[:4], prediction.axes[4:], strict=True):
        rows = [r for r in grid if r["setting"] == group]
        for h in (45, 52):
            [threshold] = [line for line in top.lines if np.all(np.asarray(line.get_ydata()) == h)]
            [risk] = [
                line
                for line in bottom.lines
                if np.array_equal(line.get_ydata(), [100 * float(r[f"p_ge{h}"]) for r in rows])
            ]
            assert (threshold.get_color(), threshold.get_linestyle()) == (
                risk.get_color(),
                risk.get_linestyle(),
            )
    tables = json.loads((out / "tables.json").read_bytes())
    for name, count in (("table-1", 1), ("table-s4", 4)):
        section = tables[name]["sections"][0]
        rows = section["rows"]
        assert section["columns"][5:] == [
            "Missed PaCO₂ ≥45",
            "False-positive calls",
            "True-negative calls",
            "True-positive calls",
            "ABG with PaCO₂ ≥45",
            "ABG with PaCO₂ <45",
        ]
        assert sum(row[2] == "Every reading" for row in rows) == count
        assert sum(row[2] == "35–55" and "fixed" in row[1].lower() for row in rows) == count
    for stem in ("figure-1-prediction", "figure-2-referral"):
        assert (out / (stem + ".pdf")).read_bytes().startswith(b"%PDF")
        assert (out / (stem + ".png")).read_bytes().startswith(b"\x89PNG")
    for label in ("table-1", "table-s1", "table-s2", "table-s3", "table-s4"):
        assert "ynthetic" in (out / (label + ".md")).read_text()
    assert command("--synthetic", "--out", out).returncode != 0
    assert (
        command("--synthetic", "--config", tmp_path / "empirical.json", "--out", out).returncode
        != 0
    )


def test_selective_full_grid_uses_both_tails(monkeypatch):
    """An interval covering every certified display can still yield four direct-call outcomes."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/manuscript"))
    from analysis.policies import summarize_setting

    # Per 100 occasions, 5 true negatives and 9 misses below 20, 21 true positives
    # and 17 false positives above 100. All 48 remaining occasions display 45.
    joint = np.zeros((4, 2, 2, 83))
    joint[..., 0, [0, 45 - 19, -1]] = [0.05, 0.26, 0.17]
    joint[..., 1, [0, 45 - 19, -1]] = [0.09, 0.22, 0.21]
    q = np.linspace(0.12, 0.98, 81)
    report = summarize_setting("all", joint, joint, q, q, None)
    all_abg, selective = (report["policies"][name] for name in ("all_abg", "1%"))
    assert all_abg["cuts"] == selective["cuts"] == [19, 101]
    expected = {
        "TN": (0, 5),
        "FN": (0, 9),
        "TP": (0, 21),
        "FP": (0, 17),
        "ABG_positive": (52, 22),
        "ABG_negative": (48, 26),
        "referral": (100, 48),
        "efficiency": (0, 52),
    }
    for metric, (reference, band) in expected.items():
        np.testing.assert_allclose(all_abg[metric], [reference] * 3, rtol=0, atol=1e-12)
        np.testing.assert_allclose(selective[metric], [band] * 3, rtol=0, atol=1e-12)
        assert report["curve"][0][metric] == all_abg[metric]
        assert report["curve"][1][metric] == selective[metric]
    assert report["policies"]["5%"]["cuts"][0] == 19
    assert report["policies"]["5%"]["FN"] == selective["FN"]


def test_invalid_inputs_publish_nothing(tmp_path):
    out = tmp_path / "private"
    out.mkdir()
    config = tmp_path / "config.json"
    config.write_text('{"schema": 1, "paths": {}, "reviewed_sha256": {}}')
    assert command("--config", config, "--out", out).returncode != 0
    assert list(out.iterdir()) == []
    assert command("--synthetic", "--out", ROOT / "artifacts").returncode != 0


def test_archived_sampler_requires_all_parameter_diagnostics(tmp_path, monkeypatch):
    """An incomplete or nonfinite receipt can otherwise certify the same posterior."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts/manuscript"))
    from cache_private_grid import DRAWS, inputs

    from tcco2_accuracy.core.future_setting import PARAMETERS

    weights = tmp_path / "all-weights.csv"
    weights.write_text("mmhg,weight\n40,0.5\n50,0.5\n")
    prior = {"prior_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    (tmp_path / "cohort.json").write_text(json.dumps({"all": prior}))
    run = tmp_path / "run"
    fit = run / "public-draws" / "all" / f"draws-{DRAWS['all']}"
    fit.mkdir(parents=True)
    (run / "plan.json").write_text(json.dumps({"models": {"all": prior}}))
    valid = {name: {"R_hat": 1.0, "ESS_bulk": 400, "ESS_tail": 400} for name in PARAMETERS}
    receipt = dict(
        sampler_pass=True,
        chains=4,
        seed=88032,
        retained_per_chain=DRAWS["all"],
        divergences=0,
        adapt_delta=0.95,
        diagnostics=valid,
    )
    sampler = fit / "sampler.json"
    sampler.write_text(json.dumps(receipt))
    assert inputs(run, "all")[1]["diagnostics"] == valid
    partial = {name: v for name, v in valid.items() if name != "rho"}
    for incomplete in (
        {},
        partial,
        {**valid, "rho": {"R_hat": 1, "ESS_bulk": 400}},
        {**valid, "rho": {**valid["rho"], "ESS_tail": float("inf")}},
        {**valid, "rho": {**valid["rho"], "ESS_tail": float("nan")}},
        {**valid, "rho": {**valid["rho"], "R_hat": 1.01}},
        {**valid, "rho": {**valid["rho"], "ESS_bulk": 399}},
    ):
        sampler.write_text(json.dumps({**receipt, "diagnostics": incomplete}))
        with pytest.raises(ValueError, match="Unqualified archived fit"):
            inputs(run, "all")


@pytest.fixture
def private_scratch():
    root = ROOT / ".pytest_tmp"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lean-replay-", dir=root) as directory:
        yield Path(directory)


@pytest.mark.parametrize("fault", ["missing", "swapped", "edited"])
def test_empirical_build_rejects_unauthenticated_sampler(private_scratch, monkeypatch, fault):
    config = os.environ.get("TCCO2_LEAN_CONFIG")
    if not config:
        pytest.skip("Requires the controlled-host lean configuration")
    from analysis.run import run

    record = json.loads(Path(config).read_bytes())
    pins = record["reviewed_sha256"]
    samplers = {p.parent.parent.name: p for key in pins if (p := Path(key)).name == "sampler.json"}
    assert set(samplers) == {"all", "icu", "ed_inp", "pft"}
    target = samplers["all"]
    if fault == "missing":
        del pins[str(target)]
    elif fault == "swapped":
        pins[str(target)] = pins[str(samplers["pft"])]
    else:
        # Substitute one still-passing diagnostic without writing to the archived fit.
        edited = json.loads(target.read_bytes())
        edited["diagnostics"]["rho"]["ESS_bulk"] += 1
        contents = json.dumps(edited).encode()
        original = Path.read_bytes
        monkeypatch.setattr(Path, "read_bytes", lambda p: contents if p == target else original(p))
    candidate = private_scratch / "config.json"
    candidate.write_text(json.dumps(record))
    out = private_scratch / "candidate"
    out.mkdir()
    with pytest.raises(ValueError, match="sampler.json"):
        run(out, config=candidate)
    assert list(out.iterdir()) == []


def test_reviewed_empirical_lean_replay(private_scratch):
    """Check actual candidate cells against the independently packaged coauthor results."""
    config = os.environ.get("TCCO2_LEAN_CONFIG")
    parent = os.environ.get("TCCO2_LEAN_PARENT_PACKET")
    if not config or not parent:
        pytest.skip("Requires the controlled-host lean configuration and historical review packet")
    pytest.importorskip("matplotlib")
    out = private_scratch / "lean"
    out.mkdir()
    run = command("--config", config, "--out", out)
    assert run.returncode == 0, run.stderr
    source = (ROOT / "works-in-progress/encounter-selection.md").read_text()
    source_panel = source.split("## Change with setting-first selection at 47 mmHg\n", 1)[1]
    note, table = source_panel.split("\n## ", 1)[0].strip().split("\n\n", 1)
    section_title = "Setting-first minus archived encounter selection at TcCO₂ 47 mmHg"
    parts = json.loads((out / "tables.json").read_bytes())["table-s3"]["sections"]
    [panel] = [part for part in parts if part["title"] == section_title]
    columns, _, *rows = [
        [s.strip() for s in line.strip("|").split("|")] for line in table.splitlines()
    ]
    assert (panel["note"], panel["columns"], panel["rows"]) == (note, columns, rows)
    assert f"## {section_title}\n\n{note}\n\n{table}" in (out / "table-s3.md").read_text()
    [codes] = [part for part in parts if part["title"].startswith("Ordinary arterial code alone")]
    code_note = (
        "We subtracted the unrounded both-code estimate from the unrounded "
        "ordinary-code-only estimate, then rounded the difference."
    )
    assert codes["note"] == code_note
    assert f"## {codes['title']}\n\n{code_note}\n\n|" in (out / "table-s3.md").read_text()
    [at_47] = [r for r in codes["rows"] if r[1] == "47"]
    assert at_47[codes["columns"].index("Δ ≥45 (pp)")] == "-0.1"
    inputs = json.loads((out / "manifest.json").read_bytes())["inputs"]
    for group, record in inputs["settings"].items():
        [sampler] = [
            p
            for p in inputs["files"]
            if Path(p).name == "sampler.json" and Path(p).parent.parent.name == group
        ]
        assert inputs["files"][sampler] == record["sampler"]
    release = json.loads((ROOT / "models/pages/conditional-release.json").read_bytes())
    assert inputs["model_inputs"] == release["model_inputs"]
    assert inputs["replay_model_inputs"] == {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in release["model_inputs"]
    }
    expected = json.loads((Path(parent) / "evidence/parent-policy-numbers.json").read_bytes())
    from tcco2_accuracy.core.referral_policy import evaluate_policy as archived_policy
    from tcco2_accuracy.core.reflex_abg import evaluate_band_policy

    config_record = json.loads(Path(config).read_bytes())
    cache = Path(config_record["paths"]["referral_cache"])
    reports = json.loads((out / "referral.json").read_bytes())
    result = reports["all"]
    n = inputs["settings"]["all"]["rounded_inputs"]["sources"]["64"]["inputs"]["per_chain"]
    pooled_joint = np.load(cache / f"all-{n}-64.npy", mmap_mode="r")
    for key, historical_row in expected["table2"].items():
        name = key.split("/")[0] + "%" if "/" in key else key
        policy = result["policies"][name]
        assert historical_row["band"] == f"{policy['cuts'][0] + 1}–{policy['cuts'][1] - 1}"
        # Replay the November estimand and then reassign each tail on the same draws.
        old_draws = archived_policy(pooled_joint, policy["cuts"])
        deltas = {
            "referral": -old_draws["off_grid"],
            "efficiency": old_draws["off_grid"],
            "FN": pooled_joint[..., 1, 0],
            "FP": pooled_joint[..., 0, -1],
        }
        for metric, values in historical_row["median_cri"].items():
            archived = 100 * np.quantile(old_draws[metric], [0.025, 0.5, 0.975])
            np.testing.assert_allclose(archived, values, rtol=0, atol=1e-10)
            revised_draws = old_draws[metric] + (0 if name == "all_abg" else deltas[metric])
            revised = 100 * np.quantile(revised_draws, [0.025, 0.5, 0.975])
            np.testing.assert_allclose(policy[metric], revised, rtol=0, atol=1e-10)
            places = policy["places"][metric]
            assert [f"{v:.{places}f}" for v in revised] == [
                f"{v:.{places}f}" for v in policy[metric]
            ]
    old = expected["paired_comparison"]
    new = next(c for c in result["comparisons"] if c["direction"] == "negative")
    for key in ("abgs_per_error_avoided", "extra_referrals_per_100", "avoided_errors_per_100"):
        assert new[key] == old[key]
    historical = os.environ.get("TCCO2_REVIEWED_REFERRAL_RESULTS")
    if historical:
        # The independently packaged parent identifies the original public-code replay.
        [fingerprint] = [
            h
            for path, h in expected["source_sha256"].items()
            if Path(path).name == "all-independent.json"
        ]
        source = (Path(historical) / "all-independent.json").read_bytes()
        assert hashlib.sha256(source).hexdigest() == fingerprint
        archived = json.loads(source)["comparisons"]
        for c in result["comparisons"]:
            [matched] = [
                row
                for row in archived
                if all(row[k] == c[k] for k in ("direction", "strict_cap", "loose_cap", "held_cap"))
            ]
            for key in (
                "abgs_per_error_avoided",
                "extra_referrals_per_100",
                "avoided_errors_per_100",
            ):
                assert matched[key] == c[key]
    # Directly count the ten newly referred display bins on the saved draws.
    for group, report in reports.items():
        wide = report["policies"]["fixed_35_55"]
        assert wide["cuts"] == [34, 56] and report["policies"]["fixed"]["cuts"] == [39, 51]
        sources = inputs["settings"][group]["rounded_inputs"]["sources"]
        for order in ("32", "64"):
            n = sources[order]["inputs"]["per_chain"]
            joint = np.load(cache / f"{group}-{n}-{order}.npy", mmap_mode="r")
            old = evaluate_band_policy(joint, (39, 51))
            new = evaluate_band_policy(joint, tuple(wide["cuts"]))
            # Bin 0 is low overflow, index 1 is display 20, index 81 is display 100.
            low = joint[..., 35 - 19 : 40 - 19].sum(axis=-1)
            high = joint[..., 51 - 19 : 56 - 19].sum(axis=-1)
            np.testing.assert_allclose(
                new["referral"] - old["referral"], (low + high).sum(axis=-1), atol=3e-13, rtol=0
            )
            np.testing.assert_allclose(old["FN"] - new["FN"], low[..., 1], atol=3e-13, rtol=0)
            np.testing.assert_allclose(old["FP"] - new["FP"], high[..., 0], atol=3e-13, rtol=0)
            direct_referral = joint[..., 35 - 19 : 56 - 19].sum(axis=(-2, -1))
            np.testing.assert_allclose(new["referral"], direct_referral, atol=3e-13, rtol=0)
            for metric in wide["places"]:
                quantiles = 100 * np.quantile(new[metric], (0.025, 0.5, 0.975))
                places = wide["places"][metric]
                assert [f"{v:.{places}f}" for v in quantiles] == [
                    f"{v:.{places}f}" for v in wide[metric]
                ]
    corrupt = private_scratch / "stale.npz"
    corrupt.write_bytes(b"stale")
    config_record["paths"]["endpoint"] = str(corrupt)
    bad = private_scratch / "bad.json"
    bad.write_text(json.dumps(config_record))
    empty = private_scratch / "empty"
    empty.mkdir()
    assert command("--config", bad, "--out", empty).returncode != 0
    assert list(empty.iterdir()) == []
