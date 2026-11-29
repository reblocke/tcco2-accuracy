"""Evaluate the 3×3 independent display-risk policies in authenticated private caches."""

import argparse
import json
import os
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path

import numpy as np
import referral_provenance
import referral_quadrature
from private_inputs import stage_private_directory
from referral_report import CAPS, GROUPS, file_sha, limits, load_group, summarize

from tcco2_accuracy.core import referral_tradeoffs
from tcco2_accuracy.core.referral_policy import DISPLAY, display_policy, evaluate_policy
from tcco2_accuracy.reporting import referral_tradeoffs as reporting

ATOL = 3e-13  # Existing display-integral probability partition tolerance.


def _same(actual, expected, message):
    if not np.array_equal(actual, expected, equal_nan=True):
        raise ArithmeticError(message)


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)


def _policy_id(negative, positive):
    return f"negative-{100 * negative:g}_positive-{100 * positive:g}"


def _holds(lo, hi, negative, positive, cuts):
    optimistic_low = display_policy(hi, lo, negative)[0]
    optimistic_high = display_policy(hi, lo, positive)[1]
    return {
        "negative": [
            int(k)
            for i, k in enumerate(DISPLAY)
            if cuts[0] < k <= optimistic_low and lo[i] <= negative < hi[i]
        ],
        "positive": [
            int(k)
            for i, k in enumerate(DISPLAY)
            if optimistic_high <= k < cuts[1] and lo[i] < 1 - positive <= hi[i]
        ],
    }


def _validate_inputs(joint, coarse, q, lo, hi, entry, reference):
    if (
        joint.ndim != 4
        or joint.shape[0] != 4
        or joint.shape[-2:] != (2, 83)
        or coarse.shape != joint.shape
    ):
        raise ValueError("Expected paired four-chain, two-class, 83-bin arrays")
    if not np.isfinite(q).all() or np.any(q < lo) or np.any(q > hi):
        raise ValueError("Risk certificate must contain finite enclosed risks")
    for array in (joint, coarse):
        if not np.isfinite(array).all() or array.min() < 0:
            raise ValueError("Expected finite nonnegative joint masses")
        _close(array.sum(axis=(-1, -2)), 1)
    sources = entry["sources"]
    paired_keys = ("theta", "prior", "manifest", "selection", "per_chain")
    for key in paired_keys:
        if sources["32"]["inputs"][key] != sources["64"]["inputs"][key]:
            raise ValueError("Quadrature caches do not use common inputs and draws")
    for order in (32, 64):
        if (
            sources[str(order)]["inputs"]["order"] != order
            or sources[str(order)]["inputs"]["per_chain"] != joint.shape[1]
        ):
            raise ValueError("Draw receipt shape or quadrature order differs")
    if reference["source_certificate"] != entry["output"]:
        raise ValueError("Equal-policy reference differs from the risk certificate")


def _quadrature(extra, avoided, coarse_extra, coarse_avoided):
    fine = reporting.summarize_ratio(extra, avoided)
    coarse = reporting.summarize_ratio(coarse_extra, coarse_avoided)
    fine_expected = fine["ratio_of_expected_counts"]
    coarse_expected = coarse["ratio_of_expected_counts"]
    expected_counts_match = fine_expected["status"] == coarse_expected["status"] and (
        fine_expected["status"] != "finite"
        or f"{fine_expected['value']:.1f}" == f"{coarse_expected['value']:.1f}"
    )
    both = (avoided > 0) & (coarse_avoided > 0)
    difference = abs(extra[both] / avoided[both] - coarse_extra[both] / coarse_avoided[both])
    return {
        "max_draw_extra_referrals_difference_per_100": float(100 * abs(extra - coarse_extra).max()),
        "max_draw_errors_avoided_difference_per_100": float(
            100 * abs(avoided - coarse_avoided).max()
        ),
        "max_draw_ratio_difference": float(difference.max()) if difference.size else None,
        "coarse_ratio": coarse,
        "printed_summaries_match": (
            expected_counts_match
            and reporting.ratio_text(fine) == reporting.ratio_text(coarse)
            and reporting.interval(reporting.rate_summary(extra)["median_cri"])
            == reporting.interval(reporting.rate_summary(coarse_extra)["median_cri"])
            and reporting.interval(reporting.rate_summary(avoided)["median_cri"])
            == reporting.interval(reporting.rate_summary(coarse_avoided)["median_cri"])
            and fine["draw_counts"] == coarse["draw_counts"]
        ),
    }


def evaluate_group(cache, reference_folder, group, entry):
    coarse, joint, q, lo, hi, noise = load_group(cache, group, entry)
    reference_path = reference_folder / f"{group}-policy.json"
    reference = json.loads(reference_path.read_bytes())
    _validate_inputs(joint, coarse, q, lo, hi, entry, reference)
    policies, metrics, cuts = [], {}, {}
    absolute = {"intervals_checked": 0, "differences": []}

    def check_absolute(label, cut, fine_intervals):
        coarse_intervals = {k: limits(v) for k, v in evaluate_policy(coarse, cut).items()}
        absolute["intervals_checked"] += len(fine_intervals)
        absolute["differences"].extend(
            referral_quadrature.differences(group, label, coarse_intervals, fine_intervals)
        )

    fixed = reference["policies"]["fixed"]
    fixed_intervals = {k: limits(v) for k, v in evaluate_policy(joint, (39, 51)).items()}
    if fixed["cuts"] != [39, 51] or fixed["median_cri"] != fixed_intervals:
        raise ValueError(f"Fixed-policy reference differs: {group}")
    check_absolute("fixed", fixed["cuts"], fixed_intervals)
    for negative, positive in product(CAPS, repeat=2):
        key = negative, positive
        cut = referral_tradeoffs.independent_display_policy(
            lo, hi, negative_cap=negative, positive_cap=positive
        )
        cuts[key] = cut
        stats = metrics[key] = evaluate_policy(joint, cut)
        _close(stats["negative"] + stats["positive"] + stats["referral"], 1)
        _close(stats["negative"] + stats["positive"], stats["efficiency"])
        if (
            np.any(stats["off_grid"] > stats["referral"] + ATOL)
            or np.any(stats["FN"] > stats["negative"] + ATOL)
            or np.any(stats["FP"] > stats["positive"] + ATOL)
        ):
            raise ArithmeticError("Errors or overflow are not subsets of their actions")
        row = summarize(joint, cut, q, lo, hi)
        check_absolute(_policy_id(*key), cut, row["median_cri"])
        if negative == positive and row != reference["policies"][f"cap {100 * negative:g}%"]:
            raise ValueError(f"Equal-policy reference differs: {group}, cap {100 * negative:g}%")
        for side, cap in (("negative", negative), ("positive", positive)):
            risk = row["design_risk_percent"][side]
            if risk is not None and risk["worst_upper_numerical_bound"] > 100 * cap + 100 * ATOL:
                raise ArithmeticError("Unqualified definitive display")
        row.update(
            id=_policy_id(*key),
            negative_cap=negative,
            positive_cap=positive,
            equal_tolerance=negative == positive,
            numerical_holds=_holds(lo, hi, negative, positive, cut),
            mean_per_100={
                name: float(100 * stats[name].mean())
                for name in (
                    "negative",
                    "positive",
                    "efficiency",
                    "referral",
                    "off_grid",
                    "FN",
                    "FP",
                )
            },
        )
        policies.append(row)

    # Same sums must be bit-identical on every draw, including undefined rates.
    for fixed in CAPS:
        for changed in CAPS:
            for name in ("positive", "FP", "positive_wrong", "FPR"):
                _same(
                    metrics[changed, fixed][name],
                    metrics[CAPS[0], fixed][name],
                    "Negative tolerance changed positive-side outcomes",
                )
            for name in ("negative", "FN", "negative_wrong", "FNR"):
                _same(
                    metrics[fixed, changed][name],
                    metrics[fixed, CAPS[0]][name],
                    "Positive tolerance changed negative-side outcomes",
                )
    comparisons = []
    increments = {}
    for direction in ("negative", "positive"):
        for strict_cap, loose_cap in combinations(CAPS, 2):
            for held_cap in CAPS:
                strict_key = (
                    (strict_cap, held_cap) if direction == "negative" else (held_cap, strict_cap)
                )
                loose_key = (
                    (loose_cap, held_cap) if direction == "negative" else (held_cap, loose_cap)
                )
                strict, loose = cuts[strict_key], cuts[loose_key]
                if (
                    strict[1 if direction == "negative" else 0]
                    != loose[1 if direction == "negative" else 0]
                ):
                    raise ArithmeticError("Opposite boundary changed")
                extra, avoided = referral_tradeoffs.paired_tradeoff(
                    joint, strict, loose, direction=direction
                )
                error = "FN" if direction == "negative" else "FP"
                _close(extra, metrics[strict_key]["referral"] - metrics[loose_key]["referral"])
                _close(avoided, metrics[loose_key][error] - metrics[strict_key][error])
                increment_key = direction, strict_cap, loose_cap
                if increment_key in increments:
                    a, b = increments[increment_key]
                    _same(extra, a, "Incremental ABGs changed with opposite tolerance")
                    _same(avoided, b, "Avoided errors changed with opposite tolerance")
                else:
                    increments[increment_key] = extra, avoided
                coarse_extra, coarse_avoided = referral_tradeoffs.paired_tradeoff(
                    coarse, strict, loose, direction=direction
                )
                comparisons.append(
                    {
                        "direction": direction,
                        "strict_cap": strict_cap,
                        "loose_cap": loose_cap,
                        "held_cap": held_cap,
                        "from_policy": _policy_id(*loose_key),
                        "to_policy": _policy_id(*strict_key),
                        "extra_referrals_per_100": reporting.rate_summary(extra),
                        "avoided_errors_per_100": reporting.rate_summary(avoided),
                        "abgs_per_error_avoided": reporting.summarize_ratio(extra, avoided),
                        "quadrature": _quadrature(extra, avoided, coarse_extra, coarse_avoided),
                    }
                )
    checks = dict(
        equal_policy_reproduction=True,
        opposite_side_invariance_every_draw=True,
        identical_increments_every_draw=True,
        nesting_and_error_subsets=True,
        probability_partition=True,
        certified_risk_caps=True,
        authenticated_paired_inputs=True,
    )
    return {
        "setting": group,
        "label": GROUPS[group],
        "per_chain": joint.shape[1],
        "chains": 4,
        "units": "Policy population counts per 100 patient-weighted eligible testing occasions; conditional rates in percent; ratios in ABGs per avoided error",
        **noise,
        "policies": policies,
        "comparisons": comparisons,
        "checks": checks,
        "warnings": [
            f"Quadrature changes printed summaries: {c['direction']} {c['loose_cap']} to {c['strict_cap']} held {c['held_cap']}"
            for c in comparisons
            if not c["quadrature"]["printed_summaries_match"]
        ],
        "source_certificate": entry["output"],
        "equal_reference_sha256": file_sha(reference_path),
    }, absolute


def run(cache, reference, output, *, synthetic=False):
    with stage_private_directory(output) as staged:
        return _write_results(cache, reference, staged, synthetic)


def _write_results(cache, reference, output, synthetic):
    inputs = referral_provenance.verify_inputs(cache, reference, synthetic=synthetic)
    # Authenticate and check every setting before writing any candidate result.
    reports, absolute = [], {}
    for group in GROUPS:
        report, absolute[group] = evaluate_group(
            cache, reference, group, inputs["certificates"][group]
        )
        if report["equal_reference_sha256"] != inputs["equal_reports_sha256"][group]:
            raise ValueError(f"Equal-policy reference changed during evaluation: {group}")
        reports.append(report)
    for report in reports:
        (output / f"{report['setting']}-independent.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    tables = reporting.markdown_tables(reports)
    if synthetic:
        tables = "Synthetic fixture\n\n" + tables
    (output / "independent-referral-tables.md").write_text(tables)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for side in ("negative", "positive"):
        fig = reporting.tradeoff_figure(reports, side)
        if synthetic:
            fig.text(0.01, 0.01, "Synthetic fixture")
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"independent-referral-{side}.{suffix}", dpi=220)
        plt.close(fig)
    manifest = {
        "schema_version": 2,
        "source_kind": "synthetic" if synthetic else "empirical",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Synthetic fixture" if synthetic else "Private empirical review candidate",
        "command": "uv run --locked --group manuscript python scripts/manuscript/referral_independent.py CACHE EQUAL_REPORTS EMPTY_PRIVATE_OUTPUT"
        + (" --synthetic" if synthetic else ""),
        "counts": referral_provenance.COUNTS,
        "checks": {name: all(r["checks"][name] for r in reports) for name in reports[0]["checks"]},
        "inputs": {
            "cache": str(cache),
            "equal_reports": str(reference),
            **inputs,
        },
        "producers": {
            str(p.relative_to(Path(__file__).resolve().parents[2])): file_sha(p)
            for p in (
                Path(__file__),
                Path(referral_tradeoffs.__file__),
                Path(reporting.__file__),
                Path(__file__).with_name("referral_report.py"),
                Path(referral_provenance.__file__),
                Path(referral_quadrature.__file__),
            )
        },
        "absolute_quadrature": absolute,
        "warnings": [w for r in reports for w in r["warnings"]]
        + [
            f"{group} {d['policy']} {d['metric']} {d['bound']} differs at {d['places']} decimal places"
            for group, result in absolute.items()
            for d in result["differences"]
            if not d["printed_match"]
        ],
        "outputs": {p.name: file_sha(p) for p in sorted(output.iterdir()) if p.is_file()},
    }
    if not synthetic:
        manifest["reviewed_replay_sha256"] = referral_provenance.REVIEWED_MANIFEST
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    referral_provenance.checked_results(output, synthetic=synthetic)
    print(
        "36 policies, 12 equal-policy reproductions, 72 paired comparisons; all draw-wise checks passed"
    )
    for warning in manifest["warnings"]:
        print("Warning:", warning)
    return manifest


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "reference", "output"):
        parser.add_argument(arg, type=lambda s: Path(s).resolve())
    parser.add_argument(
        "--synthetic", action="store_true", help="Exercise the evaluation with fixture data."
    )
    args = parser.parse_args()
    run(args.cache, args.reference, args.output, synthetic=args.synthetic)
