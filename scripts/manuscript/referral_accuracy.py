"""Build private accuracy-versus-classification figures from the authenticated display-policy replay."""

import argparse
import csv
import json
import os
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import referral_weighted_frontier
from private_inputs import require_digest, stage_private_directory
from referral_independent import _validate_inputs
from referral_provenance import checked_results, verify_inputs
from referral_report import CAPS, GROUPS, file_sha, limits, load_group

from tcco2_accuracy.core import referral_frontier
from tcco2_accuracy.core.referral_policy import (
    DISPLAY,
    NO_NEGATIVE,
    NO_POSITIVE,
    display_policy,
    evaluate_policy,
)
from tcco2_accuracy.core.referral_tradeoffs import independent_display_policy
from tcco2_accuracy.reporting import referral_accuracy as exhibits

ROOT = Path(__file__).resolve().parents[2]
EXPLORATORY_CAP = 0.15
ABG_FOR_ALL_CUTS = (NO_NEGATIVE, NO_POSITIVE)
FIXED_CUTS = (39, 51)


def summaries(stats, weights):
    classified = stats["efficiency"]
    errors = stats["FN"] + stats["FP"]
    if np.any(errors > classified + 3e-13):
        raise ArithmeticError("Definitive-call errors exceed the classified fraction")
    values = {
        "classified": limits(classified),
        "strategy_accuracy": limits(1 - errors),
    }
    for metric, (fn, fp) in weights.items():
        values[metric] = limits(fn * stats["FN"] + fp * stats["FP"])
    return values


def column_name(metric, bound):
    unit = "pct" if metric in exhibits.METRICS else "per_100"
    return f"{metric}_{unit}_{bound}"


def compare_quadrature(fine, coarse):
    differences = []
    one_decimal = set()
    max_delta = 0.0
    for metric in fine:
        a, b = fine[metric], coarse[metric]
        max_delta = max(max_delta, max(abs(x - y) for x, y in zip(a, b, strict=True)))
        if [f"{x:.2f}" for x in a] != [f"{x:.2f}" for x in b]:
            differences.append({"metric": metric, "order_64": a, "order_32": b})
            for label, x, y in zip(("low", "median", "high"), a, b, strict=True):
                if f"{x:.2f}" == f"{y:.2f}":
                    continue
                if f"{x:.1f}" != f"{y:.1f}":
                    raise ArithmeticError(f"{metric} {label} does not agree to one decimal place")
                one_decimal.add(column_name(metric, label))
    return max_delta, differences, one_decimal


def summarize_group(draws, group, entry, reference, independent, weighted=False):
    coarse, fine, q, lo, hi, _ = draws
    _validate_inputs(fine, coarse, q, lo, hi, entry, reference)
    if (
        independent["setting"] != group
        or reference["setting"] != group
        or independent["source_certificate"] != entry["output"]
    ):
        raise ValueError("Policy summaries belong to a different setting or certificate")
    # Verify the saved 1%–10% efficiency curve with its original equality convention.
    knots = np.unique(np.r_[CAPS, np.maximum.accumulate(hi), np.maximum.accumulate(1 - lo[::-1])])
    original_knots = knots[(knots >= min(CAPS)) & (knots <= max(CAPS))]
    archived_efficiency = {}
    for knot, (percent, *interval) in zip(
        original_knots, reference["efficiency_curve"], strict=True
    ):
        np.testing.assert_allclose(100 * knot, percent, rtol=0, atol=1e-12)
        cuts = display_policy(lo, hi, np.nextafter(knot, np.inf))
        archived_efficiency.setdefault(cuts, []).append(interval)

    # The reference policy always uses ABG. A right limit at zero can qualify a
    # display with zero risk, so keep the reference separate from the tolerance knots.
    schedule = {ABG_FOR_ALL_CUTS: []}
    for knot in knots[(knots >= 0) & (knots < EXPLORATORY_CAP)]:
        cuts = display_policy(lo, hi, np.nextafter(knot, np.inf))
        schedule.setdefault(cuts, []).append(float(100 * knot))
    exploratory_cuts = display_policy(lo, hi, EXPLORATORY_CAP)
    exploratory_percent = 100 * EXPLORATORY_CAP
    schedule.setdefault(exploratory_cuts, []).append(exploratory_percent)

    policies = {}

    def add_policy(cuts, name, stored):
        if list(cuts) != stored["cuts"]:
            raise ValueError(f"Unmatched certified cuts for {group} {name}")
        policies.setdefault(cuts, []).append((name, stored["median_cri"]))

    add_policy(FIXED_CUTS, "fixed", reference["policies"]["fixed"])
    rows = {(p["negative_cap"], p["positive_cap"]): p for p in independent["policies"]}
    if len(independent["policies"]) != 9 or set(rows) != set(product(CAPS, repeat=2)):
        raise ValueError("Expected all nine independent tolerance combinations")
    for (negative, positive), stored in rows.items():
        cuts = independent_display_policy(lo, hi, negative_cap=negative, positive_cap=positive)
        name = f"{100 * negative:g}/{100 * positive:g}"
        add_policy(cuts, name, stored)
        if (
            negative == positive
            and stored["median_cri"]
            != reference["policies"][f"cap {100 * negative:g}%"]["median_cri"]
        ):
            raise ValueError(f"Unequal reference statistics for {group} {name}")

    points, discrepancies = [], []
    max_difference = 0.0
    for cuts in dict.fromkeys([*schedule, *policies]):
        named = policies.get(cuts, [])
        names = [name for name, _ in named]
        stats = evaluate_policy(fine, cuts)
        weights = {}
        if weighted and (
            cuts in schedule or cuts == FIXED_CUTS or any(n in exhibits.EQUAL_LABELS for n in names)
        ):
            weights = exhibits.WEIGHTED_METRICS
        values = summaries(stats, weights)
        change, warnings, one_decimal = compare_quadrature(
            values, summaries(evaluate_policy(coarse, cuts), weights)
        )
        max_difference = max(max_difference, change)
        discrepancies.extend({"cuts": cuts, **w} for w in warnings)
        for original_efficiency in archived_efficiency.get(cuts, []):
            np.testing.assert_allclose(
                values["classified"], original_efficiency, rtol=0, atol=1e-11
            )
        for _, baseline in named:
            for metric in ("efficiency", "referral", "FN", "FP"):
                np.testing.assert_allclose(
                    limits(stats[metric]), baseline[metric], rtol=0, atol=1e-11
                )
        if cuts == ABG_FOR_ALL_CUTS:
            names.append(exhibits.ABG_FOR_ALL)
            if values["strategy_accuracy"] != [100.0] * 3 or any(
                values[metric] != [0.0] * 3 for metric in ("classified", *weights)
            ):
                raise ArithmeticError(f"Incorrect all-ABG result for {group}")
        if cuts == exploratory_cuts:
            names.append(f"{exploratory_percent:g}/{exploratory_percent:g}")
        points.append(
            exhibits.PolicyPoint(cuts, schedule.get(cuts, []), names, values, one_decimal)
        )
    curve = exhibits.curve_points(points)
    if curve[0].cuts != ABG_FOR_ALL_CUTS or curve[-1].cuts != exploratory_cuts:
        raise ArithmeticError(f"Missing all-ABG or 15% cap endpoint for {group}")
    for a, b in pairwise(curve):
        if a.cuts[0] > b.cuts[0] or a.cuts[1] < b.cuts[1]:
            raise ArithmeticError(f"Non-nested referral bands for {group}")
    negative_risk = hi[DISPLAY <= exploratory_cuts[0]].max(initial=0)
    positive_risk = (1 - lo[DISPLAY >= exploratory_cuts[1]]).max(initial=0)
    if max(negative_risk, positive_risk) > EXPLORATORY_CAP + 1e-13:
        raise ArithmeticError(f"Unqualified 15% cap boundary for {group}")
    return points, {
        "curve_knots": len(original_knots),
        "unique_curve_bands": len(curve),
        "unique_evaluated_bands": len(points),
        "marked_bands": sum(bool(p.label) for p in points),
        "named_policies": sum(map(len, policies.values())),
        "exploratory_policy": {
            "cuts": exploratory_cuts,
            "negative_error_upper_pct": 100 * negative_risk,
            "positive_error_upper_pct": 100 * positive_risk,
        },
        "max_order_difference_pp": max_difference,
        "printed_differences": discrepancies,
    }


def write_table(path, groups, metrics=exhibits.METRICS):
    columns = [
        "setting",
        "population",
        "referral_band_mmhg",
        "inclusive_displays",
        "policies",
        "curve_order",
        "equal_tolerance_knots_pct",
        "figure_label",
        "one_decimal_fields",
    ]
    columns += [column_name(m, q) for m in metrics for q in ("low", "median", "high")]
    coordinate_columns = set(columns)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for group, points in groups.items():
            ranks = {p.cuts: i for i, p in enumerate(exhibits.curve_points(points), 1)}
            for p in points:
                row = {
                    "setting": group,
                    "population": GROUPS[group],
                    "referral_band_mmhg": p.band,
                    "inclusive_displays": p.cuts[1] - p.cuts[0] - 1,
                    "policies": "|".join(p.names),
                    "curve_order": ranks.get(p.cuts, ""),
                    "equal_tolerance_knots_pct": "|".join(format(c, ".17g") for c in p.caps),
                    "figure_label": p.label,
                    "one_decimal_fields": "|".join(
                        sorted(p.one_decimal_fields & coordinate_columns)
                    ),
                }
                for m in metrics:
                    for label, value in zip(("low", "median", "high"), p.values[m], strict=True):
                        column = column_name(m, label)
                        row[column] = format(
                            value, ".1f" if column in p.one_decimal_fields else ".2f"
                        )
                writer.writerow(row)


def run(
    cache, reference, independent, out, weighted=False, weighted_frontiers=False, *, synthetic=False
):
    with stage_private_directory(out) as stage:
        _write_figures(
            cache, reference, independent, stage, weighted, weighted_frontiers, synthetic
        )


def _write_figures(cache, reference, independent, out, weighted, weighted_frontiers, synthetic):
    manifest_path = independent / "manifest.json"
    parent = checked_results(independent, synthetic=synthetic)
    inputs = verify_inputs(cache, reference, synthetic=synthetic)
    if any(value != parent["inputs"][key] for key, value in inputs.items()):
        raise ValueError("Figure inputs differ from the referral results receipt")
    entries = inputs["certificates"]
    groups, checks = {}, {}
    frontiers = None
    for g in GROUPS:
        ref = reference / f"{g}-policy.json"
        saved = independent / f"{g}-independent.json"
        report = json.loads(saved.read_bytes())
        require_digest(ref, report["equal_reference_sha256"])
        draws = load_group(cache, g, entries[g])
        groups[g], checks[g] = summarize_group(
            draws,
            g,
            entries[g],
            json.loads(ref.read_bytes()),
            report,
            weighted=weighted and g == "all",
        )
        if weighted_frontiers and g == "all":
            reference_cuts = {
                int(label.removesuffix("%")): p.cuts
                for p in groups[g]
                for key, label in exhibits.EQUAL_LABELS.items()
                if key in p.names
            }
            frontiers, frontier_receipt = referral_weighted_frontier.build_frontiers(
                *draws[:2], reference_cuts, FIXED_CUTS, out
            )
    write_table(out / "accuracy-points.csv", groups)
    weighted_points = []
    if weighted:
        weighted_points = [p for p in groups["all"] if p.caps or p.label]
        write_table(
            out / "weighted-accuracy-points.csv",
            {"all": weighted_points},
            ("classified", *exhibits.WEIGHTED_METRICS),
        )
    exhibits.export_figures(
        groups,
        GROUPS,
        out,
        weighted_points=weighted_points,
        frontiers=frontiers,
        synthetic=synthetic,
    )
    receipt = {
        "source_kind": "synthetic" if synthetic else "empirical",
        "status": "Synthetic fixture" if synthetic else "Private manuscript figure candidate",
        "quadrature_orders": [32, 64],
        "coordinate_order": 64,
        "summary": "Posterior medians and pointwise 95% credible intervals for classification without an ABG and accuracy across all eligible occasions. Percent.",
        "named_policies_checked": sum(g["named_policies"] for g in checks.values()),
        "curve_knots_checked": sum(g["curve_knots"] for g in checks.values()),
        "exploratory_cap_percent": 100 * EXPLORATORY_CAP,
        "exploratory_policies_evaluated": len(groups),
        "abg_for_all_references": len(groups),
        "populations": checks,
        "independent_manifest_sha256": file_sha(manifest_path),
        "certificate_registry_sha256": inputs["registry_sha256"],
        "inputs": {
            g: {
                "independent_sha256": parent["outputs"][f"{g}-independent.json"],
                "reference_sha256": parent["inputs"]["equal_reports_sha256"][g],
            }
            for g in groups
        },
        "producers": {
            str(p.relative_to(ROOT)): file_sha(p)
            for p in (Path(__file__).resolve(), Path(exhibits.__file__))
        },
        "outputs": {p.name: file_sha(p) for p in sorted(out.iterdir())},
    }
    if weighted:
        receipt["weighted"] = {
            "setting": "all",
            "evaluated_bands": len(weighted_points),
            "weights_fn_fp": exhibits.WEIGHTED_METRICS,
            "summary": "Weighted definitive-call errors per 100 eligible testing occasions, computed within each posterior draw.",
        }
    if frontiers:
        receipt["weighted_frontiers"] = frontier_receipt
        for module in (referral_frontier, referral_weighted_frontier):
            p = Path(module.__file__).resolve()
            receipt["producers"][str(p.relative_to(ROOT))] = file_sha(p)
    (out / "manifest.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(
        f"{receipt['named_policies_checked']} named policies and {receipt['curve_knots_checked']} efficiency knots verified."
    )
    for g, check in checks.items():
        print(
            f"{g}: {len(check['printed_differences'])} metric intervals differ between integration orders at two decimal places."
        )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "reference", "independent", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--synthetic", action="store_true", help="Use the labeled synthetic fixture replay."
    )
    weighting = parser.add_mutually_exclusive_group()
    weighting.add_argument(
        "--weighted",
        action="store_true",
        help="Rescore the existing All settings bands under both 3:1 error weights.",
    )
    weighting.add_argument(
        "--weighted-frontiers",
        action="store_true",
        help="Optimize All settings bands at matched ABG referral ceilings under both 3:1 weights.",
    )
    args = parser.parse_args()
    run(
        args.cache,
        args.reference,
        args.independent,
        args.output,
        weighted=args.weighted,
        weighted_frontiers=args.weighted_frontiers,
        synthetic=args.synthetic,
    )
