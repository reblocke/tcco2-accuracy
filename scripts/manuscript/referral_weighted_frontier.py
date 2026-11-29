"""Summarize and audit the optimized All settings referral frontiers."""

import csv

from referral_report import limits

from tcco2_accuracy.core.referral_frontier import (
    TIE_PLACES,
    band_at_budget,
    expected_bands,
    referral_frontier,
)
from tcco2_accuracy.core.referral_policy import NO_NEGATIVE, NO_POSITIVE, evaluate_policy
from tcco2_accuracy.reporting.referral_accuracy import WEIGHTED_METRICS, FrontierPoint, display_band

ALL_ABG = (NO_NEGATIVE, NO_POSITIVE)
# Coauthor comparisons report hundredths of a testing occasion per 100.
SUMMARY_TOLERANCE = 0.005


def select_panel(bands, budgets, weights):
    frontier = referral_frontier(bands.values(), weights)
    selected = {cap: band_at_budget(frontier, budget) for cap, budget in budgets.items()}
    terminal = frontier.index(selected[max(budgets)])
    # Show the literal direct-to-ABG reference if a zero-mass edge makes another
    # band's outcomes numerically equivalent to referring every occasion.
    visible = [bands[ALL_ABG]]
    visible.extend(b for b in reversed(frontier[terminal:]) if round(b.referral, TIE_PLACES) < 1)
    selected_cuts = {
        cap: ALL_ABG if round(b.referral, TIE_PLACES) == 1 else b.cuts
        for cap, b in selected.items()
    }
    return visible, selected_cuts


def mean_outcomes(band, weights):
    a, b = band.cuts
    return {
        "last_negative_mmhg": a,
        "first_positive_mmhg": b,
        "referral_band_mmhg": display_band(band.cuts),
        "mean_referrals_per_100": 100 * band.referral,
        "mean_classified_pct": 100 * (1 - band.referral),
        "mean_fn_per_100": 100 * band.fn,
        "mean_fp_per_100": 100 * band.fp,
        "mean_weighted_errors_per_100": 100 * band.weighted_errors(weights),
    }


def plot_intervals(joint, cuts, weights):
    stats = evaluate_policy(joint, cuts)
    fn, fp = weights
    return {
        "classified": tuple(limits(stats["efficiency"])[::2]),
        "weighted_errors": tuple(limits(fn * stats["FN"] + fp * stats["FP"])[::2]),
    }


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_frontiers(coarse, fine, reference_cuts, fixed_cuts, out):
    a = expected_bands(coarse.mean(axis=(0, 1)))
    b = expected_bands(fine.mean(axis=(0, 1)))
    ceilings = {cap: b[cuts].referral for cap, cuts in sorted(reference_cuts.items())}
    coarse_ceilings = {cap: a[cuts].referral for cap, cuts in sorted(reference_cuts.items())}
    if [f"{100 * r:.2f}" for r in ceilings.values()] != [
        f"{100 * r:.2f}" for r in coarse_ceilings.values()
    ]:
        raise ArithmeticError(
            "Shared ABG ceilings differ across integration orders at report precision"
        )

    panels, point_rows, comparisons, counts = {}, [], [], {}
    max_delta = 0.0
    for metric, weights in WEIGHTED_METRICS.items():
        fine_curve, selected = select_panel(b, ceilings, weights)
        coarse_curve, coarse_selected = select_panel(a, coarse_ceilings, weights)
        if [o.cuts for o in fine_curve] != [
            o.cuts for o in coarse_curve
        ] or selected != coarse_selected:
            raise ArithmeticError(f"Optimized bands differ across integration orders for {metric}")
        ranks = {item.cuts: order for order, item in enumerate(fine_curve, start=1)}
        counts[metric] = len(ranks)
        bands = list(ranks)
        if fixed_cuts not in ranks:
            bands.append(fixed_cuts)
        weight_label = f"{weights[0]}:{weights[1]}"
        panels[metric] = []
        for cuts in bands:
            row = mean_outcomes(b[cuts], weights)
            coarse_row = mean_outcomes(a[cuts], weights)
            delta = max(abs(v - coarse_row[k]) for k, v in row.items() if k.startswith("mean_"))
            reference_caps = [cap for cap, choice in selected.items() if choice == cuts]
            fixed = cuts == fixed_cuts
            label = ""
            if cuts == ALL_ABG:
                label = "ABG for all"
            elif reference_caps:
                shared = ", ".join(f"{100 * ceilings[cap]:.2f}" for cap in reference_caps)
                label = f"{row['referral_band_mmhg']} ({shared})"
            if fixed:
                label = f"{label} · fixed" if label else f"{row['referral_band_mmhg']} (fixed)"
            intervals = {}
            if label:
                intervals = plot_intervals(fine, cuts, weights)
                other = plot_intervals(coarse, cuts, weights)
                delta = max(
                    delta,
                    *(
                        abs(x - y)
                        for k in intervals
                        for x, y in zip(intervals[k], other[k], strict=True)
                    ),
                )
            max_delta = max(max_delta, delta)
            panels[metric].append(
                FrontierPoint(
                    classified=row["mean_classified_pct"],
                    weighted_errors=row["mean_weighted_errors_per_100"],
                    label=label,
                    on_frontier=cuts in ranks,
                    fixed_comparator=fixed,
                    classified_interval=intervals.get("classified"),
                    weighted_error_interval=intervals.get("weighted_errors"),
                )
            )
            lo_y, hi_y = intervals.get("classified", ("", ""))
            lo_x, hi_x = intervals.get("weighted_errors", ("", ""))
            point_rows.append(
                {
                    "setting": "all",
                    "fn_fp_weights": weight_label,
                    "curve_order": ranks.get(cuts, ""),
                    "fixed_comparator": int(fixed),
                    "figure_label": label,
                    **row,
                    "classified_pct_cri_low": lo_y,
                    "classified_pct_cri_high": hi_y,
                    "weighted_errors_per_100_cri_low": lo_x,
                    "weighted_errors_per_100_cri_high": hi_x,
                }
            )
        for cap, cuts in selected.items():
            comparisons.append(
                {
                    "setting": "all",
                    "fn_fp_weights": weight_label,
                    "reference_cap_pct": cap,
                    "abg_ceiling_per_100": 100 * ceilings[cap],
                    **mean_outcomes(b[cuts], weights),
                }
            )
    if max_delta > SUMMARY_TOLERANCE:
        raise ArithmeticError(
            "Optimized point estimates or intervals differ materially across orders"
        )

    write_rows(out / "weighted-frontier-points.csv", point_rows)
    write_rows(out / "weighted-frontier-comparisons.csv", comparisons)
    return panels, {
        "setting": "all",
        "candidate_bands": len(b),
        "panel_curve_bands": counts,
        "weights_fn_fp": WEIGHTED_METRICS,
        "reference_ceilings_per_100": {str(cap): 100 * rate for cap, rate in ceilings.items()},
        "reference_cuts": reference_cuts,
        "max_order_difference_per_100": max_delta,
        "summary": "Posterior-mean weighted error minima by posterior-mean referral ceiling. Intervals describe fixed selected bands.",
    }
