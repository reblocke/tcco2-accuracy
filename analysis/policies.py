"""Evaluate named rounded-display policies on common draws for the eligible population."""

from functools import lru_cache

import numpy as np
from referral_inputs import CAPS, equal_schedule, numerical_holds, tolerance_knots
from referral_quadrature import paired_difference

from tcco2_accuracy.core.referral_policy import display_policy
from tcco2_accuracy.core.referral_policy import evaluate_policy as archived_policy
from tcco2_accuracy.core.referral_tradeoffs import independent_display_policy, paired_tradeoff
from tcco2_accuracy.core.reflex_abg import evaluate_band_policy
from tcco2_accuracy.reporting.referral_tradeoffs import band, rate_summary, summarize_ratio

CAP_SEQUENCE = (*CAPS, 0.15)
ARCHIVED_METRICS = ("referral", "efficiency", "FN", "FP")
METRICS = (*ARCHIVED_METRICS, "TN", "TP", "ABG_positive", "ABG_negative")
FULL_GRID_CUTS = (19, 101)
FIXED_CUTS = {"fixed": (39, 51), "fixed_35_55": (34, 56)}


def policy_label(name, row):
    if name == "all_abg":
        return "ABG for all"
    if name in FIXED_CUTS:
        return f"Fixed {band(row['cuts'])} rule"
    return f"{row['negative_cap']:.0%} on-grid wrong-call cap"


def check_archived_policy(group, name, joint, cuts, reference):
    """Reproduce the reviewed tail-referral rule, then check the change on common draws."""
    old = reference["policies"]["fixed" if name == "fixed" else "cap " + name]
    archived = archived_policy(joint, cuts)
    if old["cuts"] != list(cuts) or any(
        old["median_cri"][metric] != rate_summary(archived[metric])["median_cri"]
        for metric in ARCHIVED_METRICS
    ):
        raise ValueError(f"Named policy differs from reviewed historical reference: {group} {name}")
    revised = evaluate_band_policy(joint, cuts)
    changes = {
        "referral": -archived["off_grid"],
        "efficiency": archived["off_grid"],
        "FN": joint[..., 1, 0],
        "FP": joint[..., 0, -1],
    }
    for metric, delta in changes.items():
        np.testing.assert_allclose(
            revised[metric],
            archived[metric] + delta,
            rtol=0,
            atol=3e-13,
            err_msg=f"Tail reassignment differs for {group} {name} {metric}",
        )


def summarize_setting(group, coarse, fine, lo, hi, reference):
    class_totals = (fine.sum(axis=-1), coarse.sum(axis=-1))

    def absolute(joint, totals, cuts, all_abg):
        stats = evaluate_band_policy(joint, cuts, all_abg=all_abg)
        for outcomes, total in (
            (("TN", "FP", "ABG_negative"), totals[..., 0]),
            (("TP", "FN", "ABG_positive"), totals[..., 1]),
            (("ABG_negative", "ABG_positive"), stats["referral"]),
            (("referral", "efficiency"), 1),
        ):
            np.testing.assert_allclose(
                sum(stats[key] for key in outcomes),
                total,
                rtol=0,
                atol=3e-13,
                err_msg=f"Outcome counts do not reconcile for {group} {cuts} {outcomes}",
            )
        return {m: rate_summary(stats[m])["median_cri"] for m in METRICS}

    @lru_cache(maxsize=None)
    def point(cuts, all_abg=False):
        a = absolute(fine, class_totals[0], cuts, all_abg)
        b = absolute(coarse, class_totals[1], cuts, all_abg)
        places = {}
        for name in METRICS:
            for digits in (2, 1):
                if all(
                    f"{x:.{digits}f}" == f"{y:.{digits}f}"
                    for x, y in zip(a[name], b[name], strict=True)
                ):
                    places[name] = digits
                    break
            else:
                raise ValueError(f"Unstable printed policy interval: {group} {cuts} {name}")
        return dict(cuts=list(cuts), all_abg=all_abg, places=places, **a)

    equal_cuts = {f"{cap:.0%}": display_policy(lo, hi, cap) for cap in CAP_SEQUENCE}
    cuts = {"all_abg": FULL_GRID_CUTS, **equal_cuts, **FIXED_CUTS}
    policies = {name: point(cut, name == "all_abg") for name, cut in cuts.items()}
    for cap in CAP_SEQUENCE:
        name = f"{cap:.0%}"
        policies[name] = dict(
            policies[name],
            negative_cap=cap,
            positive_cap=cap,
            numerical_holds=numerical_holds(lo, hi, cap, cap, cuts[name]),
        )
    if reference is not None:
        for name in ("1%", "5%", "10%", "fixed"):
            check_archived_policy(group, name, fine, cuts[name], reference)

    curve, comparisons = [], []
    if group == "all":
        # ABG for all and a selective 20–100 band have identical on-grid boundaries.
        # Include the first positive tolerance so a selective full-grid band is
        # represented whenever it is attainable, even below the first risk knot.
        knots = np.unique(np.r_[0, tolerance_knots(lo, hi)])
        schedule, _ = equal_schedule(lo, hi, knots, CAP_SEQUENCE[-1])
        curve.append(dict(policies["all_abg"], equal_caps_percent=[]))
        previous = FULL_GRID_CUTS
        for cut, caps in schedule.items():
            if not caps:  # The archived scheduler seeds an empty all-ABG reference.
                continue
            if cut[0] < previous[0] or cut[1] > previous[1]:
                raise ArithmeticError("Equal-cap sequence is not nested")
            previous = cut
            curve.append(dict(point(cut), equal_caps_percent=caps))
        if any(cut not in schedule for cut in equal_cuts.values()):
            raise ValueError("Named equal-cap policy missing from figure sequence")
        for side, error, other, other_error in (
            ("negative", "FN", "positive", "FP"),
            ("positive", "FP", "negative", "FN"),
        ):
            loose = independent_display_policy(
                lo,
                hi,
                negative_cap=0.10 if side == "negative" else 0.05,
                positive_cap=0.10 if side == "positive" else 0.05,
            )
            strict = cuts["5%"]
            deltas = []
            for joint in (fine, coarse):
                stricter = evaluate_band_policy(joint, strict)
                looser = evaluate_band_policy(joint, loose)
                for metric in (other, other_error):
                    np.testing.assert_array_equal(stricter[metric], looser[metric])
                extra, avoided = paired_tradeoff(joint, strict, loose, direction=side)
                np.testing.assert_allclose(
                    extra, stricter["referral"] - looser["referral"], atol=3e-13, rtol=0
                )
                np.testing.assert_allclose(
                    avoided, looser[error] - stricter[error], atol=3e-13, rtol=0
                )
                deltas.append((extra, avoided))
            extra, avoided = deltas[0]
            check = paired_difference(extra, avoided, *deltas[1])
            if not check["printed_summaries_match"]:
                raise ValueError(f"Quadrature changes displayed paired comparison for {side}")
            comparisons.append(
                dict(
                    direction=side,
                    held_cap=0.05,
                    loose_cap=0.10,
                    strict_cap=0.05,
                    loose_cuts=list(loose),
                    strict_cuts=list(strict),
                    extra_referrals_per_100=rate_summary(extra),
                    avoided_errors_per_100=rate_summary(avoided),
                    abgs_per_error_avoided=summarize_ratio(extra, avoided),
                    quadrature=check,
                )
            )
    return dict(policies=policies, curve=curve, comparisons=comparisons)
