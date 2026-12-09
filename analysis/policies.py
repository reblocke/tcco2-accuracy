"""Evaluate named rounded-display policies on common draws for the eligible population."""

from functools import lru_cache

import numpy as np
from referral_inputs import CAPS, equal_schedule, numerical_holds, tolerance_knots
from referral_quadrature import paired_difference

from tcco2_accuracy.core.referral_policy import display_policy, evaluate_policy
from tcco2_accuracy.core.referral_tradeoffs import independent_display_policy, paired_tradeoff
from tcco2_accuracy.reporting.referral_tradeoffs import band, rate_summary, summarize_ratio

CAP_SEQUENCE = (*CAPS, 0.15)
METRICS = ("referral", "efficiency", "FN", "FP")
FIXED_CUTS = {"fixed": (39, 51), "fixed_35_55": (34, 56)}


def policy_label(name, row):
    if name == "all_abg":
        return "ABG for all"
    if name in FIXED_CUTS:
        return f"Fixed {band(row['cuts'])} rule"
    return f"{row['negative_cap']:.0%} maximum risk of a wrong call"


def summarize_setting(group, coarse, fine, lo, hi, reference):
    def absolute(joint, cuts):
        stats = evaluate_policy(joint, cuts)
        np.testing.assert_allclose(
            stats["negative"] + stats["positive"] + stats["referral"], 1, rtol=0, atol=3e-13
        )
        if any(
            np.any(stats[sub] > stats[total] + 3e-13)
            for sub, total in (("FN", "negative"), ("FP", "positive"), ("off_grid", "referral"))
        ):
            raise ArithmeticError(
                "Classification errors or off-grid referrals exceed their actions"
            )
        return {m: rate_summary(stats[m])["median_cri"] for m in METRICS}

    @lru_cache(maxsize=None)
    def point(cuts):
        a, b = absolute(fine, cuts), absolute(coarse, cuts)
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
        return dict(cuts=list(cuts), places=places, **a)

    equal_cuts = {"all_abg": (19, 101)}
    equal_cuts.update({f"{cap:.0%}": display_policy(lo, hi, cap) for cap in CAP_SEQUENCE})
    cuts = equal_cuts | FIXED_CUTS
    policies = {name: point(cut) for name, cut in cuts.items()}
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
            old = reference["policies"]["fixed" if name == "fixed" else "cap " + name]
            if old["cuts"] != policies[name]["cuts"] or any(
                old["median_cri"][m] != policies[name][m] for m in METRICS
            ):
                raise ValueError(f"Named policy differs from reviewed reference: {group} {name}")

    curve, comparisons = [], []
    if group == "all":
        schedule, _ = equal_schedule(lo, hi, tolerance_knots(lo, hi), CAP_SEQUENCE[-1])
        previous = (19, 101)
        for cut, knots in schedule.items():
            if cut[0] < previous[0] or cut[1] > previous[1]:
                raise ArithmeticError("Equal-cap sequence is not nested")
            previous = cut
            curve.append(dict(point(cut), equal_caps_percent=knots))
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
                stricter, looser = evaluate_policy(joint, strict), evaluate_policy(joint, loose)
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
