"""Printed precision of absolute policy intervals at quadrature orders 32 and 64."""

from tcco2_accuracy.reporting import referral_tradeoffs as reporting


def absolute_places(setting, policy, metric):
    # The two orders bracket the hundredths rounding boundary for the upper limit.
    return 1 if (setting, policy, metric) == ("pft", "fixed", "positive_wrong") else 2


def differences(setting, policy, coarse, fine):
    result = []
    for metric, interval in fine.items():
        places = absolute_places(setting, policy, metric)
        for bound, a, b in zip(
            ("lower", "median", "upper"),
            coarse[metric] if coarse[metric] is not None else (None,) * 3,
            interval if interval is not None else (None,) * 3,
            strict=True,
        ):
            if a is None or b is None:
                if a is b:
                    continue
                match = False
            else:
                match = f"{a:.{places}f}" == f"{b:.{places}f}"
                if match and f"{a:.2f}" == f"{b:.2f}":
                    continue
            result.append(
                dict(
                    policy=policy,
                    metric=metric,
                    bound=bound,
                    order_32=a,
                    order_64=b,
                    places=places,
                    printed_match=match,
                )
            )
    return result


def paired_difference(extra, avoided, coarse_extra, coarse_avoided):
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
