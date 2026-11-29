"""Summaries and review exhibits for independent display-call tolerances."""

import numpy as np

PROBABILITIES = (0.025, 0.5, 0.975)


def rate_summary(values):
    """Summarize a population proportion in counts per 100 occasions."""
    values = np.asarray(values)
    return {
        "mean": float(100 * values.mean()),
        "median_cri": (100 * np.quantile(values, PROBABILITIES)).tolist(),
    }


def _extended_quantiles(values):
    """Linear percentiles, retaining infinite endpoints without inf-inf NaNs."""
    ordered = np.sort(np.asarray(values).ravel())
    result = []
    for probability in PROBABILITIES:
        position = (len(ordered) - 1) * probability
        lo, hi = int(np.floor(position)), int(np.ceil(position))
        if np.isinf(ordered[lo]) or (hi != lo and np.isinf(ordered[hi])):
            result.append(None)
        else:
            result.append(float(ordered[lo] + (position - lo) * (ordered[hi] - ordered[lo])))
    return result


def summarize_ratio(extra, avoided):
    """Summarize paired ABGs/error without conditioning on finite-only draws."""
    extra, avoided = np.broadcast_arrays(np.asarray(extra, float), np.asarray(avoided, float))
    if (
        not extra.size
        or not np.isfinite([extra, avoided]).all()
        or np.any(avoided < 0)
        or np.any(extra < avoided)
    ):
        raise ValueError("Expected finite extra referrals containing the avoided errors")
    undefined = (extra == 0) & (avoided == 0)
    unbounded = (extra > 0) & (avoided == 0)
    finite = avoided > 0
    counts = {
        "finite": int(finite.sum()),
        "unbounded": int(unbounded.sum()),
        "undefined": int(undefined.sum()),
    }
    if avoided.sum() > 0:
        expected = {"value": float(extra.mean() / avoided.mean()), "status": "finite"}
    else:
        expected = {"value": None, "status": "unbounded" if extra.sum() > 0 else "undefined"}
    quantiles, statuses = None, None
    if undefined.any():
        status = "undefined" if undefined.all() else "partially_undefined"
    else:
        ratios = np.full(extra.shape, np.inf)
        np.divide(extra, avoided, out=ratios, where=finite)
        quantiles = _extended_quantiles(ratios)
        statuses = ["unbounded" if q is None else "finite" for q in quantiles]
        status = (
            "unbounded"
            if unbounded.all()
            else "partially_unbounded"
            if unbounded.any()
            else "finite"
        )
    return {
        "units": "additional ABGs per error avoided",
        "status": status,
        "median_cri": quantiles,
        "quantile_status": statuses,
        "draw_counts": counts,
        "ratio_of_expected_counts": expected,
    }


def interval(values, places=2):
    if values is None:
        return "Not applicable"
    text = ["Unbounded" if v is None else f"{v:.{places}f}" for v in values]
    return f"{text[1]} ({text[0]}–{text[2]})"


def ratio_text(summary):
    return interval(summary["median_cri"], 1)


def band(cuts):
    return f"{cuts[0] + 1}–{cuts[1] - 1}"


def unique_comparisons(report, direction):
    return [
        c for c in report["comparisons"] if c["direction"] == direction and c["held_cap"] == 0.05
    ]


def markdown_tables(reports):
    lines = [
        "# Independent error tolerances for TcCO₂ referral",
        "",
        "Negative-call tolerance limits the modeled chance of PaCO₂ ≥45 mmHg at each negative display; positive-call tolerance limits the chance of PaCO₂ <45 at each positive display. They are not whole-strategy FNR and FPR constraints. All usable off-grid displays receive an ABG. Policies assume a timely definitive ABG and use patient-weighted first-day testing occasions.",
        "",
        "Policy estimates and paired changes are posterior medians (pointwise 95% credible intervals). Ratios are calculated within each posterior draw. Ratios of posterior means are separately labeled. Figures use posterior means. All uncertainty conditions on the fixed arterial distributions. The tolerances are hypothetical, and actual punctures avoided are unknown.",
        "",
    ]
    for report in reports:
        lines += [f"## {report['label']}", "", "### Policy grid", ""]
        headers = [
            "α− (%)",
            "α+ (%)",
            "Last negative",
            "On-grid ABG (mmHg)",
            "First positive",
            "ABGs /100",
            "FN /100",
            "FP /100",
        ]
        rows = []
        for p in report["policies"]:
            rows.append(
                [
                    f"{100 * p['negative_cap']:g}",
                    f"{100 * p['positive_cap']:g}",
                    "None" if p["cuts"][0] == 19 else str(p["cuts"][0]),
                    band(p["cuts"]),
                    "None" if p["cuts"][1] == 101 else str(p["cuts"][1]),
                    *[interval(p["median_cri"][k]) for k in ("referral", "FN", "FP")],
                ]
            )
        lines += _table(headers, rows)
        lines += ["", "### Calls and denominators", ""]
        lines += _table(
            [
                "α− / α+ (%)",
                "Negative /100",
                "Positive /100",
                "Without ABG /100",
                "Off-grid ABG /100",
                "Wrong / negative (%)",
                "Wrong / positive (%)",
                "FNR (%)",
                "FPR (%)",
            ],
            [
                [
                    f"{100 * p['negative_cap']:g} / {100 * p['positive_cap']:g}",
                    *[
                        interval(p["median_cri"][k])
                        for k in (
                            "negative",
                            "positive",
                            "efficiency",
                            "off_grid",
                            "negative_wrong",
                            "positive_wrong",
                            "FNR",
                            "FPR",
                        )
                    ],
                ]
                for p in report["policies"]
            ],
        )
        lines += ["", "### Certified design risks", ""]
        risk_rows = []
        for p in report["policies"]:
            for side in ("negative", "positive"):
                r = p["design_risk_percent"][side]
                risk_rows.append(
                    [
                        f"{100 * p['negative_cap']:g} / {100 * p['positive_cap']:g}",
                        side,
                        *(
                            ["Not applicable"] * 3
                            if r is None
                            else [
                                f"{r[k]:.4f}"
                                for k in (
                                    "boundary_risk",
                                    "worst_risk",
                                    "worst_upper_numerical_bound",
                                )
                            ]
                        ),
                        ", ".join(map(str, p["numerical_holds"][side])) or "None",
                    ]
                )
        lines += _table(
            [
                "α− / α+ (%)",
                "Call",
                "Boundary risk (%)",
                "Worst risk (%)",
                "Numerical upper bound (%)",
                "Held displays",
            ],
            risk_rows,
        )
        for direction, error in (("negative", "FN"), ("positive", "FP")):
            lines += [
                "",
                f"### Tighten the {direction}-call tolerance",
                "",
                "The opposite tolerance is fixed. The following increments are identical at each of its three levels (1%, 5%, 10%), verified on every draw. The machine-readable report retains all nine comparisons in this direction.",
                "",
            ]
            rows = []
            for c in unique_comparisons(report, direction):
                ratio = c["abgs_per_error_avoided"]
                expected = ratio["ratio_of_expected_counts"]
                expected_text = (
                    f"{expected['value']:.1f}"
                    if expected["status"] == "finite"
                    else "Unbounded"
                    if expected["status"] == "unbounded"
                    else "Not applicable"
                )
                rows.append(
                    [
                        f"{100 * c['loose_cap']:g}→{100 * c['strict_cap']:g}%",
                        interval(c["extra_referrals_per_100"]["median_cri"]),
                        interval(c["avoided_errors_per_100"]["median_cri"]),
                        ratio_text(ratio),
                        expected_text,
                    ]
                )
            lines += _table(
                [
                    "Tolerance change",
                    "Extra ABGs /100",
                    f"{error} avoided /100",
                    f"ABGs per {error} avoided (paired)",
                    "Ratio of posterior means",
                ],
                rows,
            )
        lines += [
            "",
            "Empty call-region error rates and 0/0 tradeoffs are Not applicable. Positive referral burden with zero errors avoided is Unbounded. Partially undefined ratios are withheld rather than restricted to finite draws. Full status and draw counts are retained in JSON.",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(row) + " |" for row in rows],
    ]


def tradeoff_figure(reports, direction):
    """Four population panels; series hold the opposite tolerance fixed."""
    import matplotlib.pyplot as plt

    error = "FN" if direction == "negative" else "FP"
    held = "positive" if direction == "negative" else "negative"
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), layout="constrained")
    colors = ("#0072B2", "#D55E00", "#009E73")
    for ax, report in zip(axes.flat, reports, strict=True):
        for cap, color in zip((0.01, 0.05, 0.1), colors, strict=True):
            policies = sorted(
                [p for p in report["policies"] if p[held + "_cap"] == cap],
                key=lambda p: p[direction + "_cap"],
                reverse=True,
            )
            ax.plot(
                [p["mean_per_100"][error] for p in policies],
                [p["mean_per_100"]["referral"] for p in policies],
                color=color,
                marker="o",
                label=f"{100 * cap:g}%",
            )
            if cap == 0.05:
                for p in policies:
                    ax.annotate(
                        f"{100 * p[direction + '_cap']:g}%",
                        (p["mean_per_100"][error], p["mean_per_100"]["referral"]),
                        xytext=(4, -13),
                        textcoords="offset points",
                        fontsize=8,
                        color=color,
                    )
        ax.set(
            title=report["label"],
            xlabel=f"Residual {error} per 100 eligible occasions",
            ylabel="Receives an ABG per 100",
        )
        ax.grid(alpha=0.18)
        ax.set_ylim(bottom=0, top=105)
        largest = max(p["mean_per_100"][error] for p in report["policies"])
        ax.set_xlim(-0.035 * max(largest, 0.01), 1.17 * max(largest, 0.01))
        ax.legend(title=f"Fixed {held}-call tolerance", fontsize=8, title_fontsize=8)
    fig.suptitle(
        f"Tightening the {direction}-call tolerance\nPosterior means; point labels vary the {direction} tolerance at a fixed 5% {held} tolerance",
        fontsize=12,
    )
    return fig
