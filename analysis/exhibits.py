"""Manuscript figures drawn from the same prediction rows and policies as the tables."""

import matplotlib
import numpy as np
from referral_inputs import GROUPS

from analysis.policies import FIXED_CUTS, policy_label
from tcco2_accuracy.reporting.referral_tradeoffs import band

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BLUE = "#075983"
ORANGE = "#a64714"
INK = "#263440"
GRAY = "#63717c"
THRESHOLDS = ((45, BLUE, "-"), (52, ORANGE, "--"))


def _save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / f"{name}.png", dpi=240)
    plt.close(fig)


def prediction(grid, out):
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 7.2), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.074, right=0.975, top=0.778, bottom=0.185, hspace=0.44, wspace=0.13)
    synthetic = grid[0]["source_kind"] == "synthetic"
    fig.suptitle(
        "Predicting simultaneous PaCO₂ from an observed TcCO₂",
        x=0.074,
        y=0.978,
        ha="left",
        fontsize=17,
        fontweight="bold",
        color=INK,
    )
    source = (
        "Synthetic fixture. Predictions use two Gaussian agreement distributions and a fixed synthetic PaCO₂ distribution."
        if synthetic
        else "Each panel combines a Bayesian agreement model fitted to the adjudicated Conway studies with that setting’s fixed TriNetX PaCO₂ distribution."
    )
    fig.text(0.074, 0.908, source, fontsize=10)
    fig.text(
        0.074,
        0.85,
        "Predicted PaCO₂ · median and central 95% posterior predictive interval",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.074,
        axes[1, 0].get_position().y1 + 0.029,
        "Probability that PaCO₂ reaches each threshold",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )

    for col, (group, title) in enumerate(GROUPS.items()):
        top, bottom = axes[:, col]
        rows = [r for r in grid if r["setting"] == group]
        t = [r["tc_mmhg"] for r in rows]
        top.fill_between(
            t,
            [r["pi_low"] for r in rows],
            [r["pi_high"] for r in rows],
            color=GRAY,
            alpha=0.21,
            linewidth=0,
        )
        top.plot(t, [r["median"] for r in rows], color=INK, lw=2)
        top.set_title(
            title.replace("ED/noncritical inpatient", "ED / noncritical inpatient"), fontsize=10
        )
        for h, color, style in THRESHOLDS:
            top.axhline(h, color=color, ls=style, lw=1.3)
            if col == 0:
                top.annotate(
                    str(h),
                    (0.98, h),
                    xycoords=top.get_yaxis_transform(),
                    xytext=(0, 2 if h == 52 else -2),
                    textcoords="offset points",
                    color=color,
                    ha="right",
                    va="bottom" if h == 52 else "top",
                    fontsize=8,
                )
            key = f"p_ge{h}"
            edges = np.asarray(
                [[r[key + "_cri_low"], r[key + "_cri_high"]] for r in rows], dtype=float
            )
            qualified = np.isfinite(edges).all(axis=1)
            bottom.fill_between(t, *(100 * edges.T), where=qualified, color=color, alpha=0.17)
            bottom.plot(t, [100 * r[key] for r in rows], color=color, ls=style, lw=1.8)
        for ax in (top, bottom):
            ax.set(xlim=(20, 100), xticks=[20, 40, 60, 80, 100])
            ax.grid(axis="y", alpha=0.15)
            ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].set_ylabel("PaCO₂ (mmHg)")
    axes[1, 0].set(ylabel="Probability (%)", ylim=(-2, 102))
    fig.text(0.52, 0.125, "Observed TcCO₂ (mmHg)", ha="center")
    handles = [
        Line2D([], [], color=INK, label="Predictive median"),
        Patch(facecolor=GRAY, alpha=0.21, label="95% posterior predictive interval"),
        *[
            Line2D([], [], color=color, ls=style, label=f"PaCO₂ ≥{h} mmHg")
            for h, color, style in THRESHOLDS
        ],
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.52, 0.084),
        ncol=4,
        frameon=False,
        fontsize=9.5,
    )
    fig.text(
        0.074,
        0.032,
        "Lower curves give the probability of reaching each arterial threshold above. Shading shows pointwise 95% credible intervals where both endpoints qualify.",
        fontsize=9,
    )
    _save(fig, out, "figure-1-prediction")


def referral(pooled, out):
    fig = plt.figure(figsize=(11.2, 7.7))
    layout = fig.add_gridspec(
        2,
        2,
        left=0.091,
        right=0.968,
        top=0.84,
        bottom=0.043,
        height_ratios=(1.4, 1),
        hspace=0.36,
        wspace=0.17,
    )
    left = fig.add_subplot(layout[0, 0])
    right = fig.add_subplot(layout[0, 1], sharey=left)
    right.tick_params(labelleft=False)
    fig.suptitle(
        "Reflex ABG policies after TcCO₂",
        x=0.091,
        y=0.973,
        ha="left",
        fontsize=18,
        fontweight="bold",
        color=INK,
    )
    subtitle = (
        "Synthetic fixture · Modeled ABGs averted and classification errors in the pooled synthetic population"
        if pooled["source_kind"] == "synthetic"
        else "Modeled ABGs averted and classification errors · All settings · Patients tested by ABG for possible hypercapnia with a usable TcCO₂"
    )
    fig.text(0.091, 0.902, subtitle, fontsize=10)
    policies = pooled["policies"]
    markers = {
        "all_abg": ("s", GRAY),
        "1%": ("o", BLUE),
        "5%": ("^", BLUE),
        "10%": ("D", BLUE),
        "15%": ("v", BLUE),
        "fixed": ("X", ORANGE),
        "fixed_35_55": ("P", ORANGE),
    }
    key = fig.add_subplot(layout[1, :])
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.set_axis_off()
    key.text(0.035, 0.96, "Policy tested", fontsize=10, fontweight="bold", color=INK)
    key.text(
        0.307, 0.96, "TcCO₂ triggering an ABG (mmHg)", fontsize=10, fontweight="bold", color=INK
    )
    key.hlines(0.92, 0, 0.547, color=GRAY, linewidth=0.6)

    panels = ((left, "FN"), (right, "FP"))
    for ax, metric in panels:
        ax.plot(
            [p[metric][1] for p in pooled["curve"]],
            [p["efficiency"][1] for p in pooled["curve"]],
            color=BLUE,
            lw=1.4,
            zorder=2,
        )
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["right", "top"]].set_visible(False)
    left.set_xlabel("Missed cases of PaCO₂ ≥45 mmHg per 100 occasions")
    right.set_xlabel("False-positive calls per 100 occasions")
    left.set_ylabel("Modeled ABGs averted\nper 100 eligible testing occasions")

    for i, (name, row) in enumerate(policies.items()):
        marker, color = markers[name]
        style = dict(
            marker=marker,
            color=color,
            mfc="white" if name in FIXED_CUTS else color,
            ms=7,
            linestyle="none",
        )
        pos = 0.84 - i * 0.125
        key.plot(0.012, pos, **style)
        key.text(0.035, pos, policy_label(name, row), va="center", fontsize=9.4)
        trigger = "Every reading" if name == "all_abg" else band(row["cuts"])
        key.text(0.307, pos, trigger, va="center", fontsize=9.4)
        for ax, metric in panels:
            x, y = row[metric], row["efficiency"]
            ax.errorbar(
                x[1],
                y[1],
                xerr=[[x[1] - x[0]], [x[2] - x[1]]],
                yerr=[[y[1] - y[0]], [y[2] - y[1]]],
                capsize=2.5,
                lw=1,
                zorder=3,
                **style,
            )
    lo, hi = policies["1%"]["cuts"]
    key.text(0.59, 0.96, "How to read the 1% policy", fontsize=10, fontweight="bold", color=INK)
    key.text(
        0.59,
        0.843,
        "A positive call predicts PaCO₂ ≥45 mmHg. The 1% cap\n"
        "applies to classified displays from 20 to 100 mmHg.\n"
        f"This policy obtains an ABG at {lo + 1}–{hi - 1} mmHg, inclusive.",
        va="top",
        fontsize=9.4,
        linespacing=1.35,
    )
    key.text(
        0.59,
        0.50,
        "Each selective policy calls every lower reading negative\n"
        "and every higher reading positive, including readings\n"
        "below 20 or above 100 mmHg.",
        va="top",
        fontsize=9.4,
        linespacing=1.35,
    )
    key.text(
        0.59,
        0.18,
        "The line joins exploratory equal-cap policies from ABG\n"
        "for all. Symbols show posterior medians and bars show\n"
        "pointwise 95% credible intervals.",
        va="top",
        fontsize=9.4,
        linespacing=1.35,
    )
    _save(fig, out, "figure-2-referral")
