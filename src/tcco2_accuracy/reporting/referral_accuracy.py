"""Manuscript figures for overall accuracy and classification without an ABG."""

from dataclasses import dataclass, field
from math import ceil, floor

import numpy as np

METRICS = ("classified", "strategy_accuracy")
WEIGHTED_METRICS = {"weighted_fn_three": (3, 1), "weighted_fp_three": (1, 3)}
EQUAL_LABELS = {"1/1": "1%", "5/5": "5%", "10/10": "10%", "15/15": "15%"}
ABG_FOR_ALL = "abg-for-all"
TEAL, INK = "#116B68", "#203740"


def display_band(cuts):
    low, high = cuts[0] + 1, cuts[1] - 1
    if low > high:
        return "none"
    return f"{low}" if low == high else f"{low}–{high}"


@dataclass
class PolicyPoint:
    cuts: tuple[int, int]
    caps: list[float]
    names: list[str]
    values: dict[str, list[float]]
    one_decimal_fields: set[str] = field(default_factory=set)

    @property
    def band(self):
        return display_band(self.cuts)

    @property
    def label(self):
        caps = [text for key, text in EQUAL_LABELS.items() if key in self.names]
        labels = [", ".join(caps) + (" cap" if len(caps) == 1 else " caps")] if caps else []
        if "fixed" in self.names:
            labels.append("fixed")
        band = "ABG for all" if ABG_FOR_ALL in self.names else self.band
        if not labels:
            return band if ABG_FOR_ALL in self.names else ""
        return f"{band} ({', '.join(labels)})"


@dataclass(frozen=True)
class FrontierPoint:
    classified: float
    weighted_errors: float
    label: str
    on_frontier: bool
    fixed_comparator: bool
    classified_interval: tuple[float, float] | None = None
    weighted_error_interval: tuple[float, float] | None = None


def curve_points(points):
    """Order the all-ABG reference and nested bands from widest to narrowest."""
    return sorted(
        (
            p
            for p in points
            if p.caps or ABG_FOR_ALL in p.names or any(key in EQUAL_LABELS for key in p.names)
        ),
        key=lambda p: (p.cuts[0], -p.cuts[1]),
    )


def _labels(ax, anchors, whiskers, curve_path, fontsize, *, padding=1.2):
    """Place band labels near the correct markers without moving their coordinates."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.transforms import Bbox

    renderer = ax.figure.canvas.get_renderer()
    scale = ax.figure.dpi / 72
    font = FontProperties(size=fontsize)
    bounds = ax.get_window_extent().padded(-0.8 * scale)
    marker_boxes = [
        Bbox.from_bounds(x - 2.7 * scale, y - 2.7 * scale, 5.4 * scale, 5.4 * scale)
        for x, y in (ax.transData.transform((x, y)) for x, y, _, _ in anchors)
    ]
    whisker_boxes = [Bbox(ax.transData.transform(segment)).padded(scale) for segment in whiskers]
    used = []
    for x, y, label, color in anchors:
        width, height, _ = renderer.get_text_width_height_descent(label, font, ismath=False)
        # Reserve the line box as well as the ink measured by the screen renderer.
        height = max(height, 1.2 * fontsize * scale)
        px, py = ax.transData.transform((x, y))
        options = []
        for dx in (-6, 6, -13, 13, -20, 20, -28, 28, -38, 38, -48, 48, -58, 58, -68, 68, -78, 78):
            for dy in (
                0,
                5,
                -5,
                7,
                -7,
                10,
                -10,
                14,
                -14,
                17,
                -17,
                22,
                -22,
                29,
                -29,
                36,
                -36,
                43,
                -43,
            ):
                tx, ty = px + dx * scale, py + dy * scale
                box = Bbox.from_bounds(
                    tx - width if dx < 0 else tx, ty - height / 2, width, height
                ).padded(padding * scale)
                outside = (
                    max(0, bounds.x0 - box.x0)
                    + max(0, box.x1 - bounds.x1)
                    + max(0, bounds.y0 - box.y0)
                    + max(0, box.y1 - bounds.y1)
                )
                score = (
                    1000 * outside
                    + 10000 * sum(box.overlaps(b) for b in used)
                    + 160 * sum(box.overlaps(b) for b in marker_boxes)
                    + 260 * sum(box.overlaps(b) for b in whisker_boxes)
                    + 120 * curve_path.intersects_bbox(box, filled=False)
                    + abs(dx)
                    + 2.5 * abs(dy)
                )
                options.append((score, dx, dy, box))
        _, dx, dy, box = min(options, key=lambda item: item[0])
        used.append(box)
        ax.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="right" if dx < 0 else "left",
            va="center",
            fontsize=fontsize,
            color=color,
            bbox={"boxstyle": "square,pad=0.07", "fc": "white", "ec": "none", "alpha": 0.95},
            arrowprops={"arrowstyle": "-", "lw": 0.55, "color": color, "shrinkA": 1, "shrinkB": 3},
            zorder=7,
        )


def _panel(ax, points, compact, metric="strategy_accuracy", *, label_size=None):
    curve = curve_points(points)
    [line] = ax.plot(
        [p.values[metric][1] for p in curve],
        [p.values["classified"][1] for p in curve],
        color=TEAL,
        lw=1.55,
        zorder=2,
    )
    anchors, whiskers = [], []
    for p in points:
        if not p.label:
            continue
        x0, x, x1 = p.values[metric]
        y0, y, y1 = p.values["classified"]
        color = INK if "fixed" in p.names else TEAL
        whiskers.extend([[(x0, y), (x1, y)], [(x, y0), (x, y1)]])
        ax.errorbar(
            x,
            y,
            xerr=[[x - x0], [x1 - x]],
            yerr=[[y - y0], [y1 - y]],
            fmt="o",
            color=color,
            mec="white",
            mew=0.55,
            ms=4.9 if compact else 5.6,
            elinewidth=0.85,
            capsize=2.6,
            zorder=4,
        )
        anchors.append((x, y, p.label, color))
    if label_size is None:
        label_size = 8.0 if compact else 9.4
    _labels(
        ax,
        anchors,
        whiskers,
        line.get_path().transformed(ax.transData),
        label_size,
        padding=1.2 if metric == "strategy_accuracy" else 3.2,
    )


def _figure(groups, labels):
    import matplotlib.pyplot as plt

    compact = len(groups) > 1
    rows, cols = (2, 2) if compact else (1, 1)
    fig, axes = plt.subplots(
        rows, cols, squeeze=False, figsize=(7.45, 6.8) if compact else (7.2, 4.7)
    )
    fig.subplots_adjust(
        left=0.137,
        right=0.975,
        top=0.791 if compact else 0.775,
        bottom=0.224 if compact else 0.292,
        wspace=0.18,
        hspace=0.37,
    )
    fig.text(
        0.032,
        0.964,
        "Modeled accuracy and classification without an ABG",
        fontsize=14.5,
        weight="bold",
        color=INK,
        va="top",
    )
    clinical_target = "Classification of PaCO₂ ≥45 mmHg"
    if not compact:
        clinical_target = f"{labels['all']}  ·  {clinical_target}"
    fig.text(0.034, 0.907, clinical_target, fontsize=10, color=INK, va="top")
    fig.text(
        0.034,
        0.862,
        "ABG if TcCO₂ is within the labeled range (mmHg) or outside 20–100 mmHg.",
        fontsize=9,
        color=INK,
        va="top",
    )

    shown = [p for points in groups.values() for p in points if p.caps or p.label]
    xmin = min(p.values["strategy_accuracy"][0 if p.label else 1] for p in shown)
    xmin = max(0, floor(xmin - 0.15))
    step = 1 if 100 - xmin <= 6 else max(2, 2 * ceil((100 - xmin) / 16))
    ymax = max(p.values["classified"][2 if p.label else 1] for p in shown)
    ymax = min(100, max(60, 20 * ceil((ymax + 2) / 20)))
    for i, ((group, points), ax) in enumerate(zip(groups.items(), axes.flat, strict=True)):
        ax.set(
            xlim=(xmin, 100.35),
            ylim=(-3, ymax + (9 if compact else 1)),
            yticks=np.arange(0, ymax + 1, 20),
        )
        ax.set_xticks(np.arange(100, xmin - 0.01, -step)[::-1])
        ax.tick_params(
            length=2.8,
            pad=3,
            labelsize=8 if compact else 9,
            colors=INK,
            labelleft=i % cols == 0,
        )
        ax.spines[["right", "top"]].set_visible(False)
        for edge in ("left", "bottom"):
            ax.spines[edge].set_color("#8B9FA3")
            ax.spines[edge].set_linewidth(0.7)
        ax.grid(axis="y", lw=0.6, color="#DAE2E3")
        ax.set_axisbelow(True)
        if compact:
            ax.set_title(labels[group], loc="left", fontsize=9.8, weight="bold", color=INK, pad=7)
        _panel(ax, points, compact)

    fig.text(
        0.051,
        (axes[0, 0].get_position().y1 + axes[-1, 0].get_position().y0) / 2,
        "Testing occasions classified\nwithout an ABG (%)",
        ha="center",
        va="center",
        rotation=90,
        color=INK,
        fontsize=9.5 if compact else 10.6,
    )
    fig.text(
        0.55,
        axes[-1, 0].get_position().y0 - (0.064 if compact else 0.086),
        "Overall accuracy in ABG-tested patients\nselected for hypercapnia risk (%)",
        ha="center",
        va="center",
        color=INK,
        fontsize=10,
    )
    fig.text(
        0.034,
        0.026 if compact else 0.029,
        "Each cap is the maximum modeled chance of a wrong call at a display classified without an ABG.\n"
        "The same cap applies to negative and positive calls. Bars show pointwise 95% credible intervals.\n"
        "Overall accuracy assumes that ABGs classify referred occasions correctly.",
        va="bottom",
        color=INK,
        fontsize=8.0,
        linespacing=1.45,
    )
    return fig


def _frontier_panel(ax, points, compact):
    curve = [p for p in points if p.on_frontier]
    [line] = ax.plot(
        [p.weighted_errors for p in curve],
        [p.classified for p in curve],
        color=TEAL,
        lw=1.55,
        zorder=2,
    )
    anchors, whiskers = [], []
    for p in points:
        if not p.label:
            continue
        x, y = p.weighted_errors, p.classified
        x0, x1 = p.weighted_error_interval
        y0, y1 = p.classified_interval
        color = INK if p.fixed_comparator else TEAL
        # Equal-tail credible intervals need not contain the posterior mean.
        whiskers.extend([[(x0, y), (x1, y)], [(x, y0), (x, y1)]])
        ax.plot([x0, x1], [y, y], marker="|", ms=5.2, lw=0.85, color=color, zorder=3)
        ax.plot([x, x], [y0, y1], marker="_", ms=5.2, lw=0.85, color=color, zorder=3)
        ax.plot(
            x,
            y,
            "o",
            color=color,
            mec="white",
            mew=0.55,
            ms=4.9 if compact else 5.6,
            zorder=4,
        )
        anchors.append((x, y, p.label, color))
    _labels(
        ax,
        anchors,
        whiskers,
        line.get_path().transformed(ax.transData),
        8.8 if compact else 9.2,
        padding=3.2,
    )


def _weighted_figure(points, metrics, *, frontiers=None):
    import matplotlib.pyplot as plt

    paired = len(metrics) == 2
    fig, axes = plt.subplots(
        1, len(metrics), squeeze=False, figsize=(8.8, 4.9) if paired else (7.2, 4.7)
    )
    fig.subplots_adjust(left=0.12, right=0.975, top=0.69, bottom=0.25, wspace=0.17)
    fig.text(
        0.032,
        0.965,
        "Optimized TcCO₂ referral bands at matched ABG use"
        if frontiers
        else "Modeled referral tradeoffs with unequal error weights",
        fontsize=14,
        weight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        0.034,
        0.902,
        "All settings  ·  Classification of PaCO₂ ≥45 mmHg",
        fontsize=10,
        color=INK,
        va="top",
    )
    fig.text(
        0.034,
        0.849,
        "ABG if TcCO₂ is within the labeled range (mmHg) or outside 20–100 mmHg.",
        fontsize=9.4,
        color=INK,
        va="top",
    )

    if frontiers:
        shown = [p for panel in frontiers.values() for p in panel if p.label]
        xmax = ceil(max(max(p.weighted_errors, p.weighted_error_interval[1]) for p in shown))
        ymax = max(max(p.classified, p.classified_interval[1]) for p in shown)
    else:
        shown = [p for p in points if p.label]
        xmax = ceil(max(p.values[m][2] for m in WEIGHTED_METRICS for p in shown))
        ymax = max(p.values["classified"][2] for p in shown)
    ymax = min(100, max(60, 20 * ceil((ymax + 2) / 20)))
    step = max(1, ceil(xmax / 9))
    for ax, metric in zip(axes.flat, metrics, strict=True):
        false_negative, false_positive = WEIGHTED_METRICS[metric]
        if false_negative > false_positive:
            letter, title = "A", "False negatives count 3×"
        else:
            letter, title = "B", "False positives count 3×"
        ax.set_title(
            f"{letter}  {title}" if paired else title,
            loc="left",
            fontsize=10.4,
            weight="bold",
            color=INK,
            pad=8,
        )
        ax.set(
            xlim=(xmax + 0.18, -0.24),
            ylim=(-3, ymax + 6),
            xticks=np.arange(0, xmax + 1, step),
            yticks=np.arange(0, ymax + 1, 20),
        )
        ax.tick_params(length=2.8, pad=3, labelsize=9, colors=INK, labelleft=ax is axes[0, 0])
        ax.spines[["right", "top"]].set_visible(False)
        for edge in ("left", "bottom"):
            ax.spines[edge].set_color("#8B9FA3")
            ax.spines[edge].set_linewidth(0.7)
        ax.grid(axis="y", lw=0.6, color="#DAE2E3")
        ax.set_axisbelow(True)
        if frontiers:
            _frontier_panel(ax, frontiers[metric], compact=paired)
        else:
            _panel(ax, points, compact=paired, metric=metric, label_size=9.2)

    note = (
        "Labels give the TcCO₂ band and its ABG ceiling (ABGs per 100 eligible occasions).\n"
        "Dots show posterior means. Bars show pointwise 95% credible intervals."
        if frontiers
        else "Each cap is the maximum modeled chance of a wrong call at a classified display.\n"
        "The same cap applies to both call types. Bars show pointwise 95% credible intervals."
    )
    fig.text(
        0.047,
        0.47,
        "Testing occasions classified\nwithout an ABG (%)",
        ha="center",
        va="center",
        rotation=90,
        color=INK,
        fontsize=10,
    )
    fig.text(
        0.547,
        0.164,
        "Weighted errors per 100 eligible testing occasions",
        ha="center",
        va="center",
        color=INK,
        fontsize=10.4,
    )
    fig.text(
        0.034,
        0.031,
        note,
        fontsize=9.1,
        linespacing=1.45,
        color=INK,
        va="bottom",
    )
    return fig


def export_figures(groups, labels, output, *, weighted_points=(), frontiers=None, synthetic=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": False}
    ):
        figures = [
            (name, _figure(data, labels))
            for name, data in (
                ("figure-3", {"all": groups["all"]}),
                ("supplementary-figure-6", groups),
            )
        ]
        if weighted_points:
            for name, metrics in (
                ("weighted-fn-three", ("weighted_fn_three",)),
                ("weighted-fp-three", ("weighted_fp_three",)),
                ("weighted-referral", tuple(WEIGHTED_METRICS)),
            ):
                figures.append((name, _weighted_figure(weighted_points, metrics)))
        if frontiers:
            for name, metrics in (
                ("weighted-fn-three-frontier", ("weighted_fn_three",)),
                ("weighted-fp-three-frontier", ("weighted_fp_three",)),
                ("weighted-referral-frontiers", tuple(WEIGHTED_METRICS)),
            ):
                figures.append((name, _weighted_figure((), metrics, frontiers=frontiers)))
        for name, fig in figures:
            try:
                if synthetic:
                    fig.text(0.01, 0.01, "Synthetic fixture", fontsize=8)
                fig.savefig(
                    output / (name + ".pdf"), metadata={"CreationDate": None}, facecolor="white"
                )
                fig.savefig(output / (name + ".png"), dpi=320, facecolor="white")
            finally:
                plt.close(fig)
