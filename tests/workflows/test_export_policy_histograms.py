"""A tail can be routed to ABG, assigned to the wrong arterial class, or lost.

These two draws also expose switches between paired draws that preserve every
released marginal interval. The manuscript headers must keep each class attached
to its own numeric cells in both structured and transcribed tables.
"""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/manuscript"))
    import export_policy_histograms

    return export_policy_histograms


def two_draws():
    joint = np.zeros((4, 2, 2, 83))
    # Per 100. The first and last positions are the two unbounded tails.
    for draw, classes in enumerate(
        (
            ([4, 8, 10, 16, 5, 4, 3], [1, 2, 4, 13, 14, 9, 7]),
            ([2, 10, 12, 12, 6, 3, 5], [3, 1, 7, 10, 12, 12, 5]),
        )
    ):
        for arterial_class, counts in enumerate(classes):
            joint[:, draw, arterial_class, np.array([19, 34, 39, 45, 51, 56, 101]) - 19] = (
                np.array(counts) / 100
            )
    return joint


def test_export_replays_six_counts_and_explicit_comparator(exporter):
    joint = two_draws()
    for cuts, all_abg, expected in (
        ((19, 101), False, ([4, 2], [1, 3], [7, 5], [3, 5], [42, 42], [43, 43])),
        ((19, 101), True, ([0, 0], [0, 0], [0, 0], [0, 0], [50, 50], [50, 50])),
        ((39, 51), False, ([22, 24], [7, 11], [30, 29], [12, 14], [13, 10], [16, 12])),
    ):
        active, previous = exporter.audited_draws(joint, cuts, all_abg=all_abg)
        for key, target in zip(
            ("TN", "FN", "TP", "FP", "ABG_positive", "ABG_negative"), expected, strict=True
        ):
            np.testing.assert_allclose(active[key] * 100, np.tile(target, (4, 1)), atol=1e-12)
        previous_referrals = (44, 37) if cuts == (39, 51) else (100, 100)
        np.testing.assert_allclose(previous["referral"] * 100, np.tile(previous_referrals, (4, 1)))


def test_export_rejects_mismatched_draws_even_when_quantiles_match(monkeypatch, exporter):
    calculate = exporter.evaluate_band_policy

    def reverse_draws(*args, **kwargs):
        return {k: v[:, ::-1] for k, v in calculate(*args, **kwargs).items()}

    monkeypatch.setattr(exporter, "evaluate_band_policy", reverse_draws)
    with pytest.raises(ValueError, match="draw"):
        exporter.audited_draws(two_draws(), (39, 51), all_abg=False)


def test_export_rejects_columns_swapped_in_both_table_renditions(exporter, tmp_path):
    columns = ["Population", "True-negative calls", "True-positive calls"]
    transposed = [columns[0], columns[2], columns[1]]
    rows = [["Population A", "8.00", "40.00"]]
    tables = {
        "table-1": {"source_kind": "empirical", "sections": [{"columns": transposed, "rows": rows}]}
    }
    (tmp_path / "table-1.md").write_text(
        "\n".join("| " + " | ".join(row) + " |" for row in [transposed, ["---"] * 3, *rows])
    )
    with pytest.raises(ValueError, match="table-1"):
        exporter.check_table(tmp_path, tables, "table-1", columns, rows)
