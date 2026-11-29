"""Pareto selection of fixed display bands under a shared ABG referral ceiling."""

from dataclasses import dataclass

import numpy as np

from .referral_policy import DISPLAY, NO_NEGATIVE

TIE_PLACES = 12


@dataclass(frozen=True)
class ExpectedBand:
    cuts: tuple[int, int]
    referral: float
    fn: float
    fp: float

    def weighted_errors(self, weights):
        fn_weight, fp_weight = weights
        return fn_weight * self.fn + fp_weight * self.fp


def expected_bands(mean):
    """Enumerate disjoint negative prefixes and positive suffixes from joint bin mass."""
    mean = np.asarray(mean, dtype=float)
    if (
        mean.shape != (2, DISPLAY.size + 2)
        or not np.isfinite(mean).all()
        or np.any(mean < 0)
        or not np.isclose(mean.sum(), 1, rtol=0, atol=3e-13)
    ):
        raise ValueError(
            "Expected normalized arterial class mass on the display grid and both tails"
        )
    on_grid = mean[:, 1:-1]
    prefix = np.column_stack((np.zeros(2), on_grid.cumsum(axis=1)))
    suffix = np.column_stack((on_grid[:, ::-1].cumsum(axis=1)[:, ::-1], np.zeros(2)))
    left, right = np.triu_indices(DISPLAY.size + 1)
    referred = np.maximum(0, 1 - (prefix[:, left].sum(axis=0) + suffix[:, right].sum(axis=0)))
    bands = {}
    for n, p, abg, fn, fp in zip(
        left, right, referred, prefix[1, left], suffix[0, right], strict=True
    ):
        cuts = NO_NEGATIVE + int(n), NO_NEGATIVE + 1 + int(p)
        bands[cuts] = ExpectedBand(cuts, float(abg), float(fn), float(fp))
    return bands


def referral_frontier(bands, weights):
    """Order the budget optima from least to most referring."""
    if len(weights) != 2 or not np.isfinite(weights).all() or np.any(np.asarray(weights) <= 0):
        raise ValueError("Both error weights must be finite and positive")
    ranked = sorted(
        (
            (round(b.referral, TIE_PLACES), round(b.weighted_errors(weights), TIE_PLACES), b)
            for b in bands
        ),
        key=lambda row: (row[0], row[1], row[2].cuts),
    )
    frontier = []
    best = np.inf
    for _, loss, band in ranked:
        if loss < best:
            frontier.append(band)
            best = loss
    return frontier


def band_at_budget(frontier, budget):
    """Choose the minimum-loss band feasible at a posterior-mean referral ceiling."""
    if not np.isfinite(budget) or not 0 <= budget <= 1:
        raise ValueError("The referral budget must lie between zero and one")
    ceiling = round(budget, TIE_PLACES)
    for band in reversed(frontier):
        if round(band.referral, TIE_PLACES) <= ceiling:
            return band
    raise ValueError("No feasible band at the referral ceiling")
