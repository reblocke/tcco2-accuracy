"""Read reviewed pointwise probability bands and preserve endpoint-specific precision holds."""

import json
from pathlib import Path

import numpy as np
from private_inputs import digest

GRID = np.arange(20, 101)

SETTINGS = {
    "all": "All settings",
    "icu": "Critical Care Billing",
    "ed_inp": "ED / inpatient",
    "pft": "Ambulatory",
}


def read_checked(receipt, probabilities, checks, draws):
    data = {}
    for group, n in zip(SETTINGS, draws, strict=True):
        record = json.loads((checks / f"{group}-{n}.json").read_bytes())
        if (
            record["group"],
            record["posterior"],
            record["lookup"],
            record["draws_per_chain"],
            record["code"],
            record["selection_code"],
        ) != (
            group,
            receipt["fits"][group]["posterior"],
            receipt["lookup_sha256"],
            n,
            digest(Path(__file__).with_name("inverse_figure.py")),
            digest(Path(__file__).with_name("inverse_draws.py")),
        ):
            raise ValueError(f"Band receipt differs from the requested inputs for {group}")
        np.testing.assert_array_equal(record["readings"], GRID)
        p = np.asarray([probabilities[group][reading] for reading in GRID], dtype=float)
        mean, se = np.asarray(record["mean"]), np.asarray(record["mean_se"])
        if (
            mean.shape != p.shape
            or se.shape != p.shape
            or not np.isfinite([mean, se]).all()
            or np.any(se < 0)
            or np.any(abs(mean - p) > 6 * se + 2e-10)
        ):
            raise ValueError("Selected draws do not recover the full-draw threshold probability")
        edges = np.asarray(record["edges"])
        mask = np.asarray(record["qualified"], dtype=bool)
        mc = np.asarray(record["mc_radius"])
        quad = np.asarray(record["quadrature"])
        if (
            mc.shape != edges.shape
            or quad.shape != edges.shape
            or not (
                np.isfinite(mc).all()
                and np.isfinite(quad).all()
                and np.all(mc >= 0)
                and np.all(quad >= 0)
            )
        ):
            raise ValueError("Invalid endpoint precision evidence")
        np.testing.assert_array_equal(mask, (mc + quad <= 0.001) & (quad <= 0.0001))
        if (
            p.shape != (81, 2)
            or edges.shape != (81, 2, 2)
            or edges.shape != mask.shape
            or not np.isfinite(edges).all()
            or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))
            or np.any(p[:, 1] > p[:, 0])
            or np.any((edges < 0) | (edges > 1))
            or np.any(edges[:, :, 0] > edges[:, :, 1])
            or np.any(edges[:, 1] > edges[:, 0])
        ):
            raise ValueError("Invalid threshold probabilities or pointwise bands")
        data[group] = p, edges, mask
    return data
