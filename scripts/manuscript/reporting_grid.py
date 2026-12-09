"""Reconcile the saved full-support curves with the independently audited reporting brackets."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from cache_private_grid import DRAWS, inputs, load
from exhibits import render
from private_inputs import digest, private_destination, require_digest
from qualified_grid import CERTIFICATES, check_splits, qualified_rows

from tcco2_accuracy.core.conditional_reporting import display_range
from tcco2_accuracy.workflows.private_chart import display_curves
from tcco2_accuracy.workflows.private_preview_html import private_viewer_html


def build(run, dest, *, curves):
    private_destination(dest)
    if not dest.is_relative_to(run):
        raise ValueError("Use a private output directory within the archived run")
    audit = run / "reporting-audit"
    check_splits(load(audit / "split-validation.json"), DRAWS)
    groups = {}
    for setting, n in DRAWS.items():
        _, receipt, a, w, screen = inputs(run, setting)
        cert = audit / f"{setting}-{n}-private-certificates.json"
        require_digest(cert, CERTIFICATES[setting])
        grid = load(screen / "precision.json")
        rows = []
        data = []
        # Every renderable export must agree with the independently cached likelihood.
        with np.load(dest / "cache" / (setting + ".npz")) as arr:
            if str(arr["posterior"]) != receipt["posterior_sha256"]:
                raise ValueError("Curve posterior mismatch")
            x, density = arr["x"], arr["density"]
        for t, q, p, report, like, mass in qualified_rows(a, w, x, density, grid, load(cert)):
            data.append(
                [
                    t,
                    *q,
                    *p,
                    *[display_range(v) for v in report["quantiles"]],
                    *[display_range(v, percent=True) for v in report["probabilities"]],
                ]
            )
            if curves:
                rows.append(
                    dict(
                        interval=q,
                        tails=p.tolist(),
                        report=report,
                        mass=mass.tolist(),
                        likelihood=(like / like.max()).tolist(),
                        display=display_curves(a, w, mass),
                    )
                )
        pd.DataFrame(
            data,
            columns=[
                "tc_mmhg",
                "lower",
                "median",
                "upper",
                "p_ge45",
                "p_ge52",
                "lower_display",
                "median_display",
                "upper_display",
                "p45_display",
                "p52_display",
            ],
        ).to_csv(dest / (setting + "-predictions.csv"), index=False)
        if curves:
            groups[setting] = dict(
                support=a.tolist(),
                prior=w.tolist(),
                posterior=receipt["posterior_sha256"],
                rows=rows,
            )
    render(run.parent, dest, grid=dest)
    if curves:
        doc = dict(
            version="conditional_lookup_private_chart_v2",
            method="future_setting_joint_v1",
            prior_uncertainty="fixed_empirical",
            source="trinetx",
            index_policy="equal_patient_weight_split_across_eligible_draws_on_first_testing_day",
            groups=groups,
        )
        chart = dest / "private-chart.json"
        tmp = dest / "private-chart.tmp"
        tmp.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
        tmp.replace(chart)
        (dest / "preview.html").write_text(private_viewer_html(digest(chart)))
    print("Checked all four settings and 81 readings per setting.", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--curves",
        action="store_true",
        help="Also write the private chart and viewer; all exports verify the cached likelihood",
    )
    args = parser.parse_args()
    build(args.run.resolve(), args.output.resolve(), curves=args.curves)
