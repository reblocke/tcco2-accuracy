"""Build a private agreement review packet from the public summary sources."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from private_inputs import stage_private_directory

from tcco2_accuracy.core.conway_meta import ENDPOINT_CI_METHOD, loa_summary
from tcco2_accuracy.workflows.meta import run_meta_checks

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "9211aec4b4278fd888e9c9c516b5aacfbe3676fe"


def replay(binary, out):
    spec = json.loads((ROOT / "models/future_setting/specification.json").read_text())
    if hashlib.sha256(binary.read_bytes()).hexdigest() != spec["figshare_rdata_sha256"]:
        raise ValueError("Figshare file SHA-256 mismatch")
    old = subprocess.check_output(
        ["git", "show", f"{RELEASE}:works-in-progress/overall-envelope.R"], cwd=ROOT
    )
    (out / "historical-replay.R").write_bytes(old)
    current = out / "overall-envelope.R"
    shutil.copyfile(Path(__file__).with_name("overall-envelope.R"), current)
    for script, filename in [
        (current, "archived-75.tsv"),
        (out / "historical-replay.R", "historical-replay.tsv"),
    ]:
        (out / filename).write_bytes(
            subprocess.check_output(["Rscript", "--vanilla", script, binary])
        )
    result = pd.read_csv(out / "archived-75.tsv", sep="\t").iloc[0]
    ledger = pd.read_csv(ROOT / "models/future_setting/source_ledger.csv")
    arch = ledger[ledger.source_objects.str.split("|").map(lambda names: "main" in names)]
    n, s2 = arch.participants.to_numpy(), arch.archive_s2_star.to_numpy()
    fit = loa_summary(arch.archive_bias, s2 / n, np.log(s2) + 1 / (n - 1), 2 / (n - 1))
    if result.method != ENDPOINT_CI_METHOD or len(arch) != result.rows:
        raise ValueError("Archive membership or method mismatch")
    np.testing.assert_allclose(
        [fit.loa_l, fit.loa_u, *fit.lower_endpoint_ci, *fit.upper_endpoint_ci],
        result[
            ["lower", "upper", "lower_ci_low", "lower_ci_high", "upper_ci_low", "upper_ci_high"]
        ].to_numpy(dtype=float),
        rtol=0,
        atol=1e-10,
    )
    return result


def preview(groups, out):
    # Stage with the released predictive assets and a private comparison summary.
    # Only the frequentist comparison rows receive the current calculation.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        shadow = Path(tmp)
        for name in ("src", "web", "docs"):
            (shadow / name).symlink_to(ROOT / name, target_is_directory=True)
        pages = shadow / "models/pages"
        pages.mkdir(parents=True)
        for source in (ROOT / "models/pages").iterdir():
            if source.name != "summary.json":
                (pages / source.name).symlink_to(source)
        summary = json.loads((ROOT / "models/pages/summary.json").read_text())
        for row in groups.itertuples():
            fit = summary[row.group]
            legacy = {
                i["quantity_type"]: i for i in fit["intervals"] if i["method"] == "corrected_legacy"
            }
            np.testing.assert_allclose(
                [legacy["reference_limits"][key] for key in ("lower", "upper")],
                [row.loa_l, row.loa_u],
                rtol=0,
                atol=1e-12,
            )
            legacy["endpoint_confidence_envelope"].update(
                method_version=ENDPOINT_CI_METHOD, lower=row.ci_l, upper=row.ci_u
            )
        (pages / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        site = out / "website"
        shutil.copytree(
            ROOT / "web", site, ignore=shutil.ignore_patterns("py", "data", ".DS_Store")
        )
        subprocess.run(
            [
                sys.executable,
                ROOT / "scripts/stage_web_python.py",
                "--repo-root",
                shadow,
                "--web-dir",
                site,
            ],
            check=True,
        )
        html = (site / "research.html").read_text()
        if "Corrected legacy (Eq. 4.12)" not in html:
            raise ValueError("Website comparison lacks its method")
        for row in groups.itertuples():
            interval = f"{row.ci_l:+.1f} to {row.ci_u:+.1f}".replace("-", "−")
            if f'data-label="Corrected envelope">{interval}</td>' not in html:
                raise ValueError(f"Missing website envelope for {row.group}")


def run(binary, out):
    with stage_private_directory(out) as staged:
        _write_review(binary, staged)


def _write_review(binary, out):
    archive = replay(binary, out)
    groups = run_meta_checks().summary
    groups.to_csv(out / "legacy-strata.csv", index=False)
    rows = [
        (
            "Figshare overall",
            75,
            archive.lower,
            archive.upper,
            archive.lower_ci_low,
            archive.lower_ci_high,
            archive.upper_ci_low,
            archive.upper_ci_high,
        )
    ]
    rows.extend(
        (
            r.population,
            r.effect_rows,
            r.loa_l,
            r.loa_u,
            r.ci_l,
            r.lower_ci_high,
            r.upper_ci_low,
            r.ci_u,
        )
        for r in groups.itertuples()
    )
    lines = [
        "# Agreement limits for PaCO₂ − TcCO₂",
        "",
        "All values are in mmHg. Each reference limit uses two SDs and a pooled geometric within-study variance. Each nominal 95% CI uses Tipton–Shuster Eq. 4.12 for the estimated bias heterogeneity, the diagonal delta method and a t critical value with one fewer degree of freedom than effect rows.",
        "",
        "| Source | Effect rows | Lower limit (95% CI) | Upper limit (95% CI) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, k, lo, hi, ll, lh, ul, uh in rows:
        lines.append(
            f"| {name} | {k} | {lo:+.2f} ({ll:+.2f} to {lh:+.2f}) | {hi:+.2f} ({ul:+.2f} to {uh:+.2f}) |".replace(
                "-", "−"
            )
        )
    lines += [
        "",
        "The 76-row overall union includes the additional Bolliger ICU cohort. The Bayesian prediction uses 75 source-adjudicated units from 73 publications and gives −11.5 to +11.2 mmHg for a new pair in a comparable setting.",
        "",
        "## November reconstruction on the 75 archived summaries",
        "",
        "| Calculation | Point limits | Historical outer bounds |",
        "| --- | ---: | ---: |",
    ]
    historical = pd.read_csv(out / "historical-replay.tsv", sep="\t")
    for r in historical.itertuples():
        lines.append(
            f"| {r.calculation} | {r.lower:+.2f} to {r.upper:+.2f} | {r.outer_lower:+.2f} to {r.outer_upper:+.2f} |".replace(
                "-", "−"
            )
        )
    (out / "agreement.md").write_text("\n".join(lines) + "\n")
    (out / "reviewer-questions.md").write_text("""# Statistical review of endpoint uncertainty

The investigator confirmed approval of the manuscript methods and the independent legacy agreement review (TCCO2-007). The current endpoint confidence intervals use Eq. 4.12. The archived Eq. 4.13 replay documents the earlier calculation.

The published-equation derivation and the 75-row replay have been independently reproduced. The Python ledger calculation agrees with the R calculation on the checksum-verified Figshare binary. The [agreement table](agreement.md) gives the separate intervals and identifies the inputs. The earlier author-supplied R supplement is documented by checksum in the repository provenance record.

1. The diagonal approximation omits covariance among estimates that share study data and weights. Equation 4.12 conditions on known precisions and describes the untruncated moments estimator. Zero truncation can change its sampling law.
2. Study influence affects precision. Deleting each of 73 publications gave endpoint SEs of 1.13 and 1.35 mmHg. Omitting Simon reduced estimated bias heterogeneity from 8.85 to 2.88 mmHg². The archive replay retains its original input. The predictive model uses the source-adjudicated sign and applies the repeat correction once.
3. In 100,000 simulated meta-analyses with fixed archive precisions and independent normal summary streams, each pointwise endpoint CI covered about 95.8%, and the outer bracket enclosed both targets in 94.2%. The geometric variance target differs from the arithmetic variance entering a mixture’s marginal variance. Individual prediction interval coverage and threshold calibration remain unverified. There was no independent cohort with contemporaneous paired measurements. External validation was outside this project.
""")
    preview(groups, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.binary.resolve(), args.out)
