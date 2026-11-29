"""Build clean and tracked agreement revisions from the verified private referral drafts."""

import argparse
import copy
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

from docx.oxml.ns import qn
from lxml import etree
from private_inputs import stage_private_directory
from referral_independent_documents import (
    NS,
    _projection,
    _replace,
    _text_run,
    digest,
    visible,
    xml_bytes,
)

PARENT_PARTS_SHA256 = {
    "letter": {"cc5dfa97c59f19c7e1c7ac0db33b575968c9bc5563df25f123431a7d969b6a27"},
    "original-research": {"519f15ee46670390b3c5bf50abdfc5c9ee911568aa5fcc02c4cb54babd302e45"},
    "supplement": {
        "41c9bc1c66f2a5695e768dbf3b92b2f045e47d833048c333410d6ff998851886",  # archived
        "b4da5eaf521dc94285dddfdfbfa5dd287dd6e8ba46dfa9714b7d961319774fb8",  # Table 25C at supported precision
    },
}


def package_parts_sha256(data):
    """Hash every member's name and uncompressed content in a stable order."""
    with ZipFile(io.BytesIO(data)) as package:
        parts = sorted((info.filename, digest(package.read(info))) for info in package.infolist())
    return digest(json.dumps(parts, separators=(",", ":")).encode("ascii"))


def number(value, places=2):
    return f"{float(value):+.{places}f}".replace("-", "−")


def edit(root, stem, archive, strata, redline):
    def replace_run(run, new):
        # Preserve surrounding runs, including native Word citation fields.
        holder = etree.Element(qn("w:p"))
        holder.append(copy.deepcopy(run))
        _replace(holder, new, redline=redline)
        if redline and visible(run).startswith(" ") and new.startswith(" "):
            holder.insert(0, _text_run(" ", run.find("w:rPr", NS)))
        parent = run.getparent()
        pos = parent.index(run)
        parent.remove(run)
        parent[pos:pos] = list(holder)

    def replace_start(start, new):
        runs = [r for r in root.iter(qn("w:r")) if visible(r).startswith(start)]
        if len(runs) != 1:
            raise ValueError(f"Expected one run starting with {start!r}")
        replace_run(runs[0], new)

    lo, hi, ll, lh, ul, uh = (
        number(archive[key])
        for key in (
            "lower",
            "upper",
            "lower_ci_low",
            "lower_ci_high",
            "upper_ci_low",
            "upper_ci_high",
        )
    )
    points = (
        "On the 75 archived summaries, correcting the log transformation widened the "
        "historical two-SD range from 14.0 mmHg (−7.1 to +6.9) to 20.0 mmHg (−10.1 to +9.9)."
    )
    prediction = (
        "The 75 source-adjudicated units from 73 publications gave a 95% prediction "
        "interval of −11.5 to +11.2 mmHg for one paired difference in a comparable new setting."
    )
    if stem == "letter":
        replace_start(" In Conway’s archived code", " " + points + " " + prediction)
    elif stem == "original-research":
        replace_start(
            " On the same 75 archived",
            " "
            + points
            + " These limits use the geometric mean within-study variance estimated by log pooling. "
            f"The outer bounds of separate nominal 95% endpoint confidence intervals were {ll} and {uh} mmHg "
            "(Tipton–Shuster Eq. 4.12, text accompanying Supplementary Table 2). " + prediction,
        )
    else:
        replace_start(
            "The envelope extends",
            "The corrected outer bounds use Tipton–Shuster Eq. 4.12. Each envelope joins the outward bounds of separate nominal 95% confidence intervals for the two reference limits. The final column predicts one paired difference in a comparable new setting.",
        )
        replace_start(
            "The overall Conway analysis used",
            "Conway’s archive contains 75 overall summaries from 73 publications. The 76-row legacy union adds the ICU-only Bolliger cohort. The Bayesian overall prediction uses 75 source-adjudicated units from 73 publications, including corrections to the signed bias and variance for Simon’s steady-state measurements.",
        )
        replace_start(
            "We reran the legacy analysis",
            f"Using Conway’s 75 archived summaries (Figshare v2, doi:10.6084/m9.figshare.6244058.v2), we estimated a lower limit of {lo} mmHg (nominal 95% CI {ll} to {lh}) and an upper limit of {hi} mmHg ({ul} to {uh}). The four rows below reproduce the November code audit on the same inputs.",
        )
        replace_start(
            "Supplementary Table 2. Effects",
            "Supplementary Table 2. Historical replay of the two code corrections on 75 archived summaries (mmHg)",
        )
        replace_start(
            "The endpoint variance uses",
            "The November replay used Eq. 4.13, an information approximation. Its variance-scale correction removes an extra squared-heterogeneity multiplier. For current endpoint CIs, Eq. 4.12 estimates the sampling variance of the DerSimonian–Laird heterogeneity estimate. The reference limits extend two SDs about the pooled bias using a geometric mean within-study variance. A mixture of settings can have different marginal quantiles.",
        )
        replace_start(
            "With both corrections,",
            f"Equation 4.12 gives a sampling variance of {float(archive['var_tau2']):.3f} mmHg⁴. In Eq. 4.16 the bias, log-variance and heterogeneity terms contribute 0.0883, 0.1516 and 0.3245 mmHg². The diagonal approximation omits their covariances. With 74 degrees of freedom, the endpoint SE of {float(archive['endpoint_se']):.4f} mmHg gives a margin of {float(archive['margin']):.3f} mmHg.",
        )
        replace_start(
            "The saved bootstrap",
            "Across 100,000 simulated meta-analyses with the archive’s study precisions fixed and independent Gaussian summary streams, each endpoint CI covered its target about 95.8% of the time. The outer bracket enclosed both endpoints in 94.2%. Deleting one publication at a time gave lower and upper endpoint SEs of 1.13 and 1.35 mmHg. Removing Simon reduced estimated bias heterogeneity from 8.85 to 2.88 mmHg². These deletions assess influence. Clinical predictive coverage requires paired observations in the intended settings.",
        )
        table = root.find("w:body/w:tbl", NS)
        for row, (group, name) in zip(
            table.findall("w:tr", NS)[1:],
            (
                ("main", "Overall"),
                ("icu", "ICU"),
                ("arf", "Acute respiratory failure"),
                ("lft", "Lung function"),
            ),
            strict=True,
        ):
            cells = row.findall("w:tc", NS)
            if visible(cells[0]) != name:
                raise ValueError("Unexpected agreement table row")
            record = strata[group]
            new = f"{float(record['ci_l']):.1f} to {float(record['ci_u']):.1f}"
            if visible(cells[4]) != new:
                [run] = cells[4].xpath(".//w:r[w:t]", namespaces=NS)
                replace_run(run, new)
    for index, node in enumerate(root.xpath(".//w:del | .//w:ins", namespaces=NS), 1):
        node.set(qn("w:id"), str(index))


def run(parents, tables, dest):
    with stage_private_directory(dest) as staged:
        _write_documents(parents, tables, staged)


def _write_documents(parents, tables, dest):
    with (tables / "archived-75.tsv").open() as f:
        [archive] = csv.DictReader(f, delimiter="\t")
    with (tables / "legacy-strata.csv").open() as f:
        strata = {row["group"]: row for row in csv.DictReader(f)}
    if archive["method"] != "tipton_shuster_dl_eq4_12_v1" or any(
        row["endpoint_ci_method"] != archive["method"] for row in strata.values()
    ):
        raise ValueError("Endpoint CI method mismatch")
    receipt = {}
    for stem, expected in PARENT_PARTS_SHA256.items():
        data = (parents / f"{stem}.docx").read_bytes()
        parent_hash = package_parts_sha256(data)
        if parent_hash not in expected:
            raise ValueError(f"Unrecognized manuscript predecessor: {stem}")
        clean, review = dest / f"{stem}.docx", dest / f"{stem}-review.docx"
        for path, redline in [(clean, False), (review, True)]:
            with ZipFile(io.BytesIO(data)) as source, ZipFile(path, "x") as out:
                root = etree.fromstring(source.read("word/document.xml"))
                edit(root, stem, archive, strata, redline)
                for info in source.infolist():
                    out.writestr(
                        info,
                        xml_bytes(root)
                        if info.filename == "word/document.xml"
                        else source.read(info),
                    )
        if _projection(review.read_bytes(), accept=False) != _projection(data) or _projection(
            review.read_bytes()
        ) != _projection(clean.read_bytes()):
            raise ValueError(f"Tracked revision failed round-trip: {stem}")
        receipt[stem] = dict(
            parent=digest(data),
            parent_parts_sha256=parent_hash,
            clean=digest(clean.read_bytes()),
            review=digest(review.read_bytes()),
        )
    (dest / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parents", "tables", "dest"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.parents, args.tables, args.dest)
