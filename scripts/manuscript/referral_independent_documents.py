"""Build private manuscript candidates from the audited packet and verified results.

Only selected body paragraphs, appended supplement blocks, relationships and
new media change. All other original ZIP parts retain their original bytes.
Native Word comparisons recover both predecessor and successor projections.
"""

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import os
import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree
from private_inputs import stage_private_directory
from referral_provenance import checked_results
from referral_quadrature import absolute_places

# The bundled Word runtime needs only NumPy and python-docx. Load the shared
# formatter without triggering the package's eager SciPy numerical imports.
REPORTING_SOURCE = (
    Path(__file__).resolve().parents[2] / "src/tcco2_accuracy/reporting/referral_tradeoffs.py"
)
_spec = importlib.util.spec_from_file_location("referral_formatting", REPORTING_SOURCE)
_formatting = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_formatting)
band, interval, unique_comparisons = (
    _formatting.band,
    _formatting.interval,
    _formatting.unique_comparisons,
)

PARENTS = {
    "letter": "c8ee443e5e6e170cfe359f8bfdb04bb4f140b00a322274a73ac7a74bc73da5e5",
    "original-research": "dd8b3843ddb174a9d7163c9c25ed37a75c529d520d3e2da2daac142a8760d5cf",
    "supplement": "9a80e4b90bb6f5b3e2bde34bad32cd0fb76d5ec57c733ad344d7ef77b0e61e4a",
}
NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
OLD_CAP_SENTENCE = "At a cap of 1%, 5% or 10%, a low or high display could classify PaCO₂ relative to 45 mmHg if its modeled probability of a wrong call met the cap."
INDEPENDENT_METHOD = "We crossed independent tolerances of 1%, 5% and 10% for negative and positive calls, giving nine policies per population. The negative-call tolerance limits the modeled chance of PaCO₂ ≥45 at each negative display; the positive-call tolerance limits the chance of PaCO₂ <45 at each positive display."
PAIRED_METHOD = "We held cutoffs fixed across posterior draws. At each fixed positive tolerance, we tightened the negative tolerance and divided the additional ABG referrals by missed cases avoided within each draw. We made the reciprocal comparison for false positives at fixed negative tolerance. We report median ratios and pointwise 95% credible intervals; ratios of posterior-mean counts are separate summaries."


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    return " ".join(text.split())


def visible(element):
    return "".join(element.xpath(".//w:t/text() | .//w:delText/text()", namespaces=NS))


def xml_bytes(root):
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def _text_run(text, properties=None, *, deleted=False):
    run = OxmlElement("w:r")
    if properties is not None:
        run.append(copy.deepcopy(properties))
    node = OxmlElement("w:delText" if deleted else "w:t")
    node.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    node.text = text
    run.append(node)
    return run


def _revision(tag, index):
    node = OxmlElement("w:" + tag)
    for key, value in {"id": str(index), "author": "Codex", "date": "2026-11-27T00:00:00Z"}.items():
        node.set(qn("w:" + key), value)
    return node


def _replace(paragraph, text, *, redline=False):
    old = visible(paragraph)
    if paragraph.xpath(
        ".//w:fldChar | .//w:instrText | .//w:drawing | .//w:ins | .//w:del | .//w:commentRangeStart",
        namespaces=NS,
    ):
        raise ValueError("Refusing to replace a paragraph with fields, figures or existing markup")
    props = paragraph.find("w:pPr", NS)
    run_props = paragraph.find("w:r/w:rPr", NS)
    run_props = copy.deepcopy(run_props)
    for node in list(paragraph):
        if node is not props:
            paragraph.remove(node)
    if not redline:
        paragraph.append(_text_run(text, run_props))
        return
    before, after = re.findall(r"\S+\s*", old), re.findall(r"\S+\s*", text)
    for index, (tag, a, b, c, d) in enumerate(
        SequenceMatcher(a=before, b=after, autojunk=False).get_opcodes()
    ):
        if tag == "equal":
            paragraph.append(_text_run("".join(after[c:d]), run_props))
        else:
            if a < b:
                deleted = _revision("del", 2 * index)
                deleted.append(_text_run("".join(before[a:b]), run_props, deleted=True))
                paragraph.append(deleted)
            if c < d:
                inserted = _revision("ins", 2 * index + 1)
                inserted.append(_text_run("".join(after[c:d]), run_props))
                paragraph.append(inserted)


def _comparison(report, direction):
    return next(
        c
        for c in report["comparisons"]
        if c["direction"] == direction
        and c["held_cap"] == 0.05
        and c["loose_cap"] == 0.1
        and c["strict_cap"] == 0.05
    )


def illustration(report, *, reciprocal=False):
    c = _comparison(report, "positive" if reciprocal else "negative")
    lo, med, hi = c["abgs_per_error_avoided"]["median_cri"]
    if any(v is None for v in (lo, med, hi)):
        raise ValueError("Chosen manuscript illustration requires a finite ratio")
    extra = c["extra_referrals_per_100"]["median_cri"][1]
    avoided = c["avoided_errors_per_100"]["median_cri"][1]
    if reciprocal:
        return f"At a fixed 5% negative-call tolerance, tightening the positive tolerance from 10% to 5% added {extra:.2f} ABGs and avoided {avoided:.2f} false positives per 100, or {med:.1f} additional ABGs per false positive avoided (95% credible interval {lo:.1f}–{hi:.1f})."
    start = next(p for p in report["policies"] if p["id"] == c["from_policy"])
    end = next(p for p in report["policies"] if p["id"] == c["to_policy"])
    return f"In All settings, holding the positive-call tolerance at 5% and tightening the negative tolerance from 10% to 5% expanded the on-grid ABG band from {band(start['cuts'])} to {band(end['cuts'])} mmHg. It added {extra:.2f} ABGs and avoided {avoided:.2f} missed cases per 100, or {med:.1f} additional ABGs per missed case avoided (95% credible interval {lo:.1f}–{hi:.1f})."


def _fixed_positive_cell(root):
    [caption] = [
        p
        for p in root.findall("w:body/w:p", NS)
        if visible(p).startswith("Supplementary Table 25C.")
    ]
    header, *rows = caption.getnext().findall("w:tr", NS)
    column = [visible(c) for c in header.findall("w:tc", NS)].index("Wrong among positive (%)")
    [fixed] = [r for r in rows if visible(r.find("w:tc", NS)) == "fixed"]
    [paragraph] = fixed.findall("w:tc", NS)[column].findall("w:p", NS)
    return paragraph


def _edits(root, stem, all_report):
    edits = []
    paragraphs = root.find("w:body", NS).findall("w:p", NS)
    selected = set()
    for index, paragraph in enumerate(paragraphs, 1):
        old = visible(paragraph)
        new = old
        if stem == "letter" and old.startswith("For a secondary analysis,"):
            new = "For a secondary post hoc analysis, we assumed a usable TcCO₂ rounded to whole mmHg. We crossed independent tolerances of 1%, 5% and 10% for negative and positive calls. These limit the modeled chance of PaCO₂ ≥45 at a negative display and PaCO₂ <45 at a positive display. We retained the three equal-tolerance policies and fixed 40–50 mmHg rule as references. All off-grid displays received an ABG, assumed timely and definitive. At fixed positive tolerance, we calculated additional referrals per missed case avoided within each posterior draw. We summarized ratios by their median and 95% credible interval."
            selected.add("methods")
        elif OLD_CAP_SENTENCE in old:
            new = old.replace(OLD_CAP_SENTENCE, INDEPENDENT_METHOD)
            if stem == "original-research":
                new += " " + PAIRED_METHOD
            selected.add("methods")
        elif old.startswith("Within the 20–100 mmHg display range,"):
            equal = next(
                p for p in all_report["policies"] if p["negative_cap"] == p["positive_cap"] == 0.05
            )
            intro, rest = old.split(" under the 5% policy", 1)
            new = (
                intro.rsplit(" at ", 1)[0]
                + f" at {band(equal['cuts'])} under equal 5% tolerances"
                + rest
                + " "
                + illustration(all_report)
            )
            if stem == "original-research":
                new += (
                    " "
                    + illustration(all_report, reciprocal=True)
                    + " Supplementary Tables 28–31 give the nine policies in each setting and their paired comparisons."
                )
            selected.add("results")
        if old.startswith("Figure 2. Who receives"):
            new = old.replace(
                "At each whole-number display",
                "The percentage policies use equal negative- and positive-call tolerances as reference cases. At each whole-number display",
                1,
            )
            selected.add("caption")
        if new != old:
            edits.append(
                {
                    "op": "replace_block_text",
                    "target": f"body.p{index:06d}",
                    "expected_hash": "sha256:" + digest(normalized(old).encode()),
                    "text": new,
                }
            )
    expected = {"methods"} if stem == "supplement" else {"methods", "results", "caption"}
    if selected != expected:
        raise ValueError(f"Missing or ambiguous manuscript anchors: {stem}: {selected}")
    if stem == "supplement":
        old = visible(_fixed_positive_cell(root))
        median, low, high = map(
            float, re.fullmatch(r"([\d.]+) \(([\d.]+)–([\d.]+)\)", old).groups()
        )
        edits.append(
            {
                "op": "replace_block_text",
                "target": "table25c.fixed.positive_wrong",
                "expected_hash": "sha256:" + digest(normalized(old).encode()),
                "text": interval(
                    [low, median, high], absolute_places("pft", "fixed", "positive_wrong")
                ),
            }
        )
    return edits


def _apply(root, edits, *, redline=False):
    paragraphs = root.find("w:body", NS).findall("w:p", NS)
    for edit in edits:
        if edit["target"] == "table25c.fixed.positive_wrong":
            paragraph = _fixed_positive_cell(root)
        else:
            paragraph = paragraphs[int(edit["target"].removeprefix("body.p")) - 1]
        if "sha256:" + digest(normalized(visible(paragraph)).encode()) != edit["expected_hash"]:
            raise ValueError("Manuscript block drifted before applying patch")
        _replace(paragraph, edit["text"], redline=redline)


def _paragraph(doc, text, *, heading=False, page=False):
    p = doc.add_paragraph(text, style="Heading 1" if heading else None)
    p.paragraph_format.line_spacing = 2
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.page_break_before = page
    p.paragraph_format.keep_with_next = heading
    for run in p.runs:
        run.font.color.rgb = RGBColor(0, 0, 0)
        if not heading:
            run.font.size = Pt(11)
    return p


def _table(doc, caption, headers, rows, widths):
    _paragraph(doc, caption, heading=True, page=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    for column, width in zip(table.columns, widths, strict=True):
        column.width = Inches(width)
    for values in [headers, *rows]:
        row = table.rows[0] if values is headers else table.add_row()
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if values is headers:
            trpr.append(OxmlElement("w:tblHeader"))
        for cell, value, width in zip(row.cells, values, widths, strict=True):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.text = value
            tcpr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for edge in ("top", "bottom", "left", "right"):
                node = OxmlElement("w:" + edge)
                node.set(qn("w:w"), "75")
                node.set(qn("w:type"), "dxa")
                margins.append(node)
            tcpr.append(margins)
            borders = OxmlElement("w:tcBorders")
            for edge in ("top", "bottom", "left", "right"):
                node = OxmlElement("w:" + edge)
                for key, val in (("val", "single"), ("sz", "4"), ("color", "D9D9D9")):
                    node.set(qn("w:" + key), val)
                borders.append(node)
            tcpr.append(borders)
            fill = OxmlElement("w:shd")
            fill.set(qn("w:fill"), "E7EEF4" if values is headers else "FFFFFF")
            tcpr.append(fill)
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 2
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.keep_with_next = False
                p.alignment = 1
                for run in p.runs:
                    run.font.size = Pt(10)
                    run.font.color.rgb = RGBColor(0, 0, 0)
                    run.bold = values is headers


def _supplement(doc, reports, results):
    _paragraph(doc, "Independent negative and positive call tolerances", heading=True, page=True)
    _paragraph(doc, INDEPENDENT_METHOD + " " + PAIRED_METHOD)
    _paragraph(
        doc,
        "This additional post hoc analysis reuses the certified cutoffs and authenticated saved draws. Equal tolerances remain reference cases. We evaluated 36 policies and 72 paired contrasts, including 10% to 5%, 5% to 1% and 10% to 1% changes at each fixed opposite tolerance. The opposite side's calls and errors were identical on every draw. Incremental referrals and errors avoided were also identical across the three choices of the held tolerance; tables therefore show each incremental comparison once.",
    )
    _paragraph(
        doc,
        "Undefined empty-region error rates and 0/0 tradeoffs are not applicable. Positive ABG burden with zero errors avoided is unbounded. Partially undefined ratio distributions are withheld; zero-benefit draws are never discarded. Credible intervals condition on the fixed arterial distributions. The tolerances are hypothetical, and these model estimates do not establish actual punctures avoided or clinical calibration.",
    )
    _paragraph(doc, illustration(reports[0]) + " " + illustration(reports[0], reciprocal=True))
    for number, report in enumerate(reports, 28):
        rows = [
            [
                f"{100 * p['negative_cap']:g}",
                f"{100 * p['positive_cap']:g}",
                band(p["cuts"]),
                *[interval(p["median_cri"][k]) for k in ("referral", "FN", "FP")],
            ]
            for p in report["policies"]
        ]
        _table(
            doc,
            f"Supplementary Table {number}A. Independent tolerances in {report['label']}",
            [
                "α− (%)",
                "α+ (%)",
                "On-grid ABG (mmHg)",
                "ABGs per 100",
                "FN per 100",
                "FP per 100",
            ],
            rows,
            [0.55, 0.55, 0.9, 1.5, 1.5, 1.5],
        )
        _paragraph(
            doc,
            "α− and α+ are the negative- and positive-call tolerances. Values are posterior medians (pointwise 95% credible intervals) per 100 eligible patient-weighted testing occasions. Negative-call tolerance bounds the chance of PaCO₂ ≥45 at each negative display; positive-call tolerance bounds the chance of PaCO₂ <45 at each positive display. These are display-risk tolerances, not whole-strategy FNR/FPR limits. Every off-grid display also receives an ABG. Equal-tolerance rows reproduce the reference policies.",
        )
        rows = []
        for direction in ("negative", "positive"):
            for c in unique_comparisons(report, direction):
                r = c["abgs_per_error_avoided"]
                expected = r["ratio_of_expected_counts"]
                expected_text = (
                    f"{expected['value']:.1f}"
                    if expected["status"] == "finite"
                    else "Unbounded"
                    if expected["status"] == "unbounded"
                    else "Not applicable"
                )
                rows.append(
                    [
                        "Negative (FN)" if direction == "negative" else "Positive (FP)",
                        f"{100 * c['loose_cap']:g}→{100 * c['strict_cap']:g}%",
                        interval(c["extra_referrals_per_100"]["median_cri"]),
                        interval(c["avoided_errors_per_100"]["median_cri"]),
                        interval(r["median_cri"], 1),
                        expected_text,
                    ]
                )
        _table(
            doc,
            f"Supplementary Table {number}B. Paired tradeoffs in {report['label']}",
            [
                "Tightened tolerance",
                "Change",
                "Extra ABGs per 100",
                "Errors avoided per 100",
                "ABGs per error avoided",
                "Ratio of means",
            ],
            rows,
            [0.8, 0.6, 1.35, 1.35, 1.45, 0.9],
        )
        _paragraph(
            doc,
            "The opposite tolerance is held fixed at 1%, 5% or 10%; increments are identical at all three levels. Entries are posterior medians (pointwise 95% credible intervals), except the final column divides posterior-mean incremental counts. Each paired ratio divides extra ABGs by errors avoided within the same draw. FN denotes missed PaCO₂ ≥45; FP denotes a positive call with PaCO₂ <45. Not applicable denotes 0/0; Unbounded denotes extra ABGs with zero errors avoided. A timely definitive ABG is assumed.",
        )
    for number, direction in enumerate(("negative", "positive"), 7):
        image = results / f"independent-referral-{direction}.png"
        p = _paragraph(doc, "", page=True)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(image), width=Inches(6.4))
        _paragraph(
            doc,
            f"Supplementary Figure {number}. Independent {direction}-call tolerances. Each series holds the opposite tolerance fixed; its three points vary the indicated tolerance. Counts are posterior means per 100 eligible patient-weighted testing occasions. FN denotes missed PaCO₂ ≥45 and FP denotes positive calls with PaCO₂ <45. Every off-grid display receives an ABG. Credible intervals for the paired tradeoffs appear in Supplementary Tables 28–31.",
        )


def _mark_inserted(block, counter):
    for paragraph in [block] if block.tag == qn("w:p") else block.findall(".//w:p", NS):
        props = paragraph.find("w:pPr", NS)
        if props is None:
            props = OxmlElement("w:pPr")
            paragraph.insert(0, props)
        runprops = props.find("w:rPr", NS)
        if runprops is None:
            runprops = OxmlElement("w:rPr")
            props.append(runprops)
        runprops.append(_revision("ins", counter))
        counter += 1
        for run in list(paragraph):
            if run.tag == qn("w:r"):
                wrapper = _revision("ins", counter)
                counter += 1
                paragraph.replace(run, wrapper)
                wrapper.append(run)
    if block.tag == qn("w:tbl"):
        for row in block.findall("w:tr", NS):
            props = row.find("w:trPr", NS)
            if props is None:
                props = OxmlElement("w:trPr")
                row.insert(0, props)
            props.append(_revision("ins", counter))
            counter += 1
    return counter


def _projection(data, *, accept=True):
    with ZipFile(io.BytesIO(data)) as package:
        root = etree.fromstring(package.read("word/document.xml"))
        relations = etree.fromstring(package.read("word/_rels/document.xml.rels"))
        targets = {
            r.get("Id"): "word/" + r.get("Target")
            for r in relations
            if r.get("Type", "").endswith("/image")
        }
        body = root.find("w:body", NS)
        if not accept:
            for p in list(body.findall("w:p", NS)):
                if p.find("w:pPr/w:rPr/w:ins", NS) is not None:
                    body.remove(p)
            for table in list(body.findall("w:tbl", NS)):
                for row in list(table.findall("w:tr", NS)):
                    if row.find("w:trPr/w:ins", NS) is not None:
                        table.remove(row)
                if not table.findall("w:tr", NS):
                    body.remove(table)
        for node in list(body.xpath(".//w:ins | .//w:del", namespaces=NS)):
            parent = node.getparent()
            if parent is None:
                continue
            keep = (node.tag == qn("w:ins")) == accept
            if keep:
                at = parent.index(node)
                for child in list(node):
                    parent.insert(at, child)
                    at += 1
            parent.remove(node)
        blocks = []
        for block in body:
            if block.tag == qn("w:sectPr"):
                continue
            pictures = [
                digest(package.read(targets[b.get(qn("r:embed"))]))
                for b in block.xpath(".//*[local-name()='blip']")
            ]
            if block.tag == qn("w:tbl"):
                cells = [
                    [normalized(visible(c)) for c in r.findall("w:tc", NS)]
                    for r in block.findall("w:tr", NS)
                ]
                blocks.append(("table", cells, pictures))
            else:
                blocks.append(("paragraph", normalized(visible(block)), pictures))
        return blocks


def _merge(source, edited, root, dest):
    with (
        ZipFile(io.BytesIO(source)) as old,
        ZipFile(io.BytesIO(edited)) as new,
        ZipFile(dest, "w", ZIP_DEFLATED) as output,
    ):
        for name in new.namelist():
            if name == "word/document.xml":
                data = xml_bytes(root)
            elif name == "word/_rels/document.xml.rels" or name not in old.namelist():
                data = new.read(name)
            else:
                data = old.read(name)
            # Use the fixed ZIP epoch and Unix metadata for reproducible file hashes.
            info = ZipInfo(name)
            info.create_system = 3
            output.writestr(info, data, compress_type=ZIP_DEFLATED)


def run(parents, results, output):
    with stage_private_directory(output) as staged:
        return _write_documents(parents, results, staged)


def _write_documents(parents, results, output):
    manifest_path = results / "manifest.json"
    manifest = checked_results(results, word_figures=True)
    if (
        digest(REPORTING_SOURCE.read_bytes())
        != manifest["producers"]["src/tcco2_accuracy/reporting/referral_tradeoffs.py"]
    ):
        raise ValueError("Shared report formatter differs from evaluated results")
    sources = {stem: (parents / f"{stem}.docx").read_bytes() for stem in PARENTS}
    for stem, data in sources.items():
        if digest(data) != PARENTS[stem]:
            raise ValueError(f"Audited manuscript parent differs: {stem}")
    reports = [
        json.loads((results / f"{group}-independent.json").read_bytes())
        for group in ("all", "icu", "ed_inp", "pft")
    ]
    receipts = {}
    for stem, source in sources.items():
        with ZipFile(io.BytesIO(source)) as z:
            root = etree.fromstring(z.read("word/document.xml"))
        old_count = len(root.find("w:body", NS)) - 1
        patch = {"version": 1, "edits": _edits(root, stem, reports[0])}
        clean_root, review_root = copy.deepcopy(root), copy.deepcopy(root)
        _apply(clean_root, patch["edits"])
        _apply(review_root, patch["edits"], redline=True)
        # Let python-docx build only the appended supplement blocks and images.
        intermediate = io.BytesIO()
        with ZipFile(io.BytesIO(source)) as old, ZipFile(intermediate, "w", ZIP_DEFLATED) as dest:
            for name in old.namelist():
                dest.writestr(
                    name, xml_bytes(clean_root) if name == "word/document.xml" else old.read(name)
                )
        doc = Document(io.BytesIO(intermediate.getvalue()))
        if stem == "supplement":
            _supplement(doc, reports, results)
        edited = io.BytesIO()
        doc.save(edited)
        with ZipFile(io.BytesIO(edited.getvalue())) as z:
            final_root = etree.fromstring(z.read("word/document.xml"))
        final_body, review_body = final_root.find("w:body", NS), review_root.find("w:body", NS)
        counter = 1000
        for block in list(final_body)[old_count:-1]:
            inserted = copy.deepcopy(block)
            counter = _mark_inserted(inserted, counter)
            review_body.insert(len(review_body) - 1, inserted)
        for revision_id, node in enumerate(
            review_root.xpath(".//w:ins | .//w:del", namespaces=NS), 1
        ):
            node.set(qn("w:id"), str(revision_id))
        clean, review = output / f"{stem}.docx", output / f"{stem}-review.docx"
        _merge(source, edited.getvalue(), final_root, clean)
        _merge(source, edited.getvalue(), review_root, review)
        if _projection(review.read_bytes(), accept=False) != _projection(source):
            raise ArithmeticError(f"Rejected comparison does not recover predecessor: {stem}")
        if _projection(review.read_bytes()) != _projection(clean.read_bytes()):
            raise ArithmeticError(f"Accepted comparison does not recover successor: {stem}")
        with ZipFile(io.BytesIO(source)) as old, ZipFile(clean) as new:
            preserved = [
                name
                for name in old.namelist()
                if name not in {"word/document.xml", "word/_rels/document.xml.rels"}
            ]
            if any(old.read(name) != new.read(name) for name in preserved):
                raise ArithmeticError("Unrelated manuscript package part changed")
        (output / f"{stem}-patch.json").write_text(
            json.dumps(patch, indent=2, ensure_ascii=False) + "\n"
        )
        paragraphs = [p.text for p in Document(clean).paragraphs]
        before_references = (
            paragraphs[: paragraphs.index("References")]
            if "References" in paragraphs
            else paragraphs
        )
        receipts[stem] = {
            "source_sha256": digest(source),
            "clean_sha256": digest(clean.read_bytes()),
            "review_sha256": digest(review.read_bytes()),
            "changed_blocks": [e["target"] for e in patch["edits"]],
            "preserved_original_parts": preserved,
            "appended_blocks": len(final_body) - 1 - old_count,
            "both_comparison_projections_verified": True,
            "words_before_references": sum(len(t.split()) for t in before_references),
            "all_paragraph_words": sum(len(t.split()) for t in paragraphs),
        }
    receipt = {
        "status": "PRIVATE MANUSCRIPT CANDIDATES; RENDER AND RELEASE REVIEW REQUIRED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "results_manifest_sha256": digest(manifest_path.read_bytes()),
        "producer_sha256": digest(Path(__file__).read_bytes()),
        "checks": {
            "both_comparison_projections": True,
            "untouched_original_parts": True,
            "verified_result_inputs": True,
        },
        "manuscripts": receipts,
        "preserved_december_comparison_sha256": digest(
            (parents / "letter-december-comparison.docx").read_bytes()
        )
        if (parents / "letter-december-comparison.docx").is_file()
        else None,
    }
    (output / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        "Three private clean manuscripts and immediate comparisons; both projections and original parts verified"
    )
    return receipt


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("parents", "results", "output"):
        parser.add_argument(argument, type=lambda s: Path(s).resolve())
    args = parser.parse_args()
    run(args.parents, args.results, args.output)
