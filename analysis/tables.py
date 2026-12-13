"""Compose current exhibits from computed results and the named reviewed evidence tables."""

import csv
import re

from private_inputs import digest, require_digest
from referral_inputs import GROUPS

from analysis.inputs import ROOT, read
from analysis.policies import METRICS, policy_label
from tcco2_accuracy.pages_prediction import GROUPS as FIT
from tcco2_accuracy.reporting.referral_tradeoffs import band, interval, ratio_text

UNITS = (
    "Values are posterior medians (pointwise 95% credible intervals) per 100 eligible, "
    "patient-weighted ABG-tested occasions with a usable TcCO₂. Each selective policy obtains "
    "an arterial blood gas (ABG) within the stated interval, calls every lower display negative "
    "and calls every higher display positive. A positive call predicts PaCO₂ ≥45 mmHg. "
    "An ABG resolves arterial status in the model. ABGs potentially averted are relative to "
    "testing everyone. The four direct-call outcomes and the two ABG outcomes sum to 100 in "
    "each draw. Their separately reported medians can sum to a different total."
)
CAP_NOTE = (
    " The exploratory wrong-call caps apply to classified displays from 20 to 100 mmHg. "
    "The same direct-call rule extends below 20 and above 100 mmHg."
)


def section(title, headers, rows):
    if any(len(row) != len(headers) for row in rows) or not rows:
        raise ValueError(f"Empty or malformed table: {title}")
    return dict(title=title, columns=headers, rows=rows)


def policy_section(results, groups):
    rows = []
    for g in groups:
        for name, p in results[g]["policies"].items():
            rows.append(
                [
                    GROUPS[g],
                    policy_label(name, p),
                    "Every reading" if name == "all_abg" else band(p["cuts"]),
                    *[interval(p[m], p["places"][m]) for m in METRICS],
                ]
            )
    return section(
        "ABG confirmation by whole-number TcCO₂ display",
        [
            "Population",
            "Policy",
            "TcCO₂ for ABG (mmHg, inclusive)",
            "Receives ABG",
            "ABGs potentially averted",
            "Missed PaCO₂ ≥45",
            "False-positive calls",
            "True-negative calls",
            "True-positive calls",
            "ABG with PaCO₂ ≥45",
            "ABG with PaCO₂ <45",
        ],
        rows,
    )


def approved_text(name, receipts):
    rel = "works-in-progress/" + name
    path = ROOT / rel
    checked = digest(path)
    if (
        checked
        not in read(ROOT / "docs/data_release_contract.json")["manuscript_wip"]["reviewed"][rel]
    ):
        raise ValueError(f"Unreviewed source exhibit: {name}")
    receipts[rel] = checked
    return path.read_text()


def md_section(text, heading):
    return text.split("## " + heading + "\n", 1)[1].split("\n## ", 1)[0].strip()


def md_tables(text, heading=None):
    if heading:
        text = md_section(text, heading)
    blocks = re.findall(r"(?m)(?:^\|[^\n]+\|$\n?)+", text)
    result = []
    for block in blocks:
        header, divider, *rows = [
            [c.strip() for c in line.strip("|").split("|")] for line in block.splitlines()
        ]
        if len(header) != len(divider) or any(c.strip("-: ") for c in divider):
            raise ValueError("Invalid source table header")
        result.append((header, rows))
    return result


def selected(title, table, keep, count):
    headers, rows = table
    subset = [row for row in rows if keep(row)]
    if len(subset) != count:
        raise ValueError(f"Unexpected number of reviewed rows: {title}")
    return section(title, headers, subset)


def supporting_tables(inputs):
    receipts = inputs.receipts.setdefault("source_exhibits", {})
    population = approved_text("cohort-and-prediction.md", receipts)
    sensitivity = approved_text("manuscript-aggregate-tables.md", receipts)
    encounter = approved_text("encounter-selection.md", receipts)
    flow, chars, priors, _ = md_tables(population)
    for g, row in zip(GROUPS, flow[1], strict=True):
        actual = inputs.cohort[g]["flow"]
        if [int(c.replace(",", "")) for c in row[1:]] != actual["eligible"] + actual["weighted"][
            1:
        ]:
            raise ValueError("Published population flow differs from the reviewed cohort")
    s1 = [
        section(
            "Ordered eligibility screens in the archived pooled population",
            *md_tables(encounter, "Ordered archived-cohort flow")[0],
        ),
        section("Patients, encounters and arterial result records", *flow),
        section("First-day characteristics, among nonmissing records", *chars),
        section("Arterial distribution before observing TcCO₂", *priors),
    ]

    ledger = ROOT / "models/future_setting/source_ledger.csv"
    summary = ROOT / "models/pages/summary.json"
    require_digest(summary, "516d4cbc5aca680367ca572e6696b7d827ac22918abe8a6fd467bd891bb17235")
    receipts["models/pages/summary.json"] = digest(summary)
    with ledger.open() as f:
        units = list(csv.DictReader(f))
    fits = read(summary)
    rows = []
    for group, fit in FIT.items():
        evidence = [r for r in units if r["status"] == "cleared" and fit in r["strata"].split("|")]
        s = fits[fit]
        # The later Simon adjudication affected only the overall fit. The other
        # three reviewed posteriors identify the earlier ledger revision.
        fitted_ledger = (
            digest(ledger)
            if fit == "main"
            else "19e272f4203f32554828f7216cefb183061a59fef13cb7362c4ac976c8b7ef25"
        )
        if (
            s["ledger"] != fitted_ledger
            or s["posterior"] != inputs.release["fits"][group]["reference_posterior"]
        ):
            raise ValueError("Agreement summary differs from the adjudicated fit")
        [prediction] = [
            v
            for v in s["intervals"]
            if (v["method"], v["quantity_type"])
            == ("hierarchical", "posterior_predictive_disagreement")
        ]
        if prediction["input_revision"] != fitted_ledger:
            raise ValueError("Interval and fit use different ledger revisions")
        inputs.receipts["settings"][group]["agreement_summary_ledger"] = fitted_ledger
        rows.append(
            [
                GROUPS[group],
                fit,
                str(len({r["analysis_unit_id"] for r in evidence})),
                str(len({r["publication_id"] for r in evidence})),
                f"{prediction['lower']:+.1f} to {prediction['upper']:+.1f}",
            ]
        )
    with inputs.endpoint.open() as f:
        [hist] = csv.DictReader(f, delimiter="\t")
    spec = read(ROOT / "models/future_setting/specification.json")
    if (hist["method"], hist["rows"], hist["sha256"]) != (
        "tipton_shuster_dl_eq4_12_v1",
        "75",
        spec["figshare_rdata_sha256"],
    ):
        raise ValueError("Historical endpoint result is not the reviewed 75-row Eq. 4.12 replay")
    s2 = [
        section(
            "Comparable new setting, one paired difference",
            [
                "Target",
                "Agreement fit",
                "Adjudicated units",
                "Publications",
                "95% prediction interval (mmHg)",
            ],
            rows,
        ),
        section(
            "Historical two-SD reference endpoints on 75 archived summaries",
            ["Endpoint", "Estimate (mmHg)", "Approximate 95% endpoint CI (mmHg)"],
            [
                [
                    side.title(),
                    f"{float(hist[side]):+.2f}",
                    f"{float(hist[side + '_ci_low']):+.2f} to {float(hist[side + '_ci_high']):+.2f}",
                ]
                for side in ("lower", "upper")
            ],
        ),
    ]
    transport = md_tables(sensitivity, "Arterial population and agreement fit")[0]
    sparse = md_tables(sensitivity, "Four-unit ambulatory evidence")[2]
    codes = md_tables(sensitivity, "Reference-code check at three readings")[1]
    selection_note, selection_table = md_section(
        encounter, "Change with setting-first selection at 47 mmHg"
    ).split("\n\n", 1)
    [selection] = md_tables(selection_table)
    s3 = [
        selected(
            "TcCO₂ 47 mmHg, changing the agreement fit with the pooled prior or the arterial population with the overall fit",
            transport,
            lambda r: (r[0] == "All settings" or r[1] == "Overall") and r[2] == "47",
            7,
        ),
        section(
            "Ambulatory ranges across four leave-one-study-out fits and one narrower heterogeneity prior",
            *sparse,
        ),
        selected(
            "Ordinary arterial code alone minus both primary codes, pooled differences",
            codes,
            lambda r: r[0] == "All settings",
            3,
        )
        | {
            "note": "We subtracted the unrounded both-code estimate from the unrounded "
            "ordinary-code-only estimate, then rounded the difference."
        },
        section("Setting-first minus archived encounter selection at TcCO₂ 47 mmHg", *selection)
        | {"note": selection_note},
    ]
    return s1, s2, s3


def build(results, inputs):
    comparisons = results["all"]["comparisons"]
    rows = []
    for c in comparisons:
        r = c["abgs_per_error_avoided"]
        expected = r["ratio_of_expected_counts"]
        rows.append(
            [
                c["direction"].capitalize(),
                interval(c["extra_referrals_per_100"]["median_cri"]),
                interval(c["avoided_errors_per_100"]["median_cri"]),
                ratio_text(r),
                f"{expected['value']:.1f}" if expected["value"] is not None else expected["status"],
            ]
        )
    s4 = [
        policy_section(results, GROUPS),
        section(
            "All settings, tighten one display-level wrong-call cap from 10% to 5% with the opposite cap fixed at 5%",
            [
                "Call tightened",
                "Extra ABGs per 100",
                "Errors avoided per 100",
                "Additional ABGs per error avoided (paired)",
                "Ratio of posterior means",
            ],
            rows,
        ),
    ]
    synthetic = inputs is None
    if synthetic:
        note = section(
            "Fixture scope",
            ["Evidence"],
            [
                [
                    "Clinical cohort, agreement and transport estimates are available only for the empirical build."
                ]
            ],
        )
        s1, s2, s3 = [note], [note], [note]
    else:
        s1, s2, s3 = supporting_tables(inputs)
    return {
        key: dict(
            title=title,
            notes=notes,
            sections=parts,
            source_kind="synthetic" if synthetic else "empirical",
        )
        for key, title, notes, parts in [
            (
                "table-1",
                "All settings referral policies",
                UNITS + CAP_NOTE,
                [policy_section(results, ["all"])],
            ),
            (
                "table-s1",
                "Eligible population and first-day weighting",
                "Each patient contributes total weight one across eligible first-day arterial records in each target. All settings is indexed separately. Settings can overlap. Specimen identity and intraday order are unavailable.",
                s1,
            ),
            (
                "table-s2",
                "Source studies and agreement",
                "Differences are PaCO₂ minus TcCO₂. The joint model accounts for variation in bias and within-study variance across settings, with the ledger's repeated-measure adjustments. Historical endpoints use a pooled geometric mean within-study variance. Their separate nominal intervals use the direct-scale DL variance (Eq. 4.12), diagonal delta method and t with 74 degrees of freedom. The historical 76-row union has separate membership.",
                s2,
            ),
            (
                "table-s3",
                "Transport and population sensitivity",
                "Saved contrasts at the indicated readings. The reason-first reconstruction reproduced archived membership. Changes in probability are percentage points. These checks address assumptions within the source evidence. Calibration and predictive coverage in a new patient cohort remain unmeasured.",
                s3,
            ),
            (
                "table-s4",
                "Referral across settings and paired changes in pooled policies",
                UNITS
                + CAP_NOTE
                + " The negative-call comparison counts missed cases avoided. The positive-call comparison counts false-positive calls avoided. Ratios are computed within common posterior draws.",
                s4,
            ),
        ]
    }


def markdown(table):
    label = "Synthetic fixture · " if table["source_kind"] == "synthetic" else ""
    lines = ["# " + label + table["title"], "", table["notes"], ""]
    for part in table["sections"]:
        lines.extend(["## " + part["title"], ""])
        if "note" in part:
            lines.extend([part["note"], ""])
        for row in (part["columns"], ["---"] * len(part["columns"]), *part["rows"]):
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)
