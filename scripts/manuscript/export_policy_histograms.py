"""Verify and export both rounded-display policy candidates into an empty private directory."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import referral_inputs
from private_inputs import digest, require_digest, stage_private_directory
from referral_inputs import GROUPS, load_group, numerical_holds, validate_inputs
from referral_provenance import verify_inputs

from tcco2_accuracy.core.referral_policy import display_policy, evaluate_policy
from tcco2_accuracy.core.reflex_abg import evaluate_band_policy

ROOT = Path(referral_inputs.__file__).resolve().parents[2]
NAME = "reflex-abg-histograms.json"
POOLED = "pooled-reflex-abg.json"
# This Git tree retains the two v1 files and their release receipts after v2 promotion.
V1_RELEASE = "bf967c699684308a51547b9736964ca5d6cc2606"
PACKET_FILES = ("referral.json", "tables.json", "table-1.md", "table-s4.md")
POLICIES = {
    "abg_all": "all_abg",
    "cap_1": "1%",
    "cap_5": "5%",
    "cap_10": "10%",
    "cap_15": "15%",
    "fixed_40_50": "fixed",
    "fixed_35_55": "fixed_35_55",
}
FIXED = {"all_abg": (19, 101), "fixed": (39, 51), "fixed_35_55": (34, 56)}
OLD_METRICS = {
    "referrals": "referral",
    "averted": "efficiency",
    "misses": "FN",
    "falsePositives": "FP",
}
METRICS = OLD_METRICS | {
    "trueNegatives": "TN",
    "truePositives": "TP",
    "abgPositive": "ABG_positive",
    "abgNegative": "ABG_negative",
}
OUTCOME_COLUMNS = [
    "Receives ABG",
    "ABGs potentially averted",
    "Missed PaCO₂ ≥45",
    "False-positive calls",
]
OLD_COLUMNS = ["Population", "Policy", "On-grid TcCO₂ for ABG (mmHg, inclusive)", *OUTCOME_COLUMNS]
COLUMNS = [
    "Population",
    "Policy",
    "TcCO₂ for ABG (mmHg, inclusive)",
    *OUTCOME_COLUMNS,
    "True-negative calls",
    "True-positive calls",
    "ABG with PaCO₂ ≥45",
    "ABG with PaCO₂ <45",
]
# Positions 19 and 101 stand for all rounded displays below 20 and above 100.
DISPLAYS = np.arange(19, 102)
ON_GRID = (DISPLAYS >= 20) & (DISPLAYS <= 100)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )


def v1_assets():
    def archived(path):
        return subprocess.check_output(["git", "show", f"{V1_RELEASE}:{path}"], cwd=ROOT)

    contract = json.loads(archived("docs/data_release_contract.json"))
    assets, receipts = {}, {}
    for key in ("pooled_reflex_abg", "reflex_abg_histograms"):
        record = contract[key]
        raw = archived(record["source"])
        receipt = archived(record["receipt"])
        receipts[key] = json.loads(receipt)
        if (
            hashlib.sha256(raw).hexdigest() != record["sha256"]
            or hashlib.sha256(receipt).hexdigest() != record["receipt_sha256"]
            or receipts[key]["sha256"] != record["sha256"]
        ):
            raise ValueError(f"Archived {key} differs from its v1 release contract")
        assets[key] = json.loads(raw)
    pooled, histogram = assets["pooled_reflex_abg"], assets["reflex_abg_histograms"]
    revision = receipts["pooled_reflex_abg"]["source_revision"]
    if (
        pooled["version"] != "pooled_reflex_abg_v1"
        or histogram["version"] != "reflex_abg_histograms_v1"
        or histogram["pooled_policy_sha256"] != contract["pooled_reflex_abg"]["sha256"]
        or receipts["reflex_abg_histograms"]["source_revision"] != revision
    ):
        raise ValueError("Archived pooled and histogram releases differ in source or schema")
    return pooled, histogram, revision


def checked_packet(path):
    manifest = read(path / "manifest.json")
    if manifest["source_kind"] != "empirical":
        raise ValueError("Expected an empirical manuscript packet")
    for name in PACKET_FILES:
        require_digest(path / name, manifest["outputs"][name])
    return manifest, read(path / "referral.json"), read(path / "tables.json")


def check_table(packet, tables, document, columns, expected):
    table = tables[document]
    section = table["sections"][0]
    lines = (packet / f"{document}.md").read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    cells = [[v.strip() for v in line.strip("|").split("|")] for line in lines[start:end]]
    if (
        table["source_kind"] != "empirical"
        or section["columns"] != columns
        or section["rows"] != expected
        or cells != [columns, ["---"] * len(columns), *expected]
    ):
        raise ValueError(f"Policy headings, bands or outcome summaries differ from {document}")


def require_close(actual, expected, label, *, atol=3e-13):
    if not np.allclose(actual, expected, rtol=0, atol=atol):
        raise ValueError(f"Mismatch in {label}")


def audited_draws(joint, cuts, *, all_abg):
    active = evaluate_band_policy(joint, cuts, all_abg=all_abg)
    previous = evaluate_policy(joint, cuts)
    # Independently assign every position, then count its two arterial classes on every draw.
    negative = (DISPLAYS <= cuts[0]) & (not all_abg)
    positive = (DISPLAYS >= cuts[1]) & (not all_abg)
    low, high, abg = (
        np.einsum("...b,b->...", joint, mask)
        for mask in (negative, positive, ~(negative | positive))
    )
    six = {
        "TN": low[..., 0],
        "FN": low[..., 1],
        "TP": high[..., 1],
        "FP": high[..., 0],
        "ABG_positive": abg[..., 1],
        "ABG_negative": abg[..., 0],
    }
    for key, expected in six.items():
        require_close(active[key], expected, f"direct draw counts for {key}")
    require_close(sum(six.values()), 1, "six-outcome draw partition")
    require_close(active["referral"], abg.sum(axis=-1), "per-draw referrals")
    require_close(active["efficiency"], (low + high).sum(axis=-1), "per-draw ABGs averted")

    # Independently start from the authenticated v1 rule and move the two tail bins.
    # Both portions stay with ABG under the all-ABG comparator.
    left = joint[..., 0] * (not all_abg)
    right = joint[..., -1] * (not all_abg)
    tail = (left + right).sum(axis=-1)
    old_tn = previous["negative"] - previous["FN"]
    old_tp = previous["positive"] - previous["FP"]
    arterial = joint.sum(axis=-1)
    corrected = {
        "referral": previous["referral"] - tail,
        "efficiency": previous["efficiency"] + tail,
        "FN": previous["FN"] + left[..., 1],
        "FP": previous["FP"] + right[..., 0],
        "TN": old_tn + left[..., 0],
        "TP": old_tp + right[..., 1],
        "ABG_positive": arterial[..., 1] - previous["FN"] - old_tp - left[..., 1] - right[..., 1],
        "ABG_negative": arterial[..., 0] - old_tn - previous["FP"] - left[..., 0] - right[..., 0],
    }
    for key, expected in corrected.items():
        require_close(active[key], expected, f"historical draw correction for {key}")
    return active, previous


def printed_outcomes(row, metrics, results, label):
    outcomes, printed = {}, []
    for field, metric in metrics.items():
        digits = row["places"][metric]
        if digits not in (1, 2):
            raise ValueError(f"Unexpected source precision for {label} {metric}")
        values = [f"{v:.{digits}f}" for v in row[metric]]
        for order, stats in zip((64, 32), results, strict=True):
            quantiles = 100 * np.quantile(stats[metric], (0.025, 0.5, 0.975))
            if order == 64:
                require_close(
                    quantiles, row[metric], f"{label} {metric} packet estimates", atol=1e-10
                )
            if [f"{v:.{digits}f}" for v in quantiles] != values:
                raise ValueError(
                    f"Order {order} differs from reported precision for {label} {metric}"
                )
        outcomes[field] = values
        printed.append(f"{values[1]} ({values[0]}–{values[2]})")
    return outcomes, printed


def rounded_masses(joint):
    # Averaging over common posterior draws first makes disjoint display bins additive.
    arterial = joint.mean(axis=(0, 1))
    return np.stack((arterial.sum(axis=0), arterial[1], arterial[0]))


def summarize(
    group, joint, coarse, lower, upper, previous, current, released_histogram, released_policies
):
    if any(list(rows) != list(POLICIES.values()) for rows in (previous, current)):
        raise ValueError(f"Unexpected manuscript policies in {group}")
    masses = rounded_masses(joint)
    coarse_masses = rounded_masses(coarse)
    require_close(masses[0].sum(), 1, "total histogram mass")
    ever_negative = np.zeros(83, dtype=bool)
    ever_positive = np.zeros(83, dtype=bool)
    rows, previous_table, active_table = [], [], []
    for (public_id, source_id), released in zip(POLICIES.items(), released_policies, strict=True):
        old, new = previous[source_id], current[source_id]
        all_abg = source_id == "all_abg"
        if source_id in FIXED:
            cuts = FIXED[source_id]
            old_label = new_label = (
                "ABG for all" if all_abg else f"Fixed {cuts[0] + 1}–{cuts[1] - 1} rule"
            )
        else:
            cap = int(source_id.removesuffix("%")) / 100
            cuts = display_policy(lower, upper, cap)
            old_label = f"{source_id} maximum risk of a wrong call"
            new_label = f"{source_id} on-grid wrong-call cap"
            holds = numerical_holds(lower, upper, cap, cap, cuts)
            if any(
                row["numerical_holds"] != holds
                or row["negative_cap"] != cap
                or row["positive_cap"] != cap
                for row in (old, new)
            ) or any(not cuts[0] < v < cuts[1] for values in holds.values() for v in values):
                raise ValueError(f"Policy caps or numerical holds differ in {group} {public_id}")
        if old["cuts"] != list(cuts) or new["cuts"] != list(cuts) or new["all_abg"] is not all_abg:
            raise ValueError(f"Policy cuts or comparator differ in {group} {public_id}")
        negative = (DISPLAYS <= cuts[0]) & (not all_abg)
        positive = (DISPLAYS >= cuts[1]) & (not all_abg)
        ever_negative |= negative
        ever_positive |= positive
        rule = dict(
            id=public_id,
            negative=[20, cuts[0]] if (negative & ON_GRID).any() else None,
            positive=[cuts[1], 100] if (positive & ON_GRID).any() else None,
        )
        fine_active, fine_old = audited_draws(joint, cuts, all_abg=all_abg)
        coarse_active, coarse_old = audited_draws(coarse, cuts, all_abg=all_abg)
        context = f"{group} {public_id}"
        referred = ~(negative | positive)
        for stats, bins in ((fine_active, masses), (coarse_active, coarse_masses)):
            for key, channel, mask in (
                ("TN", 2, negative),
                ("FN", 1, negative),
                ("TP", 1, positive),
                ("FP", 2, positive),
                ("ABG_positive", 1, referred),
                ("ABG_negative", 2, referred),
            ):
                require_close(
                    stats[key].mean(),
                    bins[channel, mask].sum(),
                    f"{context} histogram mean for {key}",
                )
        old_outcomes, old_printed = printed_outcomes(
            old, OLD_METRICS, (fine_old, coarse_old), context
        )
        if released != dict(**rule, outcomes=old_outcomes):
            raise ValueError(
                f"Reconstructed v1 rules or outcomes differ from prior release: {context}"
            )
        outcomes, printed = printed_outcomes(new, METRICS, (fine_active, coarse_active), context)
        band = f"{cuts[0] + 1}–{cuts[1] - 1}"
        previous_table.append([GROUPS[group], old_label, band, *old_printed])
        active_table.append(
            [GROUPS[group], new_label, "Every reading" if all_abg else band, *printed]
        )
        rows.append(dict(**rule, outcomes=outcomes))

    masks = np.array([np.ones(83, dtype=bool), ever_negative, ever_positive])
    scaled = np.rint(10_000 * masses).astype(int)
    rounded_coarse = np.rint(10_000 * coarse_masses).astype(int)
    if not np.array_equal(scaled[masks], rounded_coarse[masks]):
        raise ValueError(f"Integration orders differ for published histogram cells in {group}")
    public = {
        name: [int(value) if keep else None for value, keep in zip(values, mask, strict=True)]
        for name, values, mask in zip(
            ("total", "missed", "falsePositive"), scaled, masks, strict=True
        )
    }
    if public["total"] != released_histogram["total"] or any(
        released_histogram[name] != [None, *public[name][1:-1], None]
        for name in ("missed", "falsePositive")
    ):
        raise ValueError(f"Histogram totals or on-grid error portions differ from v1 in {group}")
    review = dict(
        policies=len(rows),
        positions_per_policy=len(DISPLAYS),
        draws_per_order=joint.shape[0] * joint.shape[1],
        integration_orders=[32, 64],
        per_draw_class_counts=6,
        per_draw_historical_corrections=len(METRICS),
        unchanged_total_bins=len(public["total"]),
        public_values=int(masks.sum()),
        max_quadrature_difference_per_100=float(100 * np.abs(masses - coarse_masses)[masks].max()),
        independently_rounded_bin_sum_per_100=float(scaled[0].sum() / 100),
        total_error_bound_per_100=83 * 0.005,
    )
    return public, rows, previous_table, active_table, review


def run(cache, reference, packet, active_packet, out, packet_sha256):
    # stage_private_directory handles this checkout. Apply the equivalent guard to other checkouts.
    out = out.resolve()
    for checkout in out.parents:
        if checkout != ROOT and (checkout / ".git").exists():
            relative = out.relative_to(checkout)
            git = ["git", "-C", str(checkout)]
            if (
                len(relative.parts) < 2
                or relative.parts[0] not in (".tmp", ".pytest_tmp")
                or subprocess.run([*git, "check-ignore", "-q", "--", str(relative)]).returncode
                or subprocess.check_output([*git, "ls-files", "--", str(relative)])
            ):
                raise ValueError(
                    "Choose an ignored .tmp or .pytest_tmp directory for private outputs"
                )

    pooled_v1, histogram_v1, v1_revision = v1_assets()
    require_digest(packet / "manifest.json", packet_sha256)
    historical, old_results, old_tables = checked_packet(packet)
    current, new_results, new_tables = checked_packet(active_packet)
    if historical["revision"] != v1_revision or active_packet.resolve() == packet.resolve():
        raise ValueError("Expected separate archived and active manuscript packets")
    for source in (
        "analysis/policies.py",
        "analysis/tables.py",
        "src/tcco2_accuracy/core/reflex_abg.py",
    ):
        require_digest(ROOT / source, current["source_files"][source])
    registry = verify_inputs(cache, reference)
    for manifest in (historical, current):
        if registry["registry_sha256"] != manifest["inputs"]["rounded_registry"]:
            raise ValueError("Rounded inputs differ from the manuscript packet")
    groups, checks, all_old, all_active = {}, {}, [], []
    with stage_private_directory(out) as stage:
        for group in GROUPS:
            entry = registry["certificates"][group]
            for manifest, result in (
                (historical, old_results[group]),
                (current, new_results[group]),
            ):
                saved = manifest["inputs"]["settings"][group]
                if (
                    entry != saved["rounded_inputs"]
                    or registry["equal_reports_sha256"][group] != saved["equal_reference"]
                    or result["source_kind"] != "empirical"
                ):
                    raise ValueError(f"Unverified policy inputs for {group}")
            coarse, fine, q, lower, upper, _ = load_group(cache, group, entry)
            validate_inputs(
                fine, coarse, q, lower, upper, entry, read(reference / f"{group}-policy.json")
            )
            previous_hist = histogram_v1["groups"][group]
            previous_policies = (
                pooled_v1["policies"] if group == "all" else previous_hist["policies"]
            )
            public, policies, old_rows, active_rows, checks[group] = summarize(
                group,
                fine,
                coarse,
                lower,
                upper,
                old_results[group]["policies"],
                new_results[group]["policies"],
                previous_hist,
                previous_policies,
            )
            if group == "all":
                check_table(packet, old_tables, "table-1", OLD_COLUMNS, old_rows)
                check_table(active_packet, new_tables, "table-1", COLUMNS, active_rows)
                write(
                    stage / POOLED,
                    dict(version="pooled_reflex_abg_v2", setting="all", policies=policies),
                )
            else:
                public["policies"] = policies
            groups[group] = public
            all_old.extend(old_rows)
            all_active.extend(active_rows)
        check_table(packet, old_tables, "table-s4", OLD_COLUMNS, all_old)
        check_table(active_packet, new_tables, "table-s4", COLUMNS, all_active)
        pooled_hash = digest(stage / POOLED)
        write(
            stage / NAME,
            dict(
                version="reflex_abg_histograms_v2", pooled_policy_sha256=pooled_hash, groups=groups
            ),
        )
        write(
            stage / "verification.json",
            dict(
                status="private_candidate_pending_release_review",
                sha256=digest(stage / NAME),
                bytes=(stage / NAME).stat().st_size,
                pooled_policy_sha256=pooled_hash,
                pooled_policy_bytes=(stage / POOLED).stat().st_size,
                exporter_sha256=digest(Path(__file__)),
                source_revision=current["revision"],
                checkout_revision=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                historical_release_revision=V1_RELEASE,
                historical_source_revision=v1_revision,
                packet_manifest_sha256=packet_sha256,
                active_packet_manifest_sha256=digest(active_packet / "manifest.json"),
                historical_outputs={f: historical["outputs"][f] for f in PACKET_FILES},
                active_outputs={f: current["outputs"][f] for f in PACKET_FILES},
                rounded_registry_sha256=registry["registry_sha256"],
                groups=checks,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--packet", type=Path, required=True, help="Independently reviewed v1 manuscript packet"
    )
    parser.add_argument(
        "--packet-sha256", required=True, help="Previously reviewed v1 manifest digest"
    )
    parser.add_argument(
        "--active-packet",
        type=Path,
        required=True,
        help="New empirical band-policy manuscript packet",
    )
    os.umask(0o077)
    run(**vars(parser.parse_args()))
