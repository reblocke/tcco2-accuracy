"""Build the rounded TcCO₂ histogram candidate in an empty private directory."""

import argparse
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
from tcco2_accuracy.reporting.referral_tradeoffs import rate_summary

ROOT = Path(referral_inputs.__file__).resolve().parents[2]
NAME = "reflex-abg-histograms.json"
POLICIES = {
    "abg_all": "all_abg",
    "cap_1": "1%",
    "cap_5": "5%",
    "cap_10": "10%",
    "cap_15": "15%",
    "fixed_40_50": "fixed",
    "fixed_35_55": "fixed_35_55",
}
METRICS = {"referrals": "referral", "averted": "efficiency", "misses": "FN", "falsePositives": "FP"}
# The first and last positions represent all rounded readings below 20 and above 100.
DISPLAYS = np.arange(19, 102)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )


def check_table(packet, tables, document, expected):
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
        or section["rows"] != expected
        or cells != [section["columns"], ["---"] * len(section["columns"]), *expected]
    ):
        raise ValueError(f"Policy labels, bands or outcome summaries differ from {document}")


def rounded_masses(joint):
    # Averaging over the common posterior draws first makes disjoint bins additive.
    arterial = joint.mean(axis=(0, 1))
    return np.stack((arterial.sum(axis=0), arterial[1], arterial[0]))


def summarize(group, joint, coarse, lower, upper, packet_rows):
    if set(packet_rows) != set(POLICIES.values()):
        raise ValueError(f"Unexpected manuscript policies in {group}")
    masses = rounded_masses(joint)
    coarse_masses = rounded_masses(coarse)
    np.testing.assert_allclose(masses[0].sum(), 1, rtol=0, atol=3e-13)
    np.testing.assert_allclose(masses[0], masses[1] + masses[2], rtol=0, atol=1e-14)
    on_grid = (DISPLAYS >= 20) & (DISPLAYS <= 100)
    ever_negative = np.zeros(83, dtype=bool)
    ever_positive = np.zeros(83, dtype=bool)
    rows, table_rows = [], []
    for public_id, source_id in POLICIES.items():
        row = packet_rows[source_id]
        fixed = {"all_abg": (19, 101), "fixed": (39, 51), "fixed_35_55": (34, 56)}
        if source_id in fixed:
            cuts = fixed[source_id]
            label = (
                "ABG for all"
                if source_id == "all_abg"
                else f"Fixed {cuts[0] + 1}–{cuts[1] - 1} rule"
            )
        else:
            cap = int(source_id.removesuffix("%")) / 100
            cuts = display_policy(lower, upper, cap)
            label = f"{source_id} maximum risk of a wrong call"
            holds = numerical_holds(lower, upper, cap, cap, cuts)
            if row["numerical_holds"] != holds or any(
                not cuts[0] < v < cuts[1] for values in holds.values() for v in values
            ):
                raise ValueError(f"Policy holds differ in {group} {public_id}")
        if list(cuts) != row["cuts"]:
            raise ValueError(f"Policy cuts differ in {group} {public_id}")
        negative = on_grid & (DISPLAYS <= cuts[0])
        positive = on_grid & (DISPLAYS >= cuts[1])
        referred = ~(negative | positive)
        ever_negative |= negative
        ever_positive |= positive
        sums = {
            "referral": masses[0, referred].sum(),
            "efficiency": masses[0, ~referred].sum(),
            "FN": masses[1, negative].sum(),
            "FP": masses[2, positive].sum(),
        }
        fine_stats, coarse_stats = (evaluate_policy(a, cuts) for a in (joint, coarse))
        outcomes, printed = {}, []
        for field, metric in METRICS.items():
            np.testing.assert_allclose(fine_stats[metric].mean(), sums[metric], rtol=0, atol=3e-13)
            digits = row["places"][metric]
            if digits not in (1, 2):
                raise ValueError("Unexpected source precision")
            values = [f"{v:.{digits}f}" for v in row[metric]]
            for results in (fine_stats, coarse_stats):
                quantiles = rate_summary(results[metric])["median_cri"]
                if [f"{v:.{digits}f}" for v in quantiles] != values:
                    raise ValueError(f"Draw quantiles differ from {group} {public_id} {field}")
            outcomes[field] = values
            printed.append(f"{values[1]} ({values[0]}–{values[2]})")
        table_rows.append([GROUPS[group], label, f"{cuts[0] + 1}–{cuts[1] - 1}", *printed])
        rows.append(
            dict(
                id=public_id,
                negative=[20, cuts[0]] if negative.any() else None,
                positive=[cuts[1], 100] if positive.any() else None,
                outcomes=outcomes,
            )
        )
    masks = np.array([np.ones(83, dtype=bool), ever_negative, ever_positive])
    scaled = np.rint(10_000 * masses).astype(int)
    rounded_coarse = np.rint(10_000 * coarse_masses).astype(int)
    np.testing.assert_array_equal(scaled[masks], rounded_coarse[masks])
    public = {
        name: [int(value) if keep else None for value, keep in zip(values, mask, strict=True)]
        for name, values, mask in zip(
            ("total", "missed", "falsePositive"), scaled, masks, strict=True
        )
    }
    review = dict(
        policies=len(rows),
        positions_per_policy=len(DISPLAYS),
        draws_per_order=joint.shape[0] * joint.shape[1],
        public_values=int(masks.sum()),
        max_quadrature_difference_per_100=float(100 * np.abs(masses - coarse_masses)[masks].max()),
        independently_rounded_bin_sum_per_100=float(scaled[0].sum() / 100),
        total_error_bound_per_100=83 * 0.005,
    )
    return public, rows, table_rows, review


def run(cache, reference, packet, out, packet_sha256):
    # stage_private_directory handles this checkout. In another checkout, enforce the same
    # scratch locations and confirm that Git ignores the destination and indexes no children.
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
    require_digest(packet / "manifest.json", packet_sha256)
    manifest = read(packet / "manifest.json")
    pooled_root = ROOT / "models/pages"
    pooled_release = read(pooled_root / "pooled-reflex-abg-release.json")
    if (
        manifest["revision"] != pooled_release["source_revision"]
        or manifest["source_kind"] != "empirical"
    ):
        raise ValueError("Expected the reviewed empirical policy packet")
    for name in ("referral.json", "tables.json", "table-1.md", "table-s4.md"):
        require_digest(packet / name, manifest["outputs"][name])
    pooled_file = pooled_root / "pooled-reflex-abg.json"
    pooled_hash = read(ROOT / "docs/data_release_contract.json")["pooled_reflex_abg"]["sha256"]
    require_digest(pooled_file, pooled_hash)
    if pooled_release["sha256"] != pooled_hash:
        raise ValueError("Pooled policy receipt and release contract differ")
    registry = verify_inputs(cache, reference)
    if registry["registry_sha256"] != manifest["inputs"]["rounded_registry"]:
        raise ValueError("Rounded inputs differ from the manuscript packet")
    results, tables = read(packet / "referral.json"), read(packet / "tables.json")
    groups, checks, all_table_rows = {}, {}, []
    with stage_private_directory(out) as stage:
        for group in GROUPS:
            entry = registry["certificates"][group]
            saved = manifest["inputs"]["settings"][group]
            if (
                entry != saved["rounded_inputs"]
                or registry["equal_reports_sha256"][group] != saved["equal_reference"]
                or results[group]["source_kind"] != "empirical"
            ):
                raise ValueError(f"Unverified policy inputs for {group}")
            coarse, fine, q, lower, upper, _ = load_group(cache, group, entry)
            validate_inputs(
                fine, coarse, q, lower, upper, entry, read(reference / f"{group}-policy.json")
            )
            public, policies, rows, checks[group] = summarize(
                group, fine, coarse, lower, upper, results[group]["policies"]
            )
            if group == "all":
                if policies != read(pooled_file)["policies"]:
                    raise ValueError(
                        "Reconstructed pooled rules or outcomes differ from public release"
                    )
                check_table(packet, tables, "table-1", rows)
            else:
                public["policies"] = policies
            groups[group] = public
            all_table_rows.extend(rows)
        check_table(packet, tables, "table-s4", all_table_rows)
        write(
            stage / NAME,
            {
                "version": "reflex_abg_histograms_v1",
                "pooled_policy_sha256": pooled_hash,
                "groups": groups,
            },
        )
        write(
            stage / "verification.json",
            dict(
                status="private_candidate_pending_release_review",
                sha256=digest(stage / NAME),
                bytes=(stage / NAME).stat().st_size,
                exporter_sha256=digest(Path(__file__)),
                source_revision=manifest["revision"],
                checkout_revision=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                packet_manifest_sha256=packet_sha256,
                inputs={
                    f: manifest["outputs"][f]
                    for f in ("referral.json", "tables.json", "table-1.md", "table-s4.md")
                },
                rounded_registry_sha256=registry["registry_sha256"],
                pooled_policy_sha256=pooled_hash,
                groups=checks,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "reference", "packet", "out"):
        parser.add_argument("--" + name, type=lambda arg: Path(arg).resolve(), required=True)
    parser.add_argument(
        "--packet-sha256",
        required=True,
        help="Expected manifest digest from the independent private review",
    )
    os.umask(0o077)
    run(**vars(parser.parse_args()))
