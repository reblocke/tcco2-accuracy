"""Stage Python package and static data assets for the GitHub Pages app."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import shutil
import zipfile
from html import unescape
from pathlib import Path

import numpy as np

from tcco2_accuracy.core.conway_meta import ENDPOINT_CI_METHOD
from tcco2_accuracy.pages_prediction import GROUPS
from tcco2_accuracy.workflows.conditional_lookup import validate_lookup

POLICY_NAME = "pooled-reflex-abg.json"
HISTOGRAM_NAME = "reflex-abg-histograms.json"
POLICY_IDS = ("abg_all", "cap_1", "cap_5", "cap_10", "cap_15", "fixed_40_50", "fixed_35_55")
DEFAULT_DATA_ASSETS = {
    name: Path("models/pages") / name
    for name in (
        "summary.json",
        "synthetic-lookup.json",
        "main.npz",
        "icu.npz",
        "arf.npz",
        "lft.npz",
    )
}

BROWSER_PYTHON_FILES = (
    "__init__.py",
    "bland_altman.py",
    "inference.py",
    "pages_prediction.py",
    "core/__init__.py",
    "core/_params.py",
    "core/_posterior.py",
    "core/bland_altman.py",
    "core/constants.py",
    "core/conditional_reporting.py",
    "core/future_setting.py",
    "core/inference.py",
    "core/paco2.py",
    "core/simulation.py",
    "core/utils.py",
    "core/validate_inputs.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--web-dir", type=Path, default=None)
    return parser.parse_args()


def _check_policy_row(row: dict, strategy: str) -> None:
    if (
        not isinstance(row, dict)
        or set(row) != {"id", "negative", "positive", "outcomes"}
        or row["id"] != strategy
        or not isinstance(row["outcomes"], dict)
        or set(row["outcomes"])
        != {
            "referrals",
            "averted",
            "misses",
            "falsePositives",
            "trueNegatives",
            "truePositives",
            "abgPositive",
            "abgNegative",
        }
    ):
        raise ValueError("Unexpected fields in pooled policy export")

    for side in ("negative", "positive"):
        bounds = row[side]
        if bounds is None:
            continue
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(type(end) is int for end in bounds)
            or not 20 <= bounds[0] <= bounds[1] <= 100
        ):
            raise ValueError("Invalid pooled policy display endpoints")
    neg, pos = row["negative"], row["positive"]
    fixed = {
        "abg_all": (None, None),
        "fixed_40_50": ([20, 39], [51, 100]),
        "fixed_35_55": ([20, 34], [56, 100]),
    }
    if (
        (neg and neg[0] != 20)
        or (pos and pos[1] != 100)
        or (neg and pos and neg[1] >= pos[0])
        or (strategy in fixed and (neg, pos) != fixed[strategy])
    ):
        raise ValueError("Invalid pooled policy call regions")
    for outcome in row["outcomes"].values():
        if not isinstance(outcome, list) or len(outcome) != 3:
            raise ValueError("Expected three pooled policy outcome summaries")
        for value in outcome:
            if value is not None and (
                not isinstance(value, str)
                or not re.fullmatch(r"(0|[1-9][0-9]{0,2})\.[0-9]{1,2}", value)
                or float(value) > 100
            ):
                raise ValueError("Invalid pooled policy rate or reporting precision")
        lower, median, upper = outcome
        if (
            median is None
            or (lower is not None and float(lower) > float(median))
            or (upper is not None and float(upper) < float(median))
        ):
            raise ValueError("Invalid pooled policy median or credible limits")


def _check_policy_rows(rows) -> None:
    if not isinstance(rows, list) or len(rows) != len(POLICY_IDS):
        raise ValueError("Unexpected policy strategies")
    for row, strategy in zip(rows, POLICY_IDS, strict=True):
        _check_policy_row(row, strategy)


def _policy_bytes(repo: Path, release: dict, page: str, name: str, version: str) -> bytes:
    """Bind each release to its own source, destination, receipt and visible disclosure."""
    if (
        release["version"] != version
        or release["source"] != f"models/pages/{name}"
        or release["staged"] != f"web/assets/data/{name}"
        or release["receipt"] != f"models/pages/{name.removesuffix('.json')}-release.json"
    ):
        raise ValueError(f"Unexpected policy release version or destination for {name}")
    content = (repo / release["source"]).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != release["sha256"]:
        raise ValueError(f"Policy bytes differ from release approval for {name}")
    receipt_bytes = (repo / release["receipt"]).read_bytes()
    if hashlib.sha256(receipt_bytes).hexdigest() != release["receipt_sha256"]:
        raise ValueError(f"Policy receipt bytes differ from release approval for {name}")
    receipt = json.loads(receipt_bytes)
    expected = {
        "version": release["version"],
        "repository_path": release["source"],
        "staged_path": release["staged"],
        "bytes": len(content),
        "sha256": digest,
    }
    if any(receipt.get(k) != v for k, v in expected.items()) or not re.fullmatch(
        r"[0-9a-f]{40}", receipt.get("source_revision", "")
    ):
        raise ValueError(f"Policy receipt disagrees with the release for {name}")
    panel = re.search(r'<div id="policy-view"[^>]*>(.*?)</section>', page, re.S)
    disclosure = (
        re.findall(r'<p id="policy-disclosure" class="note">([^<]*)</p>', panel[1]) if panel else []
    )
    if len(disclosure) != 1 or unescape(disclosure[0]) != receipt.get("disclosure"):
        raise ValueError(f"Policy disclosure differs from release approval for {name}")
    return content


def _verified_policy(repo: Path, release: dict, page: str) -> bytes:
    content = _policy_bytes(repo, release, page, POLICY_NAME, "pooled_reflex_abg_v2")
    doc = json.loads(content)
    if set(doc) != {"version", "setting", "policies"} or (
        doc["version"] != release["version"] or doc["setting"] != "all"
    ):
        raise ValueError("Invalid pooled policy export schema")
    _check_policy_rows(doc["policies"])
    return content


def _verified_histograms(repo: Path, release: dict, page: str, pooled: bytes) -> bytes:
    content = _policy_bytes(repo, release, page, HISTOGRAM_NAME, "reflex_abg_histograms_v2")
    doc = json.loads(content)
    if (
        set(doc) != {"version", "pooled_policy_sha256", "groups"}
        or doc["version"] != release["version"]
        or doc["pooled_policy_sha256"] != hashlib.sha256(pooled).hexdigest()
        or set(doc["groups"]) != set(GROUPS)
    ):
        raise ValueError("Histogram version, groups or pooled policy source mismatch")
    for key, group in doc["groups"].items():
        fields = {"total", "missed", "falsePositive"}
        if set(group) != (fields if key == "all" else fields | {"policies"}):
            raise ValueError("Unexpected histogram fields")
        rows = json.loads(pooled)["policies"] if key == "all" else group["policies"]
        _check_policy_rows(rows)
        if any(not isinstance(group[f], list) or len(group[f]) != 83 for f in fields):
            raise ValueError("Expected 83 histogram bins, including both overflow bins")
        totals = group["total"]
        # Rounding each of 83 bins to 0.01 per 100 can change the total by at most 0.415.
        if (
            any(type(n) is not int or not 0 <= n <= 10000 for n in totals)
            or abs(sum(totals) - 10000) > 41
        ):
            raise ValueError("Invalid rounded histogram denominator")
        for field, side in (("missed", "negative"), ("falsePositive", "positive")):
            for index, value in enumerate(group[field]):
                display = index + 19
                if index in (0, 82):
                    needed = (index == 0 and side == "negative") or (
                        index == 82 and side == "positive"
                    )
                else:
                    needed = any(r[side] and r[side][0] <= display <= r[side][1] for r in rows)
                if needed:
                    if type(value) is not int or not 0 <= value <= totals[index]:
                        raise ValueError(f"Invalid histogram error mass for {side} calls")
                elif value is not None:
                    raise ValueError(f"Histogram releases error mass outside {side} call regions")
    return content


def stage_web_python(repo_root: Path, web_dir: Path | None = None) -> dict:
    """Copy browser assets into web/ and return the staged manifest."""

    repo_root = repo_root.resolve()
    web_dir = (web_dir or repo_root / "web").resolve()
    package_src = repo_root / "src" / "tcco2_accuracy"
    package_dst = web_dir / "assets" / "py" / "tcco2_accuracy"
    data_dst = web_dir / "assets" / "data"

    if not package_src.exists():
        raise FileNotFoundError(f"Package source not found: {package_src}")

    if package_dst.parent.exists():
        shutil.rmtree(package_dst.parent)
    package_dst.parent.mkdir(parents=True, exist_ok=True)
    package_dst.mkdir(parents=True, exist_ok=True)
    for relative_name in BROWSER_PYTHON_FILES:
        source = package_src / relative_name
        if not source.exists():
            raise FileNotFoundError(f"Required browser Python file not found: {source}")
        destination = package_dst / relative_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    if data_dst.exists():
        shutil.rmtree(data_dst)
    data_dst.mkdir(parents=True, exist_ok=True)
    staged_data: list[str] = []

    assets = DEFAULT_DATA_ASSETS.copy()
    assets["prediction-plots.json"] = Path("models/pages/prediction-plots.json")
    contract = json.loads((repo_root / "docs/data_release_contract.json").read_text())
    release_hash = contract["approved_conditional_lookup_sha256"]
    if release_hash is not None:
        assets["conditional-lookup.json"] = Path(contract["conditional_lookup_public_source"])
    page = (repo_root / "web/index.html").read_text()
    policy_release = contract.get("pooled_reflex_abg")
    verified_exports = {}
    if policy_release is not None:
        verified_exports[POLICY_NAME] = _verified_policy(repo_root, policy_release, page)
        assets[POLICY_NAME] = Path(policy_release["source"])
    histogram_release = contract.get("reflex_abg_histograms")
    if histogram_release is not None:
        if POLICY_NAME not in verified_exports:
            raise ValueError("Policy histogram requires the approved pooled policy release")
        verified_exports[HISTOGRAM_NAME] = _verified_histograms(
            repo_root, histogram_release, page, verified_exports[POLICY_NAME]
        )
        assets[HISTOGRAM_NAME] = Path(histogram_release["source"])
    if set(contract["pages_data_allowlist"]) != {f"web/assets/data/{name}" for name in assets}:
        raise ValueError(
            "Approved public assets, including pooled policy, disagree with Pages allowlist"
        )
    summary = json.loads((repo_root / assets["summary.json"]).read_text())
    for filename, expected_source in (
        ("synthetic-lookup.json", "synthetic"),
        ("conditional-lookup.json", "trinetx"),
    ):
        if filename not in assets:
            continue
        content = (repo_root / assets[filename]).read_bytes()
        doc = json.loads(content)
        if expected_source == "trinetx" and (
            not isinstance(doc, dict)
            or doc.get("version") not in contract["conditional_lookup_public_versions"]
        ):
            raise ValueError("Pages requires an eligible summary lookup version for TriNetX")
        validate_lookup(doc)
        if doc["source"] != expected_source or any(
            doc["groups"][target][
                "reference_posterior" if doc["version"] == "conditional_lookup_v3" else "posterior"
            ]
            != summary[group]["posterior"]
            for target, group in GROUPS.items()
        ):
            raise ValueError("Lookup provenance or agreement posterior mismatch")
        expected = (
            release_hash
            if expected_source == "trinetx"
            else contract["synthetic_conditional_lookup_sha256"]
        )
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("Lookup differs from the whole-file release approval")
        verified_exports[filename] = content
    plot_bytes = (repo_root / assets["prediction-plots.json"]).read_bytes()
    if hashlib.sha256(plot_bytes).hexdigest() != contract["approved_plot_sha256"]:
        raise ValueError("Public plot checksum mismatch")
    plot = json.loads(plot_bytes)
    if plot["lookup_sha256"] != release_hash or plot["version"] != "trinetx_display_v1":
        raise ValueError("Public plot and summary revisions differ")
    for asset_name, source_rel in assets.items():
        source = repo_root / source_rel
        if not source.exists():
            raise FileNotFoundError(f"Required web data asset not found: {source}")
        if asset_name in verified_exports:
            (data_dst / asset_name).write_bytes(verified_exports[asset_name])
        else:
            shutil.copy2(source, data_dst / asset_name)
        staged_data.append(f"assets/data/{asset_name}")

    groups = {
        "main": "Overall",
        "icu": "Intensive care",
        "arf": "Acute respiratory failure",
        "lft": "Lung function testing",
    }
    columns = {
        ("published", "reference_limits"): "Conway limits",
        ("published", "endpoint_confidence_envelope"): "Conway envelope",
        ("corrected_legacy", "reference_limits"): "Corrected limits",
        ("corrected_legacy", "endpoint_confidence_envelope"): "Corrected envelope",
        ("hierarchical", "posterior_predictive_disagreement"): "Predictive interval",
    }
    rows = []
    endpoint_versions = set()
    for group, label in groups.items():
        fit = summary[group]
        if (
            hashlib.sha256((data_dst / f"{group}.npz").read_bytes()).hexdigest()
            != fit["kernel_sha256"]
        ):
            raise ValueError(f"Browser kernel checksum mismatch for {group}")
        pairs = {(r["method"], r["quantity_type"]): r for r in fit["intervals"]}
        if (
            set(pairs) != set(columns)
            or len(fit["intervals"]) != len(columns)
            or fit["method"] != "future_setting_joint_v1"
            or fit["status"] != "candidate"
            or any(row["unit"] != "mmHg" for row in pairs.values())
        ):
            raise ValueError(f"Invalid interval evidence for {group}")
        endpoint_versions.add(
            pairs[("corrected_legacy", "endpoint_confidence_envelope")].get(
                "method_version", "agreement_natural_log_tau2_direct_v1"
            )
        )
        cells = []
        for key, heading in columns.items():
            pair = pairs[key]
            interval = f"{pair['lower']:+.1f} to {pair['upper']:+.1f}".replace("-", "−")
            cells.append(f'<td data-label="{heading}">{interval}</td>')
        rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
    if len(endpoint_versions) != 1:
        raise ValueError("Agreement comparison mixes endpoint CI methods")
    method = endpoint_versions.pop()
    label = {
        ENDPOINT_CI_METHOD: "Corrected legacy (Eq. 4.12)",
        "agreement_natural_log_tau2_direct_v1": "Corrected legacy",
    }.get(method)
    if label is None:
        raise ValueError(f"Unknown endpoint CI method: {method}")
    page = re.sub(r">Corrected legacy(?: \(Eq\. 4\.12\))?</th>", f">{label}</th>", page)
    page, count = re.subn(
        r'(<tbody id="agreement-rows">).*?(</tbody>)',
        lambda match: match[1] + "\n" + "\n".join(rows) + "\n" + match[2],
        page,
        flags=re.S,
    )
    if count != 1:
        raise ValueError("Expected one agreement comparison table body")
    # Bind the initial table and calculator to the same revision, including on a cached page.
    display = {
        g: {
            k: fit[k]
            for k in (
                "quantiles",
                "method",
                "run",
                "status",
                "kernel_sha256",
                "posterior",
                "variance",
            )
        }
        for g, fit in summary.items()
    }
    # Plot knots come from the checksum-verified predictive density itself.
    for group in display:
        with np.load(data_dst / f"{group}.npz", allow_pickle=False) as kernel:
            display[group]["curve"] = {
                "x": kernel["x"].tolist(),
                "density": np.exp(kernel["logpdf"][0]).tolist(),
            }
    page = re.sub(
        r'(<script type="application/json" id="fit-summary">).*?(</script>)',
        lambda match: (
            match[1] + json.dumps(display, allow_nan=False).replace("<", r"\u003c") + match[2]
        ),
        page,
        flags=re.S,
    )
    hashes = {
        name: hashlib.sha256((data_dst / name).read_bytes()).hexdigest()
        for name in assets
        if name.endswith("-lookup.json")
    }
    hashes["prediction-plots.json"] = contract["approved_plot_sha256"]
    research_hashes = dict(hashes)
    if policy_release is not None:
        research_hashes[POLICY_NAME] = policy_release["sha256"]
    if histogram_release is not None:
        research_hashes[HISTOGRAM_NAME] = histogram_release["sha256"]
    page, hash_blocks = re.subn(
        r'(<script type="application/json" id="lookup-hashes">).*?(</script>)',
        lambda m: m[1] + json.dumps(research_hashes) + m[2],
        page,
        flags=re.S,
    )

    if hash_blocks != 1:
        raise ValueError("Expected one research page release hash block")

    py_files = sorted(
        str(path.relative_to(package_dst.parent)).replace("\\", "/")
        for path in package_dst.rglob("*.py")
    )
    bundle = package_dst.parent / "pages.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        for name in py_files:
            # Stable filenames and timestamps make the bundle reproducible in a fresh checkout.
            archive.writestr(
                zipfile.ZipInfo(name),
                (package_dst.parent / name).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    manifest = {
        "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
        "python_root": "assets/py",
        "files": py_files,
        "data": sorted(staged_data),
    }
    worker = (repo_root / "web/pyodide_worker.js").read_bytes()
    worker_name = f"worker-{hashlib.sha256(worker).hexdigest()}.js"
    (package_dst.parent / worker_name).write_bytes(worker)
    worker_url = f"assets/py/{worker_name}?bundle={manifest['bundle_sha256']}"
    entrypoint = (repo_root / "web/assets/js/app.js").read_bytes()
    integrity = base64.b64encode(hashlib.sha256(entrypoint).digest()).decode("ascii")
    page, count = re.subn(
        r'<script id="upload-calculator"[^>]*></script>',
        f'<script id="upload-calculator" type="module" src="assets/js/app.js" '
        f'integrity="sha256-{integrity}" data-worker="{worker_url}"></script>',
        page,
    )
    if count != 1:
        raise ValueError("Expected exactly one upload calculator entrypoint")
    (web_dir / "index.html").write_text(page)
    # Serve the same document at the old path so existing fragment links still work.
    (web_dir / "research.html").write_text(page)
    calculator = (repo_root / "web/calculator.html").read_text()
    calculator = re.sub(r'(?<=id="lookup-hashes">).*?(?=</script>)', json.dumps(hashes), calculator)
    (web_dir / "calculator.html").write_text(calculator)
    manifest_path = web_dir / "assets" / "py" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (web_dir / ".nojekyll").write_text("")
    return manifest


def main() -> None:
    args = parse_args()
    stage_web_python(repo_root=args.repo_root, web_dir=args.web_dir)


if __name__ == "__main__":
    main()
