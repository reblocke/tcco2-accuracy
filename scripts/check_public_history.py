#!/usr/bin/env python3
"""Fail closed when public Git history contains prohibited release-contract blobs.

The current-tree contract prevents newly tracked restricted-derived assets.  This
tool extends that protection to every blob reachable from the checkout, public branches,
and tags, without inspecting or printing data values.  It emits only paths, rule
identifiers, and Git blob identifiers; ``--write-blob-ids`` produces the exact
manifest consumed by ``git-filter-repo --strip-blobs-with-ids``.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from io import BytesIO, StringIO
from itertools import pairwise
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import pandas as pd

from tcco2_accuracy.workflows.conditional_lookup import validate_lookup

ROOT = Path(__file__).resolve().parents[1]
POLICY_SOURCE = "models/pages/pooled-reflex-abg.json"
POLICY_STAGED = "web/assets/data/pooled-reflex-abg.json"
POLICY_RECEIPT = "models/pages/pooled-reflex-abg-release.json"
HISTOGRAM_SOURCE = "models/pages/reflex-abg-histograms.json"
HISTOGRAM_STAGED = "web/assets/data/reflex-abg-histograms.json"
HISTOGRAM_RECEIPT = "models/pages/reflex-abg-histograms-release.json"


@dataclass(frozen=True)
class BlobOccurrence:
    """A blob and one public-tree path at which it is reachable."""

    object_id: str
    relative_path: str


@dataclass(frozen=True)
class HistoryViolation:
    """A release-contract violation found in a reachable historical blob."""

    object_id: str
    relative_path: str
    rule_id: str


def load_contract(contract_path: Path) -> dict[str, Any]:
    """Load the machine-readable public data-release contract."""

    return json.loads(contract_path.read_text())


def public_refs(repo: Path, contract: dict[str, Any]) -> list[str]:
    """Return the public refs and the checkout under review, including detached PR commits."""

    history = contract["history"]
    prefixes = tuple(history["public_ref_prefixes"])
    result = _git_text(repo, "for-each-ref", "--format=%(refname)")
    refs = [
        ref
        for ref in result.stdout.splitlines()
        if ref.startswith(prefixes) and not ref.endswith("/HEAD")
    ]
    # Fork PR merge candidates can be detached and absent from origin's named refs.
    # rev-list deduplicates shared ancestry. An unborn HEAD adds no revision.
    refs.extend(_git_text(repo, "rev-parse", "--revs-only", "HEAD^{commit}").stdout.splitlines())
    if not refs:
        raise RuntimeError(
            "No public refs or checked-out commit were found for history validation."
        )
    return refs


def public_history_violations(repo: Path, contract: dict[str, Any]) -> list[HistoryViolation]:
    """Return violations reachable from public refs or the checked-out candidate."""

    refs = public_refs(repo, contract)
    occurrences = _reachable_blob_occurrences(repo, refs)
    paths_by_blob: dict[str, set[str]] = {}
    for occurrence in occurrences:
        paths_by_blob.setdefault(occurrence.object_id, set()).add(occurrence.relative_path)

    blobs = _read_blobs(repo, paths_by_blob)
    violations: list[HistoryViolation] = []
    for object_id, paths in paths_by_blob.items():
        content = blobs[object_id]
        for relative_path in sorted(paths):
            for rule_id in _blob_rule_ids(relative_path, content, contract):
                violations.append(
                    HistoryViolation(
                        object_id=object_id,
                        relative_path=relative_path,
                        rule_id=rule_id,
                    )
                )
    return sorted(violations, key=lambda item: (item.relative_path, item.object_id, item.rule_id))


def write_blob_manifest(path: Path, violations: Iterable[HistoryViolation]) -> None:
    """Write one unique violating blob id per line for git-filter-repo."""

    object_ids = sorted({violation.object_id for violation in violations})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(object_ids) + ("\n" if object_ids else ""))


def _reachable_blob_occurrences(repo: Path, refs: list[str]) -> list[BlobOccurrence]:
    commits = _git_text(repo, "rev-list", *refs).stdout.splitlines()
    occurrences: set[BlobOccurrence] = set()
    for commit in commits:
        tree = _git_bytes(repo, "ls-tree", "-rz", "--full-tree", "-r", commit).stdout
        for record in tree.split(b"\0"):
            if not record:
                continue
            metadata, relative_path = record.split(b"\t", maxsplit=1)
            mode, object_type, object_id = metadata.split()
            if mode == b"160000" or object_type != b"blob":
                continue
            occurrences.add(
                BlobOccurrence(
                    object_id=object_id.decode("ascii"),
                    relative_path=relative_path.decode("utf-8", errors="surrogateescape"),
                )
            )
    return sorted(occurrences, key=lambda item: (item.object_id, item.relative_path))


def _read_blobs(repo: Path, paths_by_blob: dict[str, set[str]]) -> dict[str, bytes]:
    if not paths_by_blob:
        return {}
    process = subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=repo,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    process.stdin.write("".join(f"{object_id}\n" for object_id in paths_by_blob).encode())
    process.stdin.close()

    blobs: dict[str, bytes] = {}
    for object_id in paths_by_blob:
        header = process.stdout.readline().decode("ascii").strip()
        parts = header.split()
        if len(parts) != 3 or parts[0] != object_id or parts[1] != "blob":
            process.kill()
            raise RuntimeError(f"Unable to read historical blob {object_id}.")
        size = int(parts[2])
        blobs[object_id] = process.stdout.read(size)
        newline = process.stdout.read(1)
        if newline != b"\n":
            process.kill()
            raise RuntimeError(f"Malformed git cat-file response for blob {object_id}.")
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    return_code = process.wait()
    if return_code:
        raise RuntimeError(f"git cat-file failed: {stderr.strip()}")
    return blobs


def conditional_lookup_violation(
    relative_path: str, content: bytes, contract: dict[str, Any]
) -> bool:
    """Check the reserved promotion path and recognize private lookup documents after a rename."""

    release_path = relative_path == contract["conditional_lookup_public_source"]
    plot_path = relative_path == "models/pages/prediction-plots.json"
    if plot_path and hashlib.sha256(content).hexdigest() != contract.get("approved_plot_sha256"):
        return True
    if release_path and (
        "web/assets/data/conditional-lookup.json" not in contract["pages_data_allowlist"]
        or hashlib.sha256(content).hexdigest() != contract["approved_conditional_lookup_sha256"]
    ):
        return True
    # The private exporter writes a JSON object. Avoid decoding other tracked formats.
    if not content.lstrip(b" \r\n\t").removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"{"):
        return release_path
    try:
        document = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return release_path
    if isinstance(document, dict) and document.get("version") == "trinetx_display_v1":
        return not plot_path
    if plot_path:
        return True
    if release_path:
        # Only a summary lookup can be promoted. The curve format carries the full prior.
        if (
            not isinstance(document, dict)
            or document.get("source") != "trinetx"
            or document.get("version") not in contract["conditional_lookup_public_versions"]
        ):
            return True
        try:
            validate_lookup(document)
        except (KeyError, TypeError, ValueError, OverflowError):
            return True
        return False
    return (
        isinstance(document, dict)
        and document.get("source") == "trinetx"
        and isinstance(document.get("version"), str)
        and document["version"].startswith("conditional_lookup_")
    )


def _json_objects(node):
    if isinstance(node, dict):
        yield node
        children = node.values()
    elif isinstance(node, list):
        children = node
    else:
        return
    for child in children:
        if isinstance(child, (dict, list)):
            yield from _json_objects(child)


def _xlsx_content(content: bytes) -> bool:
    if not content.startswith(b"PK"):
        return False
    try:
        with ZipFile(BytesIO(content)) as archive:
            return "xl/workbook.xml" in archive.namelist()
    except BadZipFile:
        return False


def _named_table(title, sections, signatures):
    if not isinstance(title, str) or title not in signatures["title_sections"]:
        return False
    return signatures["title_sections"][title] in sections or "Fixture scope" in sections


def _policy_panel(columns, signatures):
    fields = {field.strip().lower() for field in columns if isinstance(field, str)}
    return any(
        all(key.lower() in fields for key in required)
        for required in signatures["policy_panel_columns"]
    )


def _markdown_manuscript_table(data, signatures):
    if b"|" not in data or b"---" not in data or b"\x00" in data[:8192]:
        return False
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        return False
    sections = {line[3:].strip() for line in lines if line.startswith("## ")}
    named = any(
        _named_table(line[2:].removeprefix("Synthetic fixture · ").strip(), sections, signatures)
        for line in lines
        if line.startswith("# ")
    )
    for header, divider in pairwise(lines):
        if not header.lstrip().startswith("|") or not re.fullmatch(
            r"\s*\|(?:[ \t]*:?-{3,}:?[ \t]*\|)+\s*", divider
        ):
            continue
        if named or _policy_panel(header.strip().strip("|").split("|"), signatures):
            return True
    return False


def _column_rules(columns, schemas, tables):
    for rule, required in schemas.items():
        if all(key.lower() in columns for key in required):
            yield rule
    if _policy_panel(columns, tables):
        yield "private_manuscript_table"


def _manuscript_export_rules(relative_path, content, contract):
    schemas = contract["private_manuscript_export_fields"]
    tables = contract["manuscript_table_signatures"]
    if Path(relative_path).suffix.lower() == ".xlsx" or _xlsx_content(content):
        try:
            sheets = _worksheet_columns(content)
        except Exception:
            yield "uninspectable_structured_file"
            return
        for _, columns in sheets:
            yield from _column_rules(columns, schemas, tables)
        return
    data = content.removeprefix(b"\xef\xbb\xbf").lstrip()
    if data.startswith((b"{", b"[")):
        try:
            document = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        for obj in _json_objects(document):
            if relative_path not in (HISTOGRAM_SOURCE, HISTOGRAM_RECEIPT) and (
                (
                    obj.get("version") in ("reflex_abg_histograms_v1", "reflex_abg_histograms_v2")
                    and ("groups" in obj or "repository_path" in obj)
                )
                or {"total", "missed", "falsePositive"} <= obj.keys()
            ):
                yield "unapproved_reflex_abg_histograms"
            if relative_path not in (POLICY_SOURCE, HISTOGRAM_SOURCE) and (
                (
                    obj.get("version") in ("pooled_reflex_abg_v1", "pooled_reflex_abg_v2")
                    and "policies" in obj
                )
                or {"id", "negative", "positive", "outcomes"} <= obj.keys()
            ):
                yield "unapproved_pooled_reflex_abg"
            for rule, required in schemas.items():
                if all(key in obj for key in required):
                    yield rule
            if "notes" in obj and isinstance(obj.get("sections"), list):
                sections = [s.get("title") for s in obj["sections"] if isinstance(s, dict)]
                if _named_table(obj.get("title"), sections, tables):
                    yield "private_manuscript_table"
            if (
                isinstance(obj.get("columns"), list)
                and isinstance(obj.get("rows"), list)
                and _policy_panel(obj["columns"], tables)
            ):
                yield "private_manuscript_table"
    else:
        header = BytesIO(data).readline()
        if b"," in header or b"\t" in header:
            try:
                delimiter = "\t" if b"\t" in header else ","
                fields = next(csv.reader([header.decode("utf-8")], delimiter=delimiter))
            except (UnicodeDecodeError, csv.Error):
                return
            columns = {field.strip().lower() for field in fields}
            yield from _column_rules(columns, schemas, tables)
        if _markdown_manuscript_table(data, tables):
            yield "private_manuscript_table"


def public_export_rule(relative_path: str, content: bytes, contract: dict[str, Any]) -> str | None:
    """Recognize lookup and manuscript exports by content, independent of filename or source label."""
    for key, source, staged, receipt in (
        ("pooled_reflex_abg", POLICY_SOURCE, POLICY_STAGED, POLICY_RECEIPT),
        ("reflex_abg_histograms", HISTOGRAM_SOURCE, HISTOGRAM_STAGED, HISTOGRAM_RECEIPT),
    ):
        if relative_path == staged:
            return f"unapproved_{key}"  # Generated assets cannot be committed.
        if relative_path in (source, receipt):
            release = contract.get(key) or {}
            digest_key = "sha256" if relative_path == source else "receipt_sha256"
            if (
                release.get("source") != source
                or release.get("staged") != staged
                or release.get("receipt") != receipt
                or release.get("version") != f"{key}_v2"
                or staged not in contract["pages_data_allowlist"]
                or hashlib.sha256(content).hexdigest() != release.get(digest_key)
            ):
                return f"unapproved_{key}"
    if conditional_lookup_violation(relative_path, content, contract):
        return "unapproved_conditional_lookup"
    exempt = set()
    if relative_path in contract["synthetic_fixture_schema_exemptions"]:
        exempt = _schema_exemptions(relative_path, hashlib.sha256(content).hexdigest(), contract)
    for rule in _manuscript_export_rules(relative_path, content, contract):
        if rule not in exempt:
            return rule
    return None


def _blob_rule_ids(relative_path: str, content: bytes, contract: dict[str, Any]) -> list[str]:
    content_hash = hashlib.sha256(content).hexdigest()
    rules: list[str] = []
    if relative_path.startswith("works-in-progress/"):
        package = contract["manuscript_wip"]
        if content_hash not in package["reviewed"].get(relative_path, []):
            rules.append("unreviewed_manuscript_asset")
    superseded = contract["history"].get("superseded_policy_sha256", {})
    historical_policy = relative_path in (
        POLICY_SOURCE,
        POLICY_RECEIPT,
        HISTOGRAM_SOURCE,
        HISTOGRAM_RECEIPT,
    ) and content_hash in superseded.get(relative_path, [])
    if not historical_policy:
        if export_rule := public_export_rule(relative_path, content, contract):
            rules.append(export_rule)
    allowlisted = _is_hash_allowlisted(relative_path, content_hash, contract)
    history = contract["history"]
    if not allowlisted:
        for pattern in history["prohibited_path_globs"]:
            if fnmatch.fnmatchcase(relative_path, pattern):
                rules.append(f"historical_path:{pattern}")

    suffix = Path(relative_path).suffix.lower()
    if suffix in contract["prohibited_tracked_extensions"]:
        rules.append(f"prohibited_extension:{suffix}")
    if suffix in contract["structured_schema_extensions"]:
        rules.extend(_structured_rule_ids(relative_path, content, contract, content_hash))
    if suffix in contract["prohibited_text_extensions"]:
        rules.extend(_text_rule_ids(content, contract))
    return sorted(set(rules))


def _is_hash_allowlisted(relative_path: str, content_hash: str, contract: dict[str, Any]) -> bool:
    expected = {
        **contract["canonical_agreement_artifacts"],
        **contract["retained_frozen_aggregate_artifacts"],
    }.get(relative_path)
    return expected == content_hash


def _structured_rule_ids(
    relative_path: str,
    content: bytes,
    contract: dict[str, Any],
    content_hash: str,
) -> list[str]:
    try:
        tables = _structured_column_sets(relative_path, content)
    except Exception:
        return ["uninspectable_structured_file"]

    exemptions = _schema_exemptions(relative_path, content_hash, contract)
    rules: list[str] = []
    for table_name, columns in tables:
        for rule in contract["prohibited_structured_schemas"]:
            if rule["id"] in exemptions:
                continue
            if not any(relative_path.startswith(root) for root in rule["roots"]):
                continue
            required = {column.lower() for column in rule["required_columns"]}
            prefixes = {prefix.lower() for prefix in rule.get("required_column_prefixes", [])}
            prefixes_present = all(
                any(column.startswith(prefix) for column in columns) for prefix in prefixes
            )
            if required.issubset(columns) and prefixes_present:
                rules.append(f"structured_schema:{table_name}:{rule['id']}")
    return rules


def _schema_exemptions(
    relative_path: str,
    content_hash: str,
    contract: dict[str, Any],
) -> set[str]:
    expected_hash = contract["synthetic_fixture_artifacts"].get(relative_path)
    if expected_hash != content_hash:
        return set()
    return set(contract["synthetic_fixture_schema_exemptions"].get(relative_path, []))


def _worksheet_columns(content: bytes) -> list[tuple[str, set[str]]]:
    sheets = pd.read_excel(BytesIO(content), sheet_name=None, nrows=0)
    return [
        (str(sheet), {str(col).strip().lower() for col in frame.columns})
        for sheet, frame in sheets.items()
    ]


def _structured_column_sets(relative_path: str, content: bytes) -> list[tuple[str, set[str]]]:
    suffix = Path(relative_path).suffix.lower()
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        text = content.decode("utf-8-sig")
        header = next(csv.reader(StringIO(text), delimiter=delimiter), [])
        columns = {column.strip().lower() for column in header}
        return [("table", columns)]
    if suffix == ".xlsx":
        return _worksheet_columns(content)
    raise ValueError(f"Unsupported structured extension: {suffix}")


def _text_rule_ids(content: bytes, contract: dict[str, Any]) -> list[str]:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return ["uninspectable_text_file"]
    return [
        f"text_pattern:{index}"
        for index, pattern in enumerate(contract["prohibited_text_patterns"], start=1)
        if re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    ]


def _git_text(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=True,
    )


def _git_bytes(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        check=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=ROOT,
        help="Repository to inspect (default: repository containing this script).",
    )
    parser.add_argument(
        "--contract",
        type=Path,
        help="Release-contract JSON (default: <repo>/docs/data_release_contract.json).",
    )
    parser.add_argument(
        "--write-blob-ids",
        type=Path,
        help="Optional private manifest path for git-filter-repo --strip-blobs-with-ids.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = args.repo.resolve()
    contract_path = args.contract or repo / "docs" / "data_release_contract.json"
    violations = public_history_violations(repo, load_contract(contract_path))
    if args.write_blob_ids:
        write_blob_manifest(args.write_blob_ids, violations)
    if not violations:
        print("Public branch/tag history satisfies the data-release contract.")
        return 0

    print(
        f"Found {len(violations)} prohibited historical occurrences in "
        f"{len({violation.object_id for violation in violations})} blobs:",
        file=sys.stderr,
    )
    for violation in violations:
        print(
            f"{violation.relative_path}: {violation.rule_id} (blob {violation.object_id})",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
