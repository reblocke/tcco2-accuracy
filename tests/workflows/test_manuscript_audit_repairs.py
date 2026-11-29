"""Exercise the complete reading-copy transform against the audited Word packet.

Concrete failures: billing becomes ICU location; the standalone envelope loses
its endpoint definition; unsupported background wording survives; references
detach from claims; Figure 1 captions split; a break-only paragraph adds a blank
page; Table 2 spacing stays inconsistent; or package parts/tables/media drift.
"""

import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2]
PARENT_TREE = "e7be2e649bf017c15841f255c6a858d182012736:works-in-progress"


def test_audited_reading_copies_preserve_results_and_package(tmp_path, monkeypatch):
    pytest.importorskip("docx")
    monkeypatch.syspath_prepend(str(ROOT / "scripts/manuscript"))
    import inverse_documents

    parents, output = tmp_path / "parents", tmp_path / "output"
    parents.mkdir()
    output.mkdir()
    stems = ("letter", "original-research")
    sources = subprocess.check_output(
        ["git", "ls-tree", "--name-only", PARENT_TREE], cwd=ROOT, text=True
    ).splitlines()
    for name in sources:
        if name.endswith(".png") or name in {f"{stem}.docx" for stem in stems}:
            (parents / name).write_bytes(
                subprocess.check_output(["git", "show", f"{PARENT_TREE}/{name}"], cwd=ROOT)
            )
    report = {}
    exhibits = ROOT / "works-in-progress"
    for stem in stems:
        inverse_documents.revise(parents, exhibits, output, stem)
        filename = f"{stem}.docx"
        with ZipFile(exhibits / filename) as reviewed, ZipFile(output / filename) as rebuilt:
            assert sorted(rebuilt.namelist()) == sorted(reviewed.namelist())
            for name in reviewed.namelist():
                assert rebuilt.read(name) == reviewed.read(name), f"{filename}: {name}"
            report[stem] = {
                "predecessor_sha256": inverse_documents.PARENTS[stem],
                "reviewed_package_parts_matched": len(reviewed.namelist()),
            }
    (tmp_path / "audit-repair-workflow.json").write_text(json.dumps(report, indent=2))
