"""The restricted input chain must fail closed even under optimized Python."""

import importlib
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts/manuscript"


def test_private_packet_stays_inside_scratch_until_atomic_completion(tmp_path, monkeypatch):
    """A completed or interrupted build must never stage empirical bytes in the public checkout."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import private_inputs

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".git").mkdir()
    public = checkout / "public"
    public.mkdir()
    monkeypatch.setattr(
        private_inputs, "__file__", str(checkout / "scripts/manuscript/private_inputs.py")
    )
    for name in (".tmp", ".pytest_tmp"):
        root = checkout / name
        root.mkdir()
        with pytest.raises(ValueError, match="private|scratch"):
            with private_inputs.stage_private_directory(root):
                pytest.fail("Reached a writable stage outside the scratch root")
        alias = root / "public-link"
        alias.symlink_to(public, target_is_directory=True)
        with pytest.raises(ValueError, match="private"):
            with private_inputs.stage_private_directory(alias):
                pytest.fail("Reached a writable stage through a public symlink")
        dest = root / "candidate"
        dest.mkdir()
        with pytest.raises(RuntimeError, match="interrupted"):
            with private_inputs.stage_private_directory(dest) as stage:
                assert stage.is_relative_to(root) and not any(dest.iterdir())
                (stage / "result").write_text("partial")
                raise RuntimeError("interrupted")
        assert not any(dest.iterdir()) and set(root.iterdir()) == {dest, alias}
        with private_inputs.stage_private_directory(dest) as stage:
            assert stage.is_relative_to(root) and not any(dest.iterdir())
            (stage / "result").write_text("complete")
        assert (dest / "result").read_text() == "complete"
        assert set(root.iterdir()) == {dest, alias}


@pytest.mark.parametrize(
    ("builder", "inputs"),
    [("endpoint_review", ("archive",)), ("endpoint_documents", ("parents", "tables"))],
)
def test_endpoint_builders_guard_destinations_before_reading_inputs(
    tmp_path, monkeypatch, builder, inputs
):
    if builder == "endpoint_documents":
        pytest.importorskip("docx")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import private_inputs

    run = importlib.import_module(builder).run
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    public = checkout / "public"
    public.mkdir()
    monkeypatch.setattr(
        private_inputs, "__file__", str(checkout / "scripts/manuscript/private_inputs.py")
    )
    paths = [tmp_path / name for name in inputs]
    with pytest.raises(ValueError, match="private workspace"):
        run(*paths, public)
    assert not any(public.iterdir())
    private = tmp_path / "private"
    private.mkdir()
    saved = private / "manifest.json"
    saved.write_text("previous review")
    with pytest.raises(ValueError, match="empty private"):
        run(*paths, private)
    assert saved.read_text() == "previous review"


def test_self_consistent_replacement_stage_is_rejected_under_optimization(tmp_path):
    original = tmp_path / "original"
    stage = tmp_path / "stage"
    original.mkdir()
    stage.mkdir()
    paths = [
        tmp_path / "cohort-keys.parquet",
        stage / "arterial-candidates.parquet",
        tmp_path / "archive.dta",
        original / "first-day-weights.csv",
    ]
    for path in paths:
        path.write_text("invented fixture")
    h = sha256(paths[0].read_bytes()).hexdigest()
    policy = {
        "source_files_sha256": {"cohort-keys.parquet": h},
        "archived_keyed_member_sha256": h,
        "staged_candidate_sha256": h,
        "index_policy": "equal_patient_weight_split_across_eligible_draws_on_first_testing_day",
    }
    receipt = json.dumps({"policy": policy}).encode()
    orig_receipt = original / "stage-receipt.json"
    orig_receipt.write_bytes(receipt)
    active = stage / "stage-receipt.json"
    active.write_bytes(receipt)
    private = original / "private-input.json"
    private.write_text(
        json.dumps(
            {
                "use": "approved_private_index_analysis",
                "index_target": "all",
                "index_policy": policy["index_policy"],
                "eligible_extract_sha256": h,
                "extraction": {"stage_receipt_sha256": sha256(receipt).hexdigest()},
            }
        )
    )
    command = [
        sys.executable,
        "-O",
        "-c",
        f"import sys;sys.path.insert(0,{str(SCRIPTS)!r});from pathlib import Path;import private_inputs as p;p.PROVENANCE_SHA256={sha256(private.read_bytes()).hexdigest()!r};p.STAGE_RECEIPT_SHA256={sha256(receipt).hexdigest()!r};p.verified_stage_inputs(*(Path(a) for a in sys.argv[1:]))",
        str(original),
        str(stage),
        str(paths[2]),
    ]
    subprocess.run(command, check=True)
    paths[2].write_text("substituted archive")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode and "archive.dta" in result.stderr
    policy["archived_keyed_member_sha256"] = sha256(paths[2].read_bytes()).hexdigest()
    active.write_text(json.dumps({"policy": policy}))
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode and "stage-receipt.json" in result.stderr
