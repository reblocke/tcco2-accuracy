"""Authenticate the fixed cohort, qualified exact-reading grid and paired bin integrals."""

import hashlib
import json
from pathlib import Path

import numpy as np
from cache_private_grid import DRAWS, inputs
from private_inputs import digest, require_digest
from qualified_bands import read_checked
from qualified_grid import CERTIFICATES, check_splits, qualified_rows
from referral_inputs import GROUPS, load_group, validate_inputs
from referral_provenance import verify_inputs

ROOT = Path(__file__).resolve().parents[1]
BAND_DRAWS = (32768, 131072, 262144, 262144)

CHECKS = {
    "each_patient_contributes_one",
    "one_first_day_per_patient",
    "independent_weights_match",
    "unique_source_records",
    "eligible_dates_known",
}


def read(path):
    return json.loads(path.read_bytes())


def prediction_row(group, t, quantiles, tails, report, edges, qualified):
    row = dict(setting=group, tc_mmhg=int(t))
    for name, value, bracket in zip(
        ("pi_low", "median", "pi_high"), quantiles, report["quantiles"], strict=True
    ):
        row[name] = float(value)
        row[name + "_numerical_low"], row[name + "_numerical_high"] = map(float, bracket)
    for h, value, bracket, pair, mask in zip(
        (45, 52), tails, report["probabilities"], edges, qualified, strict=True
    ):
        name = f"p_ge{h}"
        row[name] = float(value)
        row[name + "_numerical_low"], row[name + "_numerical_high"] = map(float, bracket)
        for side, edge, passed in zip(("low", "high"), pair, mask, strict=True):
            row[f"{name}_cri_{side}"] = float(edge) if passed else None
            row[f"{name}_cri_{side}_qualified"] = bool(passed)
    return row


class ReviewedInputs:
    def __init__(self, config):
        record = read(config)
        if record.get("schema") != 1 or set(record["paths"]) != {
            "run",
            "bands",
            "density",
            "referral_cache",
            "equal_reports",
            "endpoint",
        }:
            raise ValueError("Expected the six named private inputs in a version 1 configuration")
        self.paths = {k: Path(v) for k, v in record["paths"].items()}
        if not all(p.is_absolute() for p in self.paths.values()):
            raise ValueError("Private input paths must be absolute")
        self.receipts = {"configuration": digest(config), "files": {}, "settings": {}}
        self.pins = record["reviewed_sha256"]
        run = self.paths["run"]
        cohort_path = run.parent / "cohort.json"
        self.cohort = read(self.pinned(cohort_path))
        self.endpoint = self.pinned(self.paths["endpoint"])
        stage = read(run.parent / "manuscript-receipt.json")
        require_digest(cohort_path, stage["input_and_output_sha256"]["cohort.json"])
        if (
            stage["index_policy"]
            != "equal_patient_weight_split_across_eligible_draws_on_first_testing_day_within_target"
            or stage["prior_uncertainty"] != "fixed_empirical"
        ):
            raise ValueError("Cohort receipt uses a different index or weighting policy")
        self.registry = verify_inputs(self.paths["referral_cache"], self.paths["equal_reports"])
        self.receipts.update(
            cohort_receipt=digest(run.parent / "manuscript-receipt.json"),
            rounded_registry=self.registry["registry_sha256"],
        )
        release_path = ROOT / "models/pages/conditional-release.json"
        require_digest(
            release_path, "c43c77ca60d555a9b9b84c7f32494c107f8c26b3ea69ed48696930a612df8808"
        )
        self.release = read(release_path)
        lookup_path = ROOT / "models/pages/conditional-lookup.json"
        approved = read(ROOT / "docs/data_release_contract.json")[
            "approved_conditional_lookup_sha256"
        ]
        require_digest(lookup_path, approved)
        if self.release["lookup_sha256"] != approved:
            raise ValueError("Conditional fit release does not identify the approved grid")
        # The dated fit predates the Eq. 4.12 endpoint change. The replay uses the
        # same repeat adjustment from the separately reviewed checkout revision.
        replay_model_inputs = self.release["model_inputs"] | {
            "src/tcco2_accuracy/core/conway_meta.py": "c632d0541537e022f9e9c528bf60d605a58a1a5fa541f3ecdcf220e5d2e0e263"
        }
        for name, fingerprint in replay_model_inputs.items():
            require_digest(ROOT / name, fingerprint)
        self.receipts.update(
            lookup=approved,
            model_inputs=self.release["model_inputs"],
            replay_model_inputs=replay_model_inputs,
            fit_release=digest(release_path),
        )
        self.lookup = read(lookup_path)["groups"]
        splits = read(self.pinned(run / "reporting-audit/split-validation.json"))
        check_splits(splits, GROUPS)
        self.receipts["split_checks"] = splits
        probabilities = {
            g: {i: r["tails"] for i, r in enumerate(self.lookup[g]["rows"], 20)} for g in GROUPS
        }
        for g, n in zip(GROUPS, BAND_DRAWS, strict=True):
            self.pinned(self.paths["bands"] / f"{g}-{n}.json")
        self.bands = read_checked(self.release, probabilities, self.paths["bands"], BAND_DRAWS)

    def pinned(self, path):
        key = str(path)
        if key not in self.pins:
            raise ValueError(f"Missing reviewed input fingerprint for {path.name}")
        require_digest(path, self.pins[key])
        self.receipts["files"][key] = self.pins[key]
        return path

    def read_sampler(self, path):
        """Parse the exact bytes approved for this setting's diagnostic receipt."""
        key = str(path)
        if key not in self.pins:
            raise ValueError(f"Missing reviewed input fingerprint for {path.name}")
        raw = path.read_bytes()
        fingerprint = hashlib.sha256(raw).hexdigest()
        if fingerprint != self.pins[key]:
            raise ValueError(f"Input differs from its receipt: {path.name}")
        self.receipts["files"][key] = fingerprint
        return json.loads(raw)

    def setting(self, group):
        run = self.paths["run"]
        fit_path, fit, a, w, screen = inputs(run, group, load_sampler=self.read_sampler)
        cohort = self.cohort[group]
        if set(cohort["checks"]) != CHECKS or not all(v is True for v in cohort["checks"].values()):
            raise ValueError("Unqualified cohort weighting or membership checks")
        if cohort["flow"]["weighted"][0] != cohort["flow"]["eligible"][0] or np.any(w <= 0):
            raise ValueError("Invalid first-day patient count or mass")
        np.testing.assert_allclose(w.sum(), 1, rtol=0, atol=2e-12)
        entry = self.registry["certificates"][group]
        prior = entry["sources"]["64"]["inputs"]["prior"]
        require_digest(run.parent / (group + "-weights.csv"), prior)
        reference = read(self.paths["equal_reports"] / f"{group}-policy.json")
        coarse, fine, q, lo, hi, noise = load_group(self.paths["referral_cache"], group, entry)
        validate_inputs(fine, coarse, q, lo, hi, entry, reference)
        if reference["setting"] != group:
            raise ValueError("Setting differs between bin certificate and reference")
        # Both class totals must recover the exact arterial prior at both integration orders.
        for array in (coarse, fine):
            np.testing.assert_allclose(
                array[..., 1, :].sum(axis=-1), w[a >= 45].sum(), rtol=0, atol=3e-13
            )
        cert = run / "reporting-audit" / f"{group}-{DRAWS[group]}-private-certificates.json"
        require_digest(cert, CERTIFICATES[group])
        precision = screen / "precision.json"
        rows = []
        with np.load(self.pinned(self.paths["density"] / (group + ".npz"))) as cache:
            if (
                str(cache["posterior"]) != fit["posterior_sha256"]
                or fit["posterior_sha256"] != self.release["fits"][group]["posterior"]
            ):
                raise ValueError("Density, fit and release have different posterior identities")
            checked = qualified_rows(
                a, w, cache["x"], cache["density"], read(precision), read(cert)
            )
            _, edges, masks = self.bands[group]
            for i, ((t, points, tails, report, _, _), published) in enumerate(
                zip(checked, self.lookup[group]["rows"], strict=True)
            ):
                if (
                    published["interval"] != points
                    or published["tails"] != tails.tolist()
                    or published["report"] != report
                ):
                    raise ValueError(
                        f"Conditional result differs from qualified release at {group} {t}"
                    )
                rows.append(prediction_row(group, t, points, tails, report, edges[i], masks[i]))
        band_n = BAND_DRAWS[list(GROUPS).index(group)]
        band_source = read(self.paths["bands"] / f"{group}-{band_n}.json")
        if band_source["theta"] != fit["theta_cache_sha256"]:
            raise ValueError("Band draw selection and sampler refer to different chains")
        self.receipts["settings"][group] = dict(
            prior=prior,
            sampler=self.receipts["files"][str(fit_path / "sampler.json")],
            posterior=fit["posterior_sha256"],
            diagnostics=fit["diagnostics"],
            exact_grid=digest(precision),
            cuts=CERTIFICATES[group],
            band_draws_per_chain=band_n,
            band_selection=band_source["selection"],
            qualified_bands_ge45_ge52=masks.all(axis=2).sum(axis=0).tolist(),
            conditional_fit=self.release["fits"][group],
            rounded_inputs=entry,
            equal_reference=self.registry["equal_reports_sha256"][group],
            rounded_precision=noise,
        )
        return rows, coarse, fine, lo, hi, reference
