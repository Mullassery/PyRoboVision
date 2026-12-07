"""eval-report-v1: reproducible evaluation report format (Task 3.6).

A report pins provenance-v1 metadata + scenario context + metrics + per-frame
diagnostics into one JSON document that survives a byte-level round trip.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from pyrobovision.eval.report import (
    build_eval_report,
    to_json,
    load_json,
    validate_eval_report,
)

PROV = {
    "schema_version": "provenance-v1",
    "scenario_id": "scn-x",
    "scenario_version": "1",
    "world_id": "wld-x",
    "seed": 42,
    "data_origin": "simulation",
    "producer": {"repo": "pyrobosimulator", "version": "0.12.6"},
}

METRICS = {
    "mot": {
        "precision": 0.95,
        "recall": 0.9,
        "id_switches": 1,
        "mostly_tracked_ratio": 0.9,
        "fragmentations": 0,
        "mean_center_error_px": 2.7,
    },
    "detection": {"precision": 1.0, "recall": 0.8, "f1": 0.888, "ap": 0.91},
}

DIAGNOSTICS = [
    {"frame": 0, "events": [], "matched_gt": ["ent:a"]},
    {"frame": 1, "events": ["id_switch"], "matched_gt": ["ent:a"]},
]


def _report() -> dict:
    return build_eval_report(
        provenance=PROV,
        scenario={"frame_count": 2, "cameras": ["front"], "fps": 30},
        metrics=METRICS,
        diagnostics=DIAGNOSTICS,
    )


class TestBuild:
    def test_schema_version_is_stamped(self):
        r = _report()
        assert r["schema_version"] == "eval-report-v1"
        assert r["provenance"]["schema_version"] == "provenance-v1"

    def test_nan_becomes_null_and_float32_renders(self):
        m = dict(METRICS["detection"])
        m["ap"] = np.float32(0.75)
        r = build_eval_report(
            provenance=PROV, scenario={}, metrics={"detection": m},
            diagnostics=[{"frame": 0, "gap_len": np.nan}],
        )
        payload = to_json(r)
        assert "NaN" not in payload
        back = load_json(payload)
        assert back["metrics"]["detection"]["ap"] == pytest.approx(0.75)
        assert back["diagnostics"][0]["gap_len"] is None

    def test_numpy_arrays_in_diagnostics(self):
        r = build_eval_report(
            provenance=PROV, scenario={}, metrics={},
            diagnostics=[{"frame": 0, "iou": np.array([0.9, 0.81])}],
        )
        back = load_json(to_json(r))
        assert back["diagnostics"][0]["iou"] == [0.9, 0.81]


class TestValidate:
    def test_rejects_missing_fields(self):
        with pytest.raises(ValueError, match="provenance"):
            validate_eval_report({"schema_version": "eval-report-v1"})
        r = _report()
        bad = {k: v for k, v in r.items() if k != "metrics"}
        with pytest.raises(ValueError, match="metrics"):
            validate_eval_report(bad)

    def test_rejects_wrong_provenance(self):
        r = _report()
        r["provenance"]["schema_version"] = "nope"
        with pytest.raises(ValueError, match="provenance-v1"):
            validate_eval_report(r)


class TestRoundTrip:
    def test_json_round_trip_is_lossless(self, tmp_path):
        r = _report()
        payload = to_json(r)
        back = load_json(payload)
        assert back == json.loads(payload)
        assert back["metrics"] == r["metrics"]
        assert back["diagnostics"] == r["diagnostics"]

    def test_load_from_file(self, tmp_path):
        r = _report()
        payload = to_json(r)
        path = tmp_path / "report.json"
        path.write_text(payload)
        back = load_json(str(path))
        assert back["scenario"]["cameras"] == ["front"]
        assert back["provenance"]["seed"] == 42
        # reproducible: same builder -> same bytes
        assert to_json(_report()) == payload


class TestProvenanceIdentity:
    @pytest.mark.parametrize("field", ["scenario_id", "seed", "data_origin"])
    def test_rejects_missing_identity_field(self, field):
        r = _report()
        del r["provenance"][field]
        with pytest.raises(ValueError, match=field):
            validate_eval_report(r)

    def test_rejects_producer_without_repo(self):
        r = _report()
        r["provenance"]["producer"] = {"version": "0.12.6"}
        with pytest.raises(ValueError, match="producer.repo"):
            validate_eval_report(r)
