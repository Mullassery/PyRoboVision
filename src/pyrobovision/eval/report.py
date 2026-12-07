"""``eval-report-v1``: reproducible evaluation report format (Task 3.6).

A report pins provenance-v1 metadata + scenario context + metrics (MOT and
detection metric dicts from this package) + per-frame diagnostics into one
JSON document. ``build_eval_report`` stamps ``schema_version``,
serializes every NumPy scalar/array, and maps NaN to ``null`` so the payload
is strictly JSON-compliant and byte-reproducible.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict

import numpy as np

__all__ = ["build_eval_report", "to_json", "load_json", "validate_eval_report"]

_SCHEMA = "eval-report-v1"
_REQUIRED = ("schema_version", "provenance", "scenario", "metrics", "diagnostics")


def _jsonify(value: Any) -> Any:
    """Convert NumPy values to JSON-native ones; NaN -> None."""
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonify(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return _jsonify(value.item() if isinstance(value, np.generic) else value.tolist())
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, float) and math.isinf(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def build_eval_report(
    provenance: Dict[str, Any],
    scenario: Dict[str, Any],
    metrics: Dict[str, Any],
    diagnostics: Any,
) -> Dict[str, Any]:
    """Assemble a validated, JSON-ready ``eval-report-v1`` dict."""
    report = {
        "schema_version": _SCHEMA,
        "provenance": _jsonify(provenance),
        "scenario": _jsonify(scenario),
        "metrics": _jsonify(metrics),
        "diagnostics": _jsonify(diagnostics),
    }
    validate_eval_report(report)
    return report


def to_json(report: Dict[str, Any]) -> str:
    """Serialize a report to canonical, reproducible JSON text."""
    return json.dumps(_jsonify(report), allow_nan=False, sort_keys=True, indent=2)


def load_json(payload: Any) -> Dict[str, Any]:
    """Parse JSON text (or read a file path) into a report dict."""
    if isinstance(payload, (str,)) and payload.lstrip().startswith("{"):
        return json.loads(payload)
    if isinstance(payload, (str, bytes)) or hasattr(payload, "read"):
        text = (
            open(payload, encoding="utf-8").read()
            if isinstance(payload, (str, bytes))
            else payload.read().decode("utf-8")
        )
        return _jsonify(json.loads(text))
    raise TypeError("load_json expects JSON text or a file path")


def validate_eval_report(report: Dict[str, Any]) -> None:
    """Raise ``ValueError`` if the dict is not a valid ``eval-report-v1``."""
    for key in _REQUIRED:
        if key not in report:
            raise ValueError(f"eval-report-v1 requires {key!r}")
    if report.get("schema_version") != _SCHEMA:
        raise ValueError(f"schema_version must be {_SCHEMA!r}")
    prov = report.get("provenance") or {}
    if prov.get("schema_version") != "provenance-v1":
        raise ValueError("provenance must be a provenance-v1 block")
    # provenance-v1 identity fields: without them a report cannot be traced
    # back to the scenario/dataset that produced it
    missing = [k for k in ("scenario_id", "seed", "data_origin") if prov.get(k) is None]
    producer = prov.get("producer") if isinstance(prov.get("producer"), dict) else {}
    if not (producer.get("repo") or producer.get("name")):
        missing.append("producer.repo")
    if not producer.get("version"):
        missing.append("producer.version")
    if missing:
        raise ValueError(f"provenance-v1 block missing {missing}")
    json.dumps(_jsonify(report), allow_nan=False)  # strict serializability
