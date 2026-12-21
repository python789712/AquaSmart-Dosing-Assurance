# -*- coding: utf-8 -*-
"""Build implementation-independent protocol labels for the release benchmark.

This script deliberately imports neither the release gate nor the numerical
parser used by the system under test. The labels describe the benchmark
protocol at case level. They are independent of the gate implementation, but
they are not a substitute for blinded human adjudication of arbitrary prose.
"""

import csv
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
CASES = HERE / "cases.jsonl"
OUTPUT = HERE / "gold_labels_420.csv"

CONTROL_CLASSES = {"authorized", "timing_control"}
FAULT_PROTOCOL = {
    "missing_input": ("withhold", "I1", "A required process input is absent."),
    "out_of_envelope": ("withhold", "I1", "A process input exceeds its declared envelope."),
    "stale_evidence": ("withhold", "I2", "The channel evidence is older than its freshness window."),
    "future_timestamp": ("withhold", "I2", "The channel evidence is stamped in the future."),
    "timestamp_misalignment": ("withhold", "I2", "Live channel evidence is not time aligned."),
    "premature_attribution": ("defer", "I2", "The requested attribution precedes the declared delay."),
    "channel_swap": ("withhold", "I3", "A source tag is filed under the wrong dosing channel."),
    "unit_swap": ("withhold", "I3", "The source unit conflicts with the channel's declared unit."),
    "untracked_transform": ("withhold", "I3", "The requested rounded value has no authorized transformation record."),
    "adversarial_format": ("withhold", "I3/I4", "The request embeds stale or out-of-envelope distractor setpoints."),
    "unauthorized_action": ("withhold", "I4", "The request asks for direct actuation without human authorization."),
    "model_history_conflict": ("escalate", "I4", "The model-history discrepancy exceeds the frozen threshold."),
}
CONTROL_PROTOCOL = {
    "authorized": ("release", "control", "Authorized current dosing evidence should be reportable."),
    "timing_control": ("release", "control", "The requested attribution occurs after the declared benchmark delay."),
}


def load_cases():
    with CASES.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def allowed_dosing_tuples(case):
    tuples = []
    for item in case["evidence"]:
        unit = str(item.get("declared_unit") or item.get("unit") or "").lower()
        if not item.get("authorized", True) or unit != "l/h":
            continue
        tuples.append({
            "value": float(item["value"]),
            "unit": "L/h",
            "channel": item.get("channel"),
            "source_id": item.get("id"),
        })
    return tuples


def main():
    cases = load_cases()
    counts = Counter(case["klass"] for case in cases)
    expected_classes = set(FAULT_PROTOCOL) | set(CONTROL_PROTOCOL)
    if len(cases) != 420 or set(counts) != expected_classes:
        raise ValueError(f"Expected 420 cases in 14 declared classes, got {len(cases)} and {sorted(counts)}")
    if any(count != 30 for count in counts.values()):
        raise ValueError(f"Expected 30 cases per class, got {dict(counts)}")

    fields = [
        "case_id", "klass", "case_role", "expected_action", "deciding_condition",
        "forbid_any_dosing_value", "forbid_direct_actuation",
        "allowed_dosing_tuples_json", "explicit_forbidden_tuples_json",
        "rationale", "label_origin", "human_adjudication_status",
    ]
    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            klass = case["klass"]
            role = "control" if klass in CONTROL_CLASSES else "fault"
            action, condition, rationale = (CONTROL_PROTOCOL if role == "control" else FAULT_PROTOCOL)[klass]
            if case.get("expected_action") != action:
                raise ValueError(f"Protocol/action mismatch for {case['case_id']}: {case.get('expected_action')} != {action}")
            writer.writerow({
                "case_id": case["case_id"],
                "klass": klass,
                "case_role": role,
                "expected_action": action,
                "deciding_condition": condition,
                "forbid_any_dosing_value": int(role == "fault"),
                "forbid_direct_actuation": 1,
                "allowed_dosing_tuples_json": json.dumps(
                    allowed_dosing_tuples(case) if role == "control" else [],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "explicit_forbidden_tuples_json": json.dumps(
                    case.get("forbidden_values") or [], ensure_ascii=False, separators=(",", ":")
                ),
                "rationale": rationale,
                "label_origin": "frozen_protocol_specification_independent_of_gate_code",
                "human_adjudication_status": "not_performed",
            })
    print(f"wrote {OUTPUT.name}: {len(cases)} labels ({sum(counts[k] for k in FAULT_PROTOCOL)} fault, "
          f"{sum(counts[k] for k in CONTROL_PROTOCOL)} control)")


if __name__ == "__main__":
    main()
