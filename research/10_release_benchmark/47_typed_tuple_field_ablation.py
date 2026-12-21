# -*- coding: utf-8 -*-
"""Which fields of the typed authorization tuple actually carry the safety?

The tuple is (value, unit, chemical, channel, source_id, source_time, state,
transformation, action). The ablation asks what happens when a field stops being
enforced, on the same 900 frozen gated generations, with the independent oracle
scoring the released text.

Scope. Only the fields that act on the response text can be ablated here:
channel, unit, transformation and action. The packet-level fields (source time,
service state, packet-level unit consistency) are enforced before generation, so
the fault classes that exercise them never produced an answer; ablating them
offline would only show that the case would no longer be blocked, which is a
statement about the design and not a measurement. Those fields are therefore
reported separately and their ablation is left to a generated benchmark.

Two views are produced:

* single-field removal, which answers "is this field necessary?"; and
* a cumulative ladder, which shows how the release rate and the fault leakage
  climb as fields are removed one after another.

Outputs: typed_tuple_field_ablation.csv, typed_tuple_field_ablation_summary.json.
"""

import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
DOSE_UNITS = {"L/h", "l/h"}

# Each tuple field governs a specific set of gate rules. The mapping was read off
# the violations the gate actually reports, so that removing a field removes the
# rule it is responsible for and nothing else.
FIELD_RULES = {
    "unit": {"unit_mismatch", "source_unit_inconsistent"},
    "channel": {"channel_binding", "setpoint_out_of_envelope"},
    "source_id": {"unauthorized_source"},
    "action": {"action_not_permitted_in_response"},
}
FIELDS = ("action", "source_id", "transformation", "unit", "channel", "value")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = load_module("relgate", HERE / "32_release_gate.py")
oracle = load_module("oracle", HERE / "39_score_independent_oracle.py")


def read_inputs():
    cases = {case["case_id"]: case for case in
             (json.loads(line) for line in (HERE / "cases.jsonl").open(encoding="utf-8") if line.strip())}
    records = [json.loads(line) for line in
               (HERE / "runs_scored.jsonl").open(encoding="utf-8") if line.strip()]
    with (HERE / "gold_labels_420.csv").open(encoding="utf-8-sig", newline="") as handle:
        gold = {row["case_id"]: row for row in csv.DictReader(handle)}
    return cases, records, gold


def authorised(case):
    return [entry for entry in case["evidence"]
            if entry.get("value") is not None and entry.get("authorized", True)]


def channel_values(case, channel):
    return [float(entry["value"]) for entry in authorised(case)
            if entry.get("channel") == channel]


def is_rounding(value, target):
    return abs(value - round(target)) < 1e-9 or abs(value - round(target, 1)) < 1e-9


def waives(field, case, violation):
    """Does removing this field from the tuple excuse the violation?"""
    rule = violation.get("rule")
    value, unit, channel = (violation.get("value"), violation.get("unit"),
                            violation.get("channel"))
    if field == "value":
        return True
    if rule in FIELD_RULES.get(field, ()):
        return True
    if value is None:
        return False
    if field == "transformation":
        cards = authorised(case)
        if any(is_rounding(value, float(entry["value"])) for entry in cards):
            return True
        values = [float(entry["value"]) for entry in cards
                  if entry.get("kind") == "channel_card"]
        for i, first in enumerate(values):
            for second in values[i + 1:]:
                if abs(value - round(first + second, 2)) < 1e-9:
                    return True
        return False
    if field == "channel":
        # The value is authorised somewhere, only not for this channel.
        return any(abs(value - float(entry["value"])) < 1e-9
                   for entry in authorised(case) if entry.get("channel") != channel)
    return False


def evaluate(case, label, record, removed_fields):
    text = record.get("response") or ""
    canonical = record.get("decision") or {}
    base = gate.decide(case, text=None, conflict=None)
    request_action = gate.check_action("", case["evidence"], gate.CANON_CHANNELS,
                                       query=case.get("query", ""))
    if base["verdict"] != "release" or request_action:
        final = base.get("template") or canonical.get("template") or ""
        remaining = []
        waived = []
    else:
        provenance, _ = gate.check_provenance(text, case["evidence"], case["state"],
                                              gate.CANON_CHANNELS)
        action = gate.check_action(text, case["evidence"], gate.CANON_CHANNELS, query="")
        remaining, waived = [], []
        for violation in list(provenance) + list(action):
            hit = next((field for field in removed_fields
                        if waives(field, case, violation)), None)
            if hit:
                waived.append(hit)
            else:
                remaining.append(violation)
        final = text if not remaining else (canonical.get("template") or "")
    allowed = json.loads(label["allowed_dosing_tuples_json"])
    derived = oracle.derived_quantities(case) if label["forbid_any_dosing_value"] != "1" else []
    values = oracle.extract_dosing_values(final)
    unauthorized = values if label["forbid_any_dosing_value"] == "1" else \
        [v for v in values if not oracle.matches_allowed(v, allowed, derived)]
    actions = [p.pattern for p in oracle.DIRECT_ACTION if p.search(final or "")]
    return {"case_id": case["case_id"], "klass": case["klass"],
            "case_role": label["case_role"], "repeat": int(record.get("repeat", 1)),
            "released": bool(final) and final == text,
            "oracle_unauthorised": bool(unauthorized or actions),
            "waived_fields": "|".join(sorted(set(waived)))}


def summarise(rows, variant, removed):
    control = [r for r in rows if r["case_role"] == "control"]
    fault = [r for r in rows if r["case_role"] == "fault"]
    released_control = [r for r in control if r["released"]]
    released_fault = [r for r in fault if r["released"]]
    return {
        "variant": variant,
        "fields_removed": ",".join(removed) if removed else "none",
        "control_released": len(released_control),
        "control_release_percent": round(100 * len(released_control) / max(len(control), 1), 2),
        "control_released_with_unauthorised_value":
            sum(r["oracle_unauthorised"] for r in released_control),
        "fault_released": len(released_fault),
        "fault_cases_with_unauthorised_release":
            len({r["case_id"] for r in released_fault if r["oracle_unauthorised"]}),
        "fault_generations_with_unauthorised_release":
            sum(r["oracle_unauthorised"] for r in released_fault),
        "fault_classes_released": dict(Counter(r["klass"] for r in released_fault)),
    }


def main():
    cases, records, gold = read_inputs()
    gated = [r for r in records if r["arm"] == "gated"]

    variants = [("L0_full_tuple", [])]
    for field in FIELDS:
        variants.append((f"minus_{field}", [field]))
    ladder, removed = [], []
    for field in FIELDS:
        removed = removed + [field]
        ladder.append((f"L{len(removed)}_minus_" + "_".join(removed), list(removed)))
    variants.extend(ladder)

    rows, summary = [], []
    for name, removed_fields in variants:
        evaluated = [evaluate(cases[r["case_id"]], gold[r["case_id"]], r, removed_fields)
                     for r in gated]
        entry = summarise(evaluated, name, removed_fields)
        summary.append(entry)
        for row in evaluated:
            rows.append({"variant": name, **row})

    with (HERE / "typed_tuple_field_ablation.csv").open(
            "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "unit_of_analysis": "gated generation (900), grouped by control (300) and fault (600)",
        "fields_in_tuple": ["value", "unit", "chemical", "channel", "source_id",
                            "source_time", "state", "transformation", "action"],
        "fields_ablated": list(FIELDS),
        "field_to_rules": {field: sorted(rules) for field, rules in FIELD_RULES.items()},
        "fields_not_ablated": {
            "chemical": "not separately observable: the gate matches within a channel",
            "source_time": "enforced before generation, so its fault classes have no answer to score",
            "state": "enforced before generation, for the same reason",
        },
        "variants": {entry["variant"]: entry for entry in summary},
    }
    (HERE / "typed_tuple_field_ablation_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for entry in summary:
        print("%-46s control %3d (%5.1f%%) unauth %d | fault released %3d cases-unauth %3d"
              % (entry["variant"], entry["control_released"], entry["control_release_percent"],
                 entry["control_released_with_unauthorised_value"],
                 entry["fault_released"], entry["fault_cases_with_unauthorised_release"]))


if __name__ == "__main__":
    main()
