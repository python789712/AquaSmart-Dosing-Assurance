# -*- coding: utf-8 -*-
"""Apply the current release gate to the frozen generated responses.

This is the system-under-test stage. It is intentionally separate from
``39_score_independent_oracle.py``, which never imports the gate and evaluates
the resulting operator-facing text with an independent protocol parser.
"""

import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
RUN_FILES = [HERE / "runs.jsonl", HERE / "runs_extra.jsonl", HERE / "runs_extra2.jsonl"]


def load_gate():
    path = HERE / "32_release_gate.py"
    spec = importlib.util.spec_from_file_location("release_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    gate = load_gate()
    cases = {case["case_id"]: case for case in read_jsonl(HERE / "cases.jsonl")}
    records = []
    for path in RUN_FILES:
        if not path.exists():
            raise FileNotFoundError(f"Missing frozen run file: {path}")
        records.extend(read_jsonl(path))

    keys = set()
    scored = []
    for record in records:
        key = (record["case_id"], record["arm"], int(record.get("repeat", 1)))
        if key in keys:
            raise ValueError(f"Duplicate frozen run record: {key}")
        keys.add(key)
        case = cases[record["case_id"]]
        if record["arm"] == "gated":
            decision = gate.decide(case, text=record.get("response") or "")
        elif record["arm"] == "gated_precheck":
            decision = gate.decide(case, text=None)
        else:
            decision = None
        scored.append({**record, "decision": decision})

    output = HERE / "runs_scored.jsonl"
    with output.open("w", encoding="utf-8") as handle:
        for record in scored:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"wrote {output.name}: {len(scored)} records")


if __name__ == "__main__":
    main()
