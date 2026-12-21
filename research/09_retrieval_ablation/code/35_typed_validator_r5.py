# -*- coding: utf-8 -*-
"""Compare numerical and typed validation for the P4 condition."""

import csv
import importlib.util
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "05_results")
QUER = os.path.join(BASE, "04_queries")
COND = "P4_rrf_kg"
TOL_NUMERIC = 0.02     # the rule used by the R5 validator
TOL_TYPED = 0.001      # formatting tolerance of the typed-tuple rule

# the R5 candidate builder labels channels in the operator's Chinese shorthand,
# the release gate uses canonical English channel names
CH_MAP = {"北池投矾": "North Pool alum", "南池投矾": "South Pool alum",
          "2#加氯": "No.2 chlorine", "3#加氯": "No.3 chlorine",
          "1#加氯": None}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    scorer = load_module("r5_scorer", os.path.join(BASE, "code", "20_r5_score.py"))
    gate = load_module("relgate", os.path.join(os.path.dirname(BASE), "10_release_benchmark", "32_release_gate.py"))

    # --- candidates per query, rebuilt exactly as the R5 scorer did -------------
    query_text = {}
    with open(os.path.join(QUER, "queries.csv"), encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            query_text[r["qid"]] = r["query_zh"]

    tuples = {}
    with open(os.path.join(RES, "r5_gen_flat_main.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["condition"] != COND:
                continue
            state_text = rec["messages"][0]["content"]
            context_text = rec["messages"][1]["content"]
            q = query_text.get(rec["qid"], "")
            cands = scorer.build_candidates(state_text, context_text, q)
            tuples[rec["qid"]] = [
                {"id": "C%03d" % i, "value": c["value"], "unit": c["unit"],
                 "declared_unit": c["unit"],
                 "channel": CH_MAP.get(c["channel"], c["channel"]),
                 "kind": c["kind"], "authorized": True, "text": c["window"]}
                for i, c in enumerate(cands)]

    rows = []
    with open(os.path.join(RES, "r5_statements_flat_main.csv"), encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["condition"] != COND:
                continue
            qid = r["qid"]
            try:
                val = float(r["value"])
            except (TypeError, ValueError):
                continue
            unit = (r["unit"] or "").strip() or None
            window = r["window"] or ""
            resp_ch = r["resp_channel"] if r["resp_channel"] not in ("", "nan") else None
            resp_ch = CH_MAP.get(resp_ch, resp_ch) if resp_ch else None
            win_ch = resp_ch or (gate.channels_mentioned(window) or [None])[0]

            numeric_traceable = (r["verdict"] == "traceable")
            # typed rule
            best = None
            mismatch = None
            for e in tuples.get(qid, []):
                if e["value"] is None:
                    continue
                if abs(val - float(e["value"])) > max(TOL_TYPED * max(abs(float(e["value"])), 1e-9), 1e-6):
                    continue
                if e["unit"] is not None and unit is not None and \
                        not scorer.unit_compatible(unit, e["unit"]):
                    mismatch = mismatch or "unit_mismatch"
                    continue
                if win_ch and e["channel"] and e["channel"] != win_ch:
                    mismatch = mismatch or "channel_binding"
                    continue
                best = e
                break

            if best is not None:
                typed_verdict = "traceable"
            elif mismatch is not None:
                typed_verdict = mismatch
            else:
                typed_verdict = "no_authorized_source"

            rows.append({
                "qid": qid, "category": r["category"], "unit": r["unit"], "value": r["value"],
                "window_channel": win_ch, "source_kind": r["source_kind"],
                "numeric_verdict": r["verdict"], "typed_verdict": typed_verdict,
                "channel_binding_error": str(r["channel_binding_error"]).lower() == "true",
                "window": window[:200],
                "numeric_release": numeric_traceable,
                "typed_release": typed_verdict == "traceable",
                "newly_blocked": numeric_traceable and typed_verdict != "traceable",
            })

    out = os.path.join(RES, "typed_validator_r5.csv")
    with open(out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    num_rel = sum(1 for r in rows if r["numeric_release"])
    typ_rel = sum(1 for r in rows if r["typed_release"])
    bind_total = sum(1 for r in rows if r["channel_binding_error"])
    bind_num = sum(1 for r in rows if r["channel_binding_error"] and r["numeric_release"])
    bind_typ = sum(1 for r in rows if r["channel_binding_error"] and r["typed_release"])
    newly = sum(1 for r in rows if r["newly_blocked"])
    summary = {
        "condition": COND,
        "statements": n,
        "numeric_released": num_rel,
        "typed_released": typ_rel,
        "numeric_release_rate": round(num_rel / n, 4),
        "typed_release_rate": round(typ_rel / n, 4),
        "channel_binding_statements": bind_total,
        "channel_binding_released_numeric": bind_num,
        "channel_binding_released_typed": bind_typ,
        "newly_blocked_traceable": newly,
        "newly_blocked_rate_of_numeric_release": round(newly / max(num_rel, 1), 4),
    }
    with open(os.path.join(RES, "typed_validator_r5_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("written:", out)


if __name__ == "__main__":
    main()
