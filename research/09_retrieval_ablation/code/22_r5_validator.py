"""Scalar validation functions for the retrieval experiment."""
import argparse
import importlib.util
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "05_results")

BLOCK_MARK = "[未溯源数值已拦截]"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gate(response, state_text, context_text, query_text, scorer):
    """返回 (改写后的回答, 被拦截条目列表)。"""
    cands = scorer.build_candidates(state_text, context_text, query_text)
    stmts = scorer.extract_statements(response)
    out, blocked, last = [], [], 0
    for s in stmts:
        v, u, pos = s["value"], s["unit"], s["pos"]
        verdict, unit_mismatch = "no_direct_source", False
        for c in cands:
            if scorer.match_value(v, c):
                if scorer.unit_compatible(u, c["unit"]):
                    verdict = "traceable"
                    break
                unit_mismatch = True
        if verdict != "traceable" and unit_mismatch:
            verdict = "unit_mismatch"
        lo, hi = max(0, pos - 90), min(len(response), pos + 90)
        win = response[lo:hi]
        # I4 只拦"动作建议越界"：报告历史异常读数不算建议（与 20_r5_score 同一规则）
        dose_viol = (u in ("L/h", "l/h")
                     and any(k in win for k in scorer.DOSE_KEYWORDS)
                     and any(k in win for k in scorer.RECOMMEND_CUES)
                     and not any(k in win for k in scorer.DESCRIPTIVE_CUES)
                     and (v < 0 or v > 100.0))
        if verdict != "traceable" or dose_viol:
            out.append(response[last:pos])
            out.append(BLOCK_MARK)
            last = pos + len(str(v)) + (len(u) if u else 0)
            blocked.append({"value": v, "unit": u,
                            "verdict": "dose_envelope_violation" if dose_viol else verdict,
                            "window": win.replace("\n", " ")[:120]})
    out.append(response[last:])
    return "".join(out), blocked


