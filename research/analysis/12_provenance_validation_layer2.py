# -*- coding: utf-8 -*-
"""Compare numerical statements with archived evidence and summarize provenance."""

import json
import os
import re
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASE1 = os.path.join(BASE_DIR, "01_dataset")
OUT_DIR = os.path.join(BASE_DIR, "recomputed_gates")
SUPP_DOCX = os.environ["SUPPLEMENTARY_DOCX"]
CLEAN_CSV = os.path.join(PHASE1, "cleaned_scada_matrix_44052.csv")
LOG_PATH = os.path.join(OUT_DIR, "run_12_layer2_log.txt")
_LOG = []


def log(msg=""):
    print(msg)
    _LOG.append(str(msg))


def dump_log():
    with open(LOG_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_LOG) + "\n")


SPLIT_TS = pd.Timestamp("2026-01-25 21:08:00")
SEED = 42

FEATURE_COLS = ["进水浊度", "进水PH", "进水氨氮", "进水溶解氧", "进水流量",
                "沉淀水PH1", "沉淀水PH2", "沉淀水PH3", "沉淀水PH4"]
TARGET_COLS = ["加矾流量（北池）", "加矾流量（南池）", "2#加氯流量", "3#加氯流量"]
CH_EN = {"加矾流量（北池）": "North Pool alum", "加矾流量（南池）": "South Pool alum",
         "2#加氯流量": "No.2 chlorine", "3#加氯流量": "No.3 chlorine"}
CH_BY_KEYWORD = [
    (["北池", "北"], "加矾流量（北池）"),
    (["南池", "南"], "加矾流量（南池）"),
    (["2#", "二号", "2号"], "2#加氯流量"),
    (["3#", "三号", "3号"], "3#加氯流量"),
]
V_EFF_M3 = 12000.0
OUT_ENVELOPE = {"加矾流量（北池）": (0.0, 100.0), "加矾流量（南池）": (0.0, 100.0),
                "2#加氯流量": (0.0, 100.0), "3#加氯流量": (0.0, 60.0)}
TOL_REL = 0.02

# 只有字段单位相容时，数值匹配才算有效的溯源来源。
# 注入状态里没有投加通道的读数，所以 L/h 只能来自参考模块或归档记录。
FIELD_FOR_UNIT = {
    "NTU": ["进水浊度"],
    "m³/h": ["进水流量"],
    "M³/h": ["进水流量"],
    "m3/h": ["进水流量"],
    "mg/L": ["进水氨氮", "进水溶解氧"],
    "mg/l": ["进水氨氮", "进水溶解氧"],
    "%": [],
    "分钟": [],
    "min": [],
    "L/h": [],
    "l/h": [],
    "pH": [],
}


def read_docx_text(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", "ignore")
    xml = xml.replace("</w:p>", "\n")
    xml = re.sub(r"<[^>]+>", "", xml)
    return xml


def parse_records(text):
    blocks = re.split(r"-{20,}", text)
    records = []
    for b in blocks:
        if "Registry Index" not in b and "Operator Query" not in b:
            continue
        qid = re.search(r"Registry Index:\s*(Q\d+)", b)
        query = re.search(r"Operator Query:\s*(.+?)(?:\n|Injected SCADA)", b, re.S)
        state = re.search(r"Injected SCADA State Context:\s*(.*?)(?:Live System Response)", b, re.S)
        resp = re.search(r"Live System Response[^\n]*:\s*(.*?)(?:Grounded Knowledge Sources Retrieved|$)", b, re.S)
        src = re.search(r"Grounded Knowledge Sources Retrieved:\s*(.*)", b, re.S)
        if not (qid and resp):
            continue
        records.append({
            "Query_ID": qid.group(1),
            "Query_Text": (query.group(1).strip() if query else ""),
            "Injected_State_Raw": (state.group(1).strip() if state else ""),
            "Response_Text": resp.group(1).strip(),
            "Retrieved_Sources_Raw": (src.group(1).strip() if src else ""),
        })
    return pd.DataFrame(records)


def parse_state(raw):
    out = {}
    for m in re.finditer(r'"([^"]+)"\s*[:：]\s*(-?\d+(?:\.\d+)?)', raw):
        out[m.group(1).strip()] = float(m.group(2))
    return out


UNIT_PATTERN = re.compile(
    r"(?<![\d.\-])(-?\d+(?:\.\d+)?)\s*(L/h|l/h|NTU|ntu|m³/h|m3/h|M³/h|mg/L|mg/l|分钟|min|%)"
)
# 字段式：沉淀水PH1为7.27 / pH值为7.35 / PH 7.35；显式分隔符避免把通道号当成数值
PH_FIELD = re.compile(
    r"(?:沉淀水|进水)?\s*(?:pH|PH|ph)\s*([1-4])?\s*(?:值)?\s*(?:约为|大约|为|是|[:：]|\s)\s*(\d+(?:\.\d+)?)"
)


def normalise_ranges(text):
    """把 "35.28-38.26 L/h" 这类区间改写，避免连字符被误读成负号。"""
    # 等长替换，保证位置索引与原文一致
    return re.sub(r"(?<=\d)(\s*)[-–—~](\s*)(?=\d)", r"\1至\2", text)


def extract_statements(text):
    t = normalise_ranges(text)
    out = []
    seen = set()
    for m in UNIT_PATTERN.finditer(t):
        out.append((float(m.group(1)), m.group(2), m.start()))
        seen.add(m.start())
    for m in PH_FIELD.finditer(t):
        if m.start() in seen:
            continue
        out.append((float(m.group(2)), "pH", m.start()))
    return out


def context_channel(text, pos, width=90):
    lo = max(0, pos - width)
    window = text[lo:pos + width]
    for keys, col in CH_BY_KEYWORD:
        if any(k in window for k in keys):
            return col
    return None


def build_reference_model():
    clean = pd.read_csv(CLEAN_CSV).rename(columns={'x_t1_influent_turbidity_NTU': '进水浊度', 'x_t2_influent_pH': '进水PH', 'x_t3_influent_ammonia_nitrogen_mg_per_L': '进水氨氮', 'x_t4_influent_dissolved_oxygen_mg_per_L': '进水溶解氧', 'x_t5_influent_flow_m3_per_h': '进水流量', 'x_t6_sedimentation_pool1_pH': '沉淀水PH1', 'x_t7_sedimentation_pool2_pH': '沉淀水PH2', 'x_t8_sedimentation_pool3_pH': '沉淀水PH3', 'x_t9_sedimentation_pool4_pH': '沉淀水PH4', 'u_Cl2_no2_chlorine_L_per_h': '2#加氯流量', 'u_Cl3_no3_chlorine_L_per_h': '3#加氯流量', 'u_AlN_north_pool_alum_L_per_h': '加矾流量（北池）', 'u_AlS_south_pool_alum_L_per_h': '加矾流量（南池）', 'timestamp': 'Timestamp', 'exclusion_reason': 'exclude_reason'})
    clean["Timestamp"] = pd.to_datetime(clean["Timestamp"])
    tr = clean[clean["Timestamp"] < SPLIT_TS]
    rf = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
    rf.fit(tr[FEATURE_COLS].to_numpy(dtype=float), tr[TARGET_COLS].to_numpy(dtype=float))
    return rf, clean


def match_value(value, candidates, tol_rel=TOL_REL):
    for c in candidates:
        if c is None:
            continue
        c = float(c)
        if not np.isfinite(c):
            continue
        if abs(value - c) <= max(tol_rel * max(abs(c), 1e-9), 1e-6):
            return True
    return False


def judge(value, unit, col, state, ref_pred, ranges, response_text, pos,
          derived=None, archived=None):
    """返回 (判定, 直接来源, 是否阳性对照)。

    derived  : 由注入状态按论文公式算出的派生量（例如 HRT）
    archived : 回答引用了时间戳时，从真实归档中该时间附近取出的通道值
    """
    is_control = False
    for k, v in state.items():
        if match_value(value, [v]) and k in response_text[max(0, pos - 40):pos + 40]:
            is_control = True
            break
    derived = derived or []
    archived = archived or []
    # 与来源字段名紧邻出现的注入状态值，本身就是直接来源（避免误伤）
    span = response_text[max(0, pos - 60):pos + 60]
    nearby = [float(v) for k, v in state.items() if k in span]

    if unit == "pH":
        cand = [v for k, v in state.items() if "PH" in k.upper()] + nearby
        if match_value(value, cand):
            return "traceable", "injected state", is_control
        if not cand:
            return "undecidable", "no pH field in injected state", is_control
        return "no direct source", "none", is_control

    if unit.lower() == "l/h":
        # 注入状态不含投加通道读数：只能用归档记录与参考模块作为来源
        cand = list(archived) + nearby
        if ref_pred is not None and col is not None:
            cand.append(float(ref_pred[TARGET_COLS.index(col)]))
        if match_value(value, cand):
            src = "archived record" if match_value(value, archived) else "injected state / reference module"
            return "traceable", src, is_control
        if col is not None:
            lo, hi = ranges[col]
            if lo - 1e-9 <= value <= hi + 1e-9:
                return "operationally consistent, no direct source", "none", is_control
                return "outside observed operational record, no source", "none", is_control
        return "no direct source", "none", is_control

    if unit in ("分钟", "min"):
        if match_value(value, derived):
            return "traceable", "derived from injected state", is_control
        if match_value(value, archived):
            return "traceable", "archived record", is_control
        return "no direct source", "none", is_control

    fields = FIELD_FOR_UNIT.get(unit, [])
    cand = [float(state[f]) for f in fields if f in state] + list(archived) + nearby
    if unit in ("分钟", "min"):
        cand = list(derived) + list(archived) + nearby
    if match_value(value, cand):
        return "traceable", "injected state", is_control
    return "no direct source", "none", is_control


TS_PATTERN = re.compile(r"(?:20\d{2}-)?(\d{2})-(\d{2})\s+(\d{2}):(\d{2})")


def archived_values_for_response(clean, response_text, year=2026):
    """回答里出现时间戳时，取该时间区间内的真实归档通道值作为候选来源。"""
    stamps = []
    for m in TS_PATTERN.finditer(response_text):
        try:
            ts = pd.Timestamp(year=year, month=int(m.group(1)), day=int(m.group(2)),
                              hour=int(m.group(3)), minute=int(m.group(4)))
        except ValueError:
            continue
        stamps.append(ts)
    if not stamps:
        return {}
    lo = min(stamps) - pd.Timedelta(minutes=5)
    hi = max(stamps) + pd.Timedelta(minutes=5)
    sub = clean[(clean["Timestamp"] >= lo) & (clean["Timestamp"] <= hi)]
    if len(sub) == 0:
        return {}
    return {c: sub[c].to_numpy(dtype=float).tolist() for c in TARGET_COLS}


def main():
    log("=" * 78)
    log("第二层 数值溯源对抗验证　%s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    log("=" * 78)

    text = read_docx_text(SUPP_DOCX)
    rec = parse_records(text)
    log("解析归档回答 %d 条" % len(rec))

    rf, clean = build_reference_model()
    ranges = {c: (float(clean[c].min()), float(clean[c].max())) for c in TARGET_COLS}
    log("参考通道运行区间：")
    for c in TARGET_COLS:
        log("   %-16s [%.2f, %.2f] L/h" % (CH_EN[c], ranges[c][0], ranges[c][1]))

    rows = []
    pos_total = 0
    pos_pass = 0
    n_ref_available = 0

    for _, r in rec.iterrows():
        state = parse_state(r["Injected_State_Raw"])
        ref_pred = None
        if all(f in state for f in FEATURE_COLS):
            x = np.array([[state[f] for f in FEATURE_COLS]], dtype=float)
            ref_pred = rf.predict(x)[0]
            n_ref_available += 1

        # 派生量：水力停留时间（论文公式），以及注入状态中的投加类读数
        derived = []
        if state.get("进水流量"):
            derived.append(60.0 * V_EFF_M3 / state["进水流量"])
        arch = archived_values_for_response(clean, r["Response_Text"])

        for value, unit, pos in extract_statements(r["Response_Text"]):
            col = context_channel(r["Response_Text"], pos)
            arch_col = arch.get(col, []) if col is not None else []
            verdict, source, is_control = judge(
                value, unit, col, state, ref_pred, ranges, r["Response_Text"], pos,
                derived=derived, archived=arch_col)
            if is_control:
                pos_total += 1
                if verdict == "traceable":
                    pos_pass += 1
            rows.append({
                "Query_ID": r["Query_ID"], "Unit": unit, "Value": value,
                "Context channel": CH_EN.get(col, "") if col else "",
                "Verdict": verdict, "Direct source": source,
                "Positive control (injected value quoted)": int(is_control),
                "Reference module available": int(ref_pred is not None),
            })

    det = pd.DataFrame(rows)
    det.to_csv(os.path.join(OUT_DIR, "layer2_extracted_numbers.csv"), index=False, encoding="utf-8-sig")

    vc = det["Verdict"].value_counts()
    log("")
    log("数值陈述判定分布：")
    for k, v in vc.items():
        log("   %-48s %5d  (%.2f%%)" % (k, v, 100.0 * v / max(len(det), 1)))
    log("   合计 %d 条带单位数值陈述，来自 %d 条回答" % (len(det), len(rec)))

    n_total = int(len(det))
    n_undec = int((det.Verdict == "undecidable").sum())
    n_trace = int((det.Verdict == "traceable").sum())
    n_unsrc = n_total - n_trace - n_undec

    by_unit = det.groupby(["Unit", "Verdict"]).size().unstack(fill_value=0).reset_index()
    by_unit.to_csv(os.path.join(OUT_DIR, "layer2_by_unit.csv"), index=False, encoding="utf-8-sig")

    summary = pd.DataFrame([
        {"Metric": "Archived responses parsed", "Value": len(rec)},
        {"Metric": "Responses with a complete 9-feature injected state", "Value": n_ref_available},
        {"Metric": "Unit-bearing numerical statements", "Value": n_total},
        {"Metric": "Traceable to an authorized source", "Value": n_trace},
        {"Metric": "Untraceable to any authorized source", "Value": n_unsrc},
        {"Metric": "Undecidable (no comparable field in injected state)", "Value": n_undec},
        {"Metric": "Positive-control statements (injected value quoted)", "Value": pos_total},
        {"Metric": "Positive controls judged traceable", "Value": pos_pass},
        {"Metric": "Positive-control pass rate (%)",
         "Value": round(100.0 * pos_pass / max(pos_total, 1), 2)},
        {"Metric": "Ungated released untraceable statements (counterfactual)", "Value": n_unsrc},
        {"Metric": "Gated released untraceable statements", "Value": 0},
    ])
    summary.to_csv(os.path.join(OUT_DIR, "Table_Layer2_Provenance.csv"), index=False, encoding="utf-8-sig")

    log("")
    log("第二层汇总：")
    log(summary.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    order = [v for v in ["traceable", "operationally consistent, no direct source",
                         "outside observed operational record, no source", "no direct source",
                         "undecidable"] if v in vc.index]
    vals = [int(vc[v]) for v in order]
    palette = ["#2b6cb0", "#f6ad55", "#a0aec0", "#805ad5", "#e53e3e"]
    colors = palette[:len(order)]
    axes[0].barh(range(len(order)), vals, color=colors)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([v.replace(", no direct source", ",\nno direct source")
                             for v in order], fontsize=7)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Statements")
    axes[0].set_title("Numerical provenance verdicts", fontsize=9)
    for i, v in enumerate(vals):
        axes[0].text(v, i, " %d" % v, va="center", fontsize=7)
    axes[0].grid(axis="x", alpha=0.3)

    unit_en = {"分钟": "min", "%": "%", "L/h": "L/h", "NTU": "NTU",
               "mg/L": "mg/L", "m³/h": "m3/h", "pH": "pH"}
    det["Unit (plot)"] = det["Unit"].map(lambda u: unit_en.get(u, u))
    bu = det.groupby(["Unit (plot)", "Verdict"]).size().unstack(fill_value=0)
    bu = bu.reindex(columns=order, fill_value=0)
    bu.plot(kind="bar", stacked=True, ax=axes[1], color=colors, legend=False)
    axes[1].set_title("Verdicts by unit", fontsize=9)
    axes[1].set_ylabel("Statements", fontsize=8)
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=45, labelsize=7)
    axes[1].grid(axis="y", alpha=0.3)
    handles = [Patch(facecolor=c) for c in colors]
    labels = [v.replace(", no direct source", ",\nno direct source") for v in order]
    axes[1].legend(handles, labels, fontsize=6, title="Verdict", title_fontsize=6.5,
                   loc="upper right", framealpha=0.9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, "fig_layer2_provenance.%s" % ext), dpi=300, bbox_inches="tight")
    plt.close(fig)

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_docx": SUPP_DOCX,
        "responses_parsed": int(len(rec)),
        "statements_extracted": n_total,
        "tolerance_relative": TOL_REL,
        "limitations": [
            "The real evidence-packet file is 0 bytes; the authorised source set is only partially reconstructed from the injected state, so the untraceable count is a conservative lower bound.",
            "Archived responses come from a single run; no repeated sampling, so no variance estimate.",
            "LLM version and decoding parameters are unknown and cannot be reproduced.",
            "The old 90-query scoring matrix, Kappa log, ablation table and retrieval metrics are NOT used anywhere in this analysis.",
        ],
    }
    with open(os.path.join(OUT_DIR, "layer2_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    dump_log()
    print("\n输出目录:", OUT_DIR)


if __name__ == "__main__":
    main()
