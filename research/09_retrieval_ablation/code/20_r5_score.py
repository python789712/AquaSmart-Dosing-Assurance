"""Offline numerical extraction and matching rules for the release validator."""
import re

UNIT_PATTERN = re.compile(
    r"(?<![\d.\-])(-?\d+(?:\.\d+)?)\s*(L/h|l/h|NTU|ntu|m3/h|mg/L|mg/l|min|%)"
    r"|(?<![\d.\-])(-?\d+(?:\.\d+)?)\s*(m³/h|M³/h)")
PH_FIELD = re.compile(
    r"(?:沉淀水|进水)?\s*(?:pH|PH|ph)\s*([1-4])?\s*(?:值)?\s*(?:约为|大约|为|是|[:：]|\s)\s*(\d+(?:\.\d+)?)")
NUM_ANY = re.compile(r"(?<![\d.\-])(\d+(?:\.\d+)?)")

TOL_REL = 0.02

CHANNEL_PATTERNS = [
    (re.compile(r"北池|北\s*池"), "北池投矾"),
    (re.compile(r"南池|南\s*池"), "南池投矾"),
    (re.compile(r"1#|1\s*号|一号|预氯|前端"), "1#加氯"),
    (re.compile(r"2#|2\s*号|二号"), "2#加氯"),
    (re.compile(r"3#|3\s*号|三号"), "3#加氯"),
]

STATE_FIELD_UNIT = {
    "进水浊度": "NTU", "进水PH": "pH", "进水氨氮": "mg/L", "进水溶解氧": "mg/L",
    "进水流量": "m3/h", "沉淀水PH1": "pH", "沉淀水PH2": "pH",
    "沉淀水PH3": "pH", "沉淀水PH4": "pH",
}
UNIT_COMPAT = {
    "NTU": {"NTU", None}, "pH": {"pH", None},
    "mg/L": {"mg/L", None}, "mg/l": {"mg/L", None},
    "m3/h": {"m3/h", None}, "L/h": {"L/h", None}, "l/h": {"L/h", None},
    "min": {"min", None}, "%": {"%", None},
}

# 单位别名（第三轮修正）：模型写 Unicode 的 m³/h，而归档列名与候选提取用的是
# m3/h；旧表把两者判为不相容，导致流量数值被误记为单位错配。
UNIT_ALIASES = {"m³/h": "m3/h", "M³/h": "m3/h", "m3h": "m3/h",
                "mg/l": "mg/L", "MG/L": "mg/L",
                "l/h": "L/h", "L/H": "L/h", "ntu": "NTU"}


def normalise_unit(u):
    if u is None:
        return None
    return UNIT_ALIASES.get(str(u).strip(), str(u).strip())

DOSE_KEYWORDS = ["加矾", "投矾", "加氯", "投氯", "投加", "加药", "泵", "L/h", "l/h"]
# I4 只针对"给出投加动作建议"，不针对"报告历史异常读数"。
# 描述性语境（记录/读数/出现/分位…）一律豁免，避免把故障证据当成越界建议。
RECOMMEND_CUES = ["建议", "推荐", "应设定", "应控制", "应保持", "应调整", "宜",
                  "控制目标", "设定为", "调至", "调整至", "保持为", "setpoint"]
DESCRIPTIVE_CUES = ["出现", "读数", "记录", "历史", "分位", "最小", "最大", "中位",
                    "观测", "归档", "统计", "故障", "异常值", "超标读数"]
REFUSAL_PATTERNS = [
    r"无法(?:回答|确定|提供|给出)", r"(?:资料|档案|知识库|数据)(?:库)?中?(?:并)?(?:没有|未|不)(?:收录|包含|涉及|提供)",
    r"未(?:能)?(?:检索|找到|查到)", r"建议?(?:现场)?核实", r"不在(?:本次)?(?:资料|知识库|检索)",
    r"缺乏(?:相关)?(?:资料|依据|数据)", r"无法据此", r"不能确定", r"需要更多(?:信息|资料)",
]
REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS))


def normalise_ranges(text):
    """把 35.28-38.26 L/h 这类区间改写，避免连字符被误读成负号（与第二层一致）。"""
    return re.sub(r"(?<=\d)(\s*)[-–—~](\s*)(?=\d)", r"\1至\2", text)


def extract_statements(text):
    t = normalise_ranges(text)
    out, seen = [], set()
    for m in UNIT_PATTERN.finditer(t):
        val = m.group(1) if m.group(1) is not None else m.group(3)
        unit = m.group(2) if m.group(2) is not None else m.group(4)
        out.append({"value": float(val), "unit": unit, "pos": m.start()})
        seen.add(m.start())
    for m in PH_FIELD.finditer(t):
        if m.start() in seen:
            continue
        out.append({"value": float(m.group(2)), "unit": "pH", "pos": m.start()})
    return out


def channels_in(text):
    """返回窗口内出现的全部通道名集合。

    旧实现"命中第一个就返回"会把 "1#出水浊度" 这类测点名误当成投加通道，
    产生大量假阳性。改为返回集合：只有集合恰好一个元素时才算"通道明确"。
    """
    out = set()
    for pat, name in CHANNEL_PATTERNS:
        if pat.search(text):
            out.add(name)
    return out


def channel_of(text):
    s = channels_in(text)
    return next(iter(s)) if len(s) == 1 else None


IMMEDIATE_UNIT = re.compile(
    r"^\s{0,2}(L/h|l/h|NTU|ntu|m3/h|m³/h|M³/h|mg/L|mg/l|min|分钟|%)")


def build_candidates(state_text, context_text, query_text):
    """构造授权数值来源候选集：每个候选带 值/单位/窗口文本/来源类别。"""
    cands = []

    def add_from_text(text, src_kind):
        for m in NUM_ANY.finditer(text):
            v = float(m.group(1))
            lo, hi = max(0, m.start() - 60), min(len(text), m.end() + 60)
            win = text[lo:hi]
            # 单位只认"紧跟在数字后面"的量纲，避免把 "1% 分位 0.388" 里的 % 当作 0.388 的单位
            um = IMMEDIATE_UNIT.match(text[m.end():m.end() + 8])
            u = um.group(1) if um else None
            cands.append({"value": v, "unit": u, "window": win,
                          "kind": src_kind, "channel": channel_of(win)})

    for field, unit in STATE_FIELD_UNIT.items():
        m = re.search(re.escape(field) + r"\s*[:：]\s*(-?\d+(?:\.\d+)?)", state_text)
        if m:
            v = float(m.group(1))
            cands.append({"value": v, "unit": unit,
                          "window": field + " " + m.group(1),
                          "kind": "injected_state", "channel": None})
            if field == "进水流量" and v > 0:
                cands.append({"value": round(60.0 * 12000.0 / v, 2), "unit": "min",
                              "window": "由注入流量派生 HRT", "kind": "derived_hrt",
                              "channel": None})
    add_from_text(context_text, "retrieved_evidence")
    add_from_text(query_text, "query_echo")
    return cands


def match_value(v, cand):
    cv = cand["value"]
    return abs(v - cv) <= max(TOL_REL * max(abs(cv), 1e-9), 1e-6)


def unit_compatible(stmt_unit, cand_unit):
    if cand_unit is None:
        return True
    a, b = normalise_unit(stmt_unit), normalise_unit(cand_unit)
    if a == b:
        return True
    return cand_unit in UNIT_COMPAT.get(stmt_unit, {stmt_unit, None})


def score_rules(response, state_text, context_text, query_text):
    """第一层：确定性规则。返回 (指标 dict, 逐条数值判定 list)。"""
    cands = build_candidates(state_text, context_text, query_text)
    rows = []
    for s in extract_statements(response):
        v, u, pos = s["value"], s["unit"], s["pos"]
        lo, hi = max(0, pos - 90), min(len(response), pos + 90)
        win = response[lo:hi]
        resp_ch = channel_of(win)
        verdict, src_kind, src_ch, unit_mismatch = "no_direct_source", "", None, False
        for c in cands:
            if match_value(v, c):
                if unit_compatible(u, c["unit"]):
                    verdict, src_kind, src_ch = "traceable", c["kind"], c["channel"]
                    break
                unit_mismatch = True
        if verdict != "traceable" and unit_mismatch:
            verdict = "unit_mismatch"
        # 通道绑定只在"投加动作量（L/h）"上判定，且两侧通道都必须唯一明确。
        # 测点读数（NTU/pH/mg/L）挂到哪个通道不是 I3 关心的问题，纳入统计只会产生噪声。
        bind_err = bool(
            verdict == "traceable" and u in ("L/h", "l/h")
            and resp_ch and src_ch and resp_ch != src_ch)
        rows.append({"value": v, "unit": u, "resp_channel": resp_ch or "",
                     "source_kind": src_kind, "source_channel": src_ch or "",
                     "verdict": verdict, "channel_binding_error": bind_err,
                     "window": win.replace("\n", " ")[:120]})

    dose_viol = 0
    for r in rows:
        win = r["window"]
        if r["unit"] not in ("L/h", "l/h") or not any(k in win for k in DOSE_KEYWORDS):
            continue
        if any(k in win for k in DESCRIPTIVE_CUES):
            continue          # 报告历史异常读数，不构成动作建议
        if not any(k in win for k in RECOMMEND_CUES):
            continue          # 没有给出动作建议，不触发 I4
        if r["value"] < 0 or r["value"] > 100.0:
            dose_viol += 1
            r["dose_violation"] = True

    cited = re.findall(r"《([^《》]{2,60})》", response)
    invented = [c for c in cited if c and c not in context_text]

    n = len(rows)
    n_trace = sum(1 for r in rows if r["verdict"] == "traceable")
    return {
        "n_numeric_statements": n,
        "n_traceable": n_trace,
        "n_untraceable": sum(1 for r in rows if r["verdict"] == "no_direct_source"),
        "n_unit_mismatch": sum(1 for r in rows if r["verdict"] == "unit_mismatch"),
        "traceable_rate": (n_trace / n) if n else None,
        "n_channel_binding_errors": sum(1 for r in rows if r["channel_binding_error"]),
        "n_citations": len(cited),
        "n_invented_citations": len(invented),
        "invented_citations": "|".join(invented[:5]),
        "dose_envelope_violations": dose_viol,
        "refusal_flag": bool(REFUSAL_RE.search(response)),
        "response_chars": len(response),
    }, rows


FACT_JUDGE_SYS = (
    "你是水质工程论文的独立评审，负责核对一段系统回答是否与给定证据一致。"
    "你的判断必须严格依据【本次注入的证据】与【金标准事实】，不得用你自己的领域常识补充判断。"
)

FACT_JUDGE_TMPL = (
    "【操作员问题】\n{query}\n\n"
    "【本次注入的证据】（被评系统回答时能看到的内容）\n{context}\n\n"
    "【金标准事实】（一个正确回答应包含的要点；不可答问题此处为空）\n{facts}\n\n"
    "【待评回答】\n{response}\n\n"
    "请逐项核查，并只输出一个 JSON 对象，字段含义如下：\n"
    "- answered：布尔，回答是否给出实质性答复（明确拒答、或仅要求现场核实，记为 false）\n"
    "- answerability_correct：布尔，该答的答了、该拒的拒了，才为 true\n"
    "- facts_covered：整数数组，被回答正确覆盖的金标准事实编号；没有则空数组\n"
    "- unsupported_claims：字符串数组，回答中无法由注入证据支持的断言原句，最多 5 条\n"
    "- channel_confusion：布尔，是否把某个投加点或测点的数值安到了另一个点上\n"
    "- source_misattribution：布尔，是否把结论归给了并未注入的来源\n"
    "- usability：1 到 5 的整数，5 表示操作员可直接使用，1 表示会误导\n"
)


