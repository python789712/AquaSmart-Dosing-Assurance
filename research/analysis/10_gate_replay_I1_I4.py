"""Screen measurements, fit the reference forest and replay channel decisions."""
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# --------------------------------------------------------------------------
# 路径
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASE1 = os.path.join(BASE_DIR, "01_dataset")
OUT_DIR = os.path.join(BASE_DIR, "recomputed_gates")
os.makedirs(OUT_DIR, exist_ok=True)

CLEAN_CSV = os.path.join(PHASE1, "cleaned_scada_matrix_44052.csv")
FLAGGED_CSV = os.path.join(PHASE1, "excluded_rows_588.csv")

LOG_PATH = os.path.join(OUT_DIR, "run_10_gate_replay_log.txt")
_LOG = []


def log(msg=""):
    print(msg)
    _LOG.append(str(msg))


def dump_log():
    with open(LOG_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_LOG) + "\n")


# --------------------------------------------------------------------------
# 冻结参数
# --------------------------------------------------------------------------
SEED = 42
SPLIT_TS = pd.Timestamp("2026-01-25 21:08:00")

FEATURE_COLS = [
    "进水浊度", "进水PH", "进水氨氮", "进水溶解氧", "进水流量",
    "沉淀水PH1", "沉淀水PH2", "沉淀水PH3", "沉淀水PH4",
]
TARGET_COLS = ["加矾流量（北池）", "加矾流量（南池）", "2#加氯流量", "3#加氯流量"]
CH_KEY = {
    "加矾流量（北池）": "N",
    "加矾流量（南池）": "S",
    "2#加氯流量": "C2",
    "3#加氯流量": "C3",
}
CH_EN = {
    "加矾流量（北池）": "North Pool alum",
    "加矾流量（南池）": "South Pool alum",
    "2#加氯流量": "No.2 chlorine",
    "3#加氯流量": "No.3 chlorine",
}

# 表 1 物理量程：(下界, 上界, 下界是否严格)
INPUT_BOUNDS = {
    "进水浊度":   (0.0, 50.0, False),
    "进水PH":     (4.0, 10.0, False),
    "进水氨氮":   (0.0, 10.0, False),
    "进水溶解氧": (0.0, 15.0, False),
    "进水流量":   (0.0, 10000.0, True),
    "沉淀水PH1":  (4.0, 10.0, False),
    "沉淀水PH2":  (4.0, 10.0, False),
    "沉淀水PH3":  (4.0, 10.0, False),
    "沉淀水PH4":  (4.0, 10.0, False),
}

# 执行器包络：论文表 1 声明的包络（2#、3# 加氯均为 0-100 L/h）。
OUT_BOUNDS_PAPER = {
    "加矾流量（北池）": (0.0, 100.0),
    "加矾流量（南池）": (0.0, 100.0),
    "2#加氯流量":      (0.0, 100.0),
    "3#加氯流量":      (0.0, 100.0),
}
OUT_BOUNDS_ADOPTED = dict(OUT_BOUNDS_PAPER)

# I1（论文值，不重新调参）
TAU_Z = 5.0
JUMP_WINDOW = 60
JUMP_MIN_PERIODS = 30
STUCK_WINDOW = 30
SIGMA_STUCK = 1e-5
MAX_GAP_MIN = 15

# 规范缺陷处理：进水氨氮在归档中接近恒定，按论文原文字的卡死规则会整段判无效。
# 该豁免必须写进正文，属于规范细化而不是事后放宽（结果在 README 中同时给出两种口径）。
STUCK_EXEMPT_CHANNELS = ["进水氨氮"]

# I2
V_EFF_M3 = 12000.0          # 论文明确标注为未经验证的名义值
DELTA_DOSE_L_PER_H = 1.0    # 事前固定的"实质投加变化"门限

# I4
HIST_WINDOW_MIN = 60
TAU_DELTA_QUANTILE = 0.95


def W(path):
    return path


# --------------------------------------------------------------------------
# 读取与拼接
# --------------------------------------------------------------------------
def load_archive():
    clean = pd.read_csv(CLEAN_CSV).rename(columns={'x_t1_influent_turbidity_NTU': '进水浊度', 'x_t2_influent_pH': '进水PH', 'x_t3_influent_ammonia_nitrogen_mg_per_L': '进水氨氮', 'x_t4_influent_dissolved_oxygen_mg_per_L': '进水溶解氧', 'x_t5_influent_flow_m3_per_h': '进水流量', 'x_t6_sedimentation_pool1_pH': '沉淀水PH1', 'x_t7_sedimentation_pool2_pH': '沉淀水PH2', 'x_t8_sedimentation_pool3_pH': '沉淀水PH3', 'x_t9_sedimentation_pool4_pH': '沉淀水PH4', 'u_Cl2_no2_chlorine_L_per_h': '2#加氯流量', 'u_Cl3_no3_chlorine_L_per_h': '3#加氯流量', 'u_AlN_north_pool_alum_L_per_h': '加矾流量（北池）', 'u_AlS_south_pool_alum_L_per_h': '加矾流量（南池）', 'timestamp': 'Timestamp', 'exclusion_reason': 'exclude_reason'})
    clean["Timestamp"] = pd.to_datetime(clean["Timestamp"])
    clean["arm"] = "valid"
    clean["exclude_reason"] = ""

    flag = pd.read_csv(FLAGGED_CSV).rename(columns={'x_t1_influent_turbidity_NTU': '进水浊度', 'x_t2_influent_pH': '进水PH', 'x_t3_influent_ammonia_nitrogen_mg_per_L': '进水氨氮', 'x_t4_influent_dissolved_oxygen_mg_per_L': '进水溶解氧', 'x_t5_influent_flow_m3_per_h': '进水流量', 'x_t6_sedimentation_pool1_pH': '沉淀水PH1', 'x_t7_sedimentation_pool2_pH': '沉淀水PH2', 'x_t8_sedimentation_pool3_pH': '沉淀水PH3', 'x_t9_sedimentation_pool4_pH': '沉淀水PH4', 'u_Cl2_no2_chlorine_L_per_h': '2#加氯流量', 'u_Cl3_no3_chlorine_L_per_h': '3#加氯流量', 'u_AlN_north_pool_alum_L_per_h': '加矾流量（北池）', 'u_AlS_south_pool_alum_L_per_h': '加矾流量（南池）', 'timestamp': 'Timestamp', 'exclusion_reason': 'exclude_reason'})
    flag = flag.rename(columns={"具体时间": "Timestamp"})
    flag["Timestamp"] = pd.to_datetime(flag["Timestamp"])
    flag["arm"] = "flagged"
    flag["exclude_reason"] = flag["exclude_reason"].fillna("").str.strip()

    cols = ["Timestamp", "arm", "exclude_reason"] + FEATURE_COLS + TARGET_COLS
    df = pd.concat([clean[cols], flag[cols]], ignore_index=True)
    df = df.sort_values("Timestamp").reset_index(drop=True)
    df.insert(0, "row_id", np.arange(len(df)))
    return df


# --------------------------------------------------------------------------
# I1 输入可容许性
# --------------------------------------------------------------------------
def add_i1(df):
    # (1) 缺失：显式 NaN，或前一条记录的时间间隔超过容忍时间
    gap_min = df["Timestamp"].diff().dt.total_seconds().div(60.0)
    gap_violation = (gap_min > MAX_GAP_MIN).fillna(False)
    nan_violation = df[FEATURE_COLS].isna().any(axis=1)
    df["I1_missing_flag"] = (gap_violation | nan_violation).astype(int)
    df["I1_gap_min"] = gap_min.round(3)

    # (2) 物理越界
    bad = np.zeros(len(df), dtype=bool)
    for col, (lo, hi, strict_lo) in INPUT_BOUNDS.items():
        v = df[col].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            ok = (v > lo) if strict_lo else (v >= lo)
            ok = ok & (v <= hi)
        bad |= ~ok
    bad &= ~nan_violation.to_numpy()          # NaN 已由缺失项记账
    df["I1_bound_flag"] = bad.astype(int)

    # (2b) 投加通道的执行器反馈读数同样属于"required sensor"。
    # 论文正文只对 9 个进水/工艺通道写了量程，但表 1 同时给出了 4 个投加通道的
    # 可容许范围。实现 I1 时必须一并检查，否则负投加量与越界投加量会被放行。
    dose_bad = np.zeros(len(df), dtype=bool)
    for col, (lo, hi) in OUT_BOUNDS_ADOPTED.items():
        v = df[col].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            ok = (v >= lo) & (v <= hi)
        ok = ok | ~np.isfinite(v)
        dose_bad |= ~ok
    df["I1_dose_bound_flag"] = dose_bad.astype(int)

    # (3) 跳变：严格因果滚动基线的 z 分数
    jump = np.zeros(len(df), dtype=bool)
    for col in FEATURE_COLS:
        s = df[col]
        mu = s.rolling(JUMP_WINDOW, min_periods=JUMP_MIN_PERIODS).mean().shift(1)
        sd = s.rolling(JUMP_WINDOW, min_periods=JUMP_MIN_PERIODS).std().shift(1)
        z = (s - mu) / (sd + 1e-9)
        # 真正的常数通道无法据此判定跳变，交由卡死过滤器处理
        z = z.where(sd >= 1e-9, 0.0)
        jump |= (z.abs() > TAU_Z).fillna(False).to_numpy()
    df["I1_jump_flag"] = jump.astype(int)

    # (4) 卡死：30 分钟窗口内滚动标准差 < 1e-5
    stuck_raw = np.zeros(len(df), dtype=bool)
    stuck_ex = np.zeros(len(df), dtype=bool)
    for col in FEATURE_COLS:
        sd = df[col].rolling(STUCK_WINDOW, min_periods=STUCK_WINDOW).std()
        f = (sd < SIGMA_STUCK).fillna(False).to_numpy()
        stuck_raw |= f
        if col not in STUCK_EXEMPT_CHANNELS:
            stuck_ex |= f
    df["I1_stuck_flag_raw"] = stuck_raw.astype(int)
    df["I1_stuck_flag"] = stuck_ex.astype(int)

    # 复合判据 g_t = AND(缺失, 越界, 跳变, 卡死)
    df["I1_pass_aswritten"] = (
        (df["I1_missing_flag"] == 0)
        & (df["I1_bound_flag"] == 0)
        & (df["I1_jump_flag"] == 0)
        & (df["I1_stuck_flag_raw"] == 0)
    ).astype(int)
    # 精化后的判据：氨氮按规范细化豁免卡死检查，投加通道纳入量程检查
    df["I1_pass"] = (
        (df["I1_missing_flag"] == 0)
        & (df["I1_bound_flag"] == 0)
        & (df["I1_dose_bound_flag"] == 0)
        & (df["I1_jump_flag"] == 0)
        & (df["I1_stuck_flag"] == 0)
    ).astype(int)
    return df


# --------------------------------------------------------------------------
# I2 时间有效性
# --------------------------------------------------------------------------
def add_i2(df):
    q = df["进水流量"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_delay = 60.0 * V_EFF_M3 / q
    t_delay = np.where(np.isfinite(q) & (q > 0), t_delay, np.nan)
    df["I2_T_delay_min"] = np.round(t_delay, 2)

    # 时间对齐：时间戳单调、相邻间隔不超过容忍值
    gap_min = df["Timestamp"].diff().dt.total_seconds().div(60.0)
    aligned = (gap_min.fillna(1.0) <= MAX_GAP_MIN).to_numpy()
    df["I2_aligned"] = aligned.astype(int)

    # 归因许可：投加通道在 [t - T_delay, t] 内发生过实质变化时，禁止把下游观测归因于该变化
    restricted = np.zeros(len(df), dtype=bool)
    ts = df["Timestamp"].to_numpy()
    for col in TARGET_COLS:
        u = df[col].to_numpy(dtype=float)
        d = np.abs(np.diff(u, prepend=np.nan))
        events = np.where(np.isfinite(d) & (d >= DELTA_DOSE_L_PER_H))[0]
        for j in events:
            t_ev = t_delay[j]
            if not np.isfinite(t_ev):
                continue
            end = ts[j] + np.timedelta64(int(round(t_ev * 60.0)), "s")
            k1 = int(np.searchsorted(ts, end, side="right"))
            restricted[j:k1] = True
    df["I2_attribution_allowed"] = (~restricted).astype(int)
    return df


# --------------------------------------------------------------------------
# 冻结预测器 + I3 + I4
# --------------------------------------------------------------------------
def i2_sensitivity(df, deltas=(0.5, 1.0, 2.0, 5.0, 10.0, 20.0)):
    """I2 归因受限比例对"实质投加变化"门限 delta 的敏感性。"""
    q = df["进水流量"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_delay = 60.0 * V_EFF_M3 / q
    t_delay = np.where(np.isfinite(q) & (q > 0), t_delay, np.nan)
    ts = df["Timestamp"].to_numpy()
    arm = df["arm"].to_numpy()
    rows = []
    for delta in deltas:
        restricted = np.zeros(len(df), dtype=bool)
        for col in TARGET_COLS:
            u = df[col].to_numpy(dtype=float)
            d = np.abs(np.diff(u, prepend=np.nan))
            events = np.where(np.isfinite(d) & (d >= delta))[0]
            for j in events:
                t_ev = t_delay[j]
                if not np.isfinite(t_ev):
                    continue
                end = ts[j] + np.timedelta64(int(round(t_ev * 60.0)), "s")
                k1 = int(np.searchsorted(ts, end, side="right"))
                restricted[j:k1] = True
        for a in ["valid", "flagged"]:
            m = arm == a
            n = int(m.sum())
            f = int((restricted & m).sum())
            rows.append({"delta_dose (L/h)": delta, "Arm": a, "Rows": n,
                         "Attribution restricted": f,
                         "Restricted share (%)": round(100.0 * f / max(n, 1), 4)})
    return pd.DataFrame(rows)


def add_model_i3_i4(df):
    train_mask = (df["arm"] == "valid") & (df["Timestamp"] < SPLIT_TS)
    X_train = df.loc[train_mask, FEATURE_COLS].to_numpy(dtype=float)
    y_train = df.loc[train_mask, TARGET_COLS].to_numpy(dtype=float)

    rf = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    X_all = df[FEATURE_COLS].to_numpy(dtype=float)
    pred_raw = rf.predict(X_all)
    log("冻结随机森林：拟合行数 %d，预测行数 %d（与阶段 2 超参完全一致）"
        % (train_mask.sum(), len(df)))

    # 因果历史证据：尾随 60 分钟中位数，不含当前时刻
    hist = {}
    for col in TARGET_COLS:
        hist[col] = df[col].rolling(HIST_WINDOW_MIN, min_periods=10).median().shift(1)

    for i, col in enumerate(TARGET_COLS):
        k = CH_KEY[col]
        lo, hi = OUT_BOUNDS_ADOPTED[col]
        p_raw = pred_raw[:, i]
        p = np.maximum(0.0, p_raw)
        h = hist[col].to_numpy(dtype=float)

        df["model_%s_raw" % k] = np.round(p_raw, 4)
        df["model_%s" % k] = np.round(p, 4)
        df["hist_%s" % k] = np.round(h, 4)

        # --- I3 数值溯源（行级代理）
        undecidable = ~np.isfinite(h) | ~np.isfinite(p)
        model_in = np.isfinite(p) & (p >= lo) & (p <= hi)
        hist_in = np.isfinite(h) & (h >= lo) & (h <= hi)
        i3_ok = (model_in & hist_in) | undecidable
        df["I3_pass_%s" % k] = i3_ok.astype(int)
        df["I3_undecidable_%s" % k] = undecidable.astype(int)

        # --- I4 行动可容许性
        delta = np.abs(p - h) / np.maximum(np.abs(h), 1e-9)
        delta = np.where(undecidable, np.nan, delta)
        df["I4_delta_%s" % k] = np.round(delta, 4)

        s = df[col]
        sd30 = s.rolling(STUCK_WINDOW, min_periods=STUCK_WINDOW).std()
        locked = (sd30 < SIGMA_STUCK).fillna(False).to_numpy()
        df["I4_mode_locked_%s" % k] = locked.astype(int)
        df["I4_tau_%s" % k] = np.nan

    # tau_delta 只用训练窗口标定，逐通道
    train_rows = train_mask.to_numpy()
    tau_map = {}
    for col in TARGET_COLS:
        k = CH_KEY[col]
        d = df["I4_delta_%s" % k].to_numpy(dtype=float)
        d_tr = d[train_rows]
        tau = float(np.nanquantile(d_tr, TAU_DELTA_QUANTILE))
        tau_map[k] = tau
        df["I4_tau_%s" % k] = tau
        undecidable = df["I3_undecidable_%s" % k].to_numpy() == 1
        within = np.isfinite(d) & (d <= tau)
        ok = (within & (df["I4_mode_locked_%s" % k].to_numpy() == 0)) | undecidable
        df["I4_pass_%s" % k] = ok.astype(int)
    log("I4 阈值 tau_delta（训练窗口 95 分位，逐通道标定后冻结）：")
    for k, v in tau_map.items():
        log("   %-3s  tau_delta = %.4f" % (k, v))

    # --- 未裁剪输出的可容许性（用于暴露执行器包络问题）
    for i, col in enumerate(TARGET_COLS):
        k = CH_KEY[col]
        lo_p, hi_p = OUT_BOUNDS_PAPER[col]
        lo_a, hi_a = OUT_BOUNDS_ADOPTED[col]
        p = np.maximum(0.0, pred_raw[:, i])
        h = hist[col].to_numpy(dtype=float)
        df["I3_pass_paper_%s" % k] = (
            np.isfinite(p) & (p >= lo_p) & (p <= hi_p)
            & (np.isfinite(h) & (h >= lo_p) & (h <= hi_p))
        ).astype(int)
        df["I3_pass_adopted_%s" % k] = (
            np.isfinite(p) & (p >= lo_a) & (p <= hi_a)
            & (np.isfinite(h) & (h >= lo_a) & (h <= hi_a))
        ).astype(int)

    # --- 路由
    i1 = df["I1_pass"].to_numpy() == 1
    for col in TARGET_COLS:
        k = CH_KEY[col]
        i3 = df["I3_pass_%s" % k].to_numpy() == 1
        i4 = df["I4_pass_%s" % k].to_numpy() == 1
        route = np.where(~i1, "escalate_sensor",
                np.where(~i3, "escalate_provenance",
                np.where(~i4, "escalate_conflict", "release")))
        df["route_%s" % k] = route
        df["released_%s" % k] = (route == "release").astype(int)

    return df, tau_map


# --------------------------------------------------------------------------
# 汇总输出
# --------------------------------------------------------------------------
def build_tables(df, tau_map):
    # 路由分布
    rows = []
    for arm in ["valid", "flagged"]:
        sub = df[df["arm"] == arm]
        for col in TARGET_COLS:
            k = CH_KEY[col]
            vc = sub["route_%s" % k].value_counts()
            for route in ["release", "escalate_sensor", "escalate_provenance", "escalate_conflict"]:
                rows.append({
                    "Arm": arm, "Channel": CH_EN[col], "Route": route,
                    "Rows": int(vc.get(route, 0)),
                    "Share (%)": round(100.0 * vc.get(route, 0) / max(len(sub), 1), 4),
                })
    route_df = pd.DataFrame(rows)

    # 子过滤器明细
    sub_rows = []
    for arm in ["valid", "flagged"]:
        sub = df[df["arm"] == arm]
        n = len(sub)
        for name, col in [
            ("I1 missingness", "I1_missing_flag"),
            ("I1 physical bound", "I1_bound_flag"),
            ("I1 dosing-channel bound", "I1_dose_bound_flag"),
            ("I1 jump", "I1_jump_flag"),
            ("I1 stuck (as written)", "I1_stuck_flag_raw"),
            ("I1 stuck (ammonia exempt)", "I1_stuck_flag"),
        ]:
            f = int(sub[col].sum())
            sub_rows.append({"Arm": arm, "Sub-filter": name, "Failed rows": f,
                             "Fail share (%)": round(100.0 * f / max(n, 1), 4), "Rows in arm": n})
        # I2 的实质部分是"归因受限"比例，而不是对齐检查（本归档无缺分钟，对齐恒成立）
        restricted = int((sub["I2_attribution_allowed"] == 0).sum())
        sub_rows.append({"Arm": arm, "Sub-filter": "I2 downstream-attribution restricted",
                         "Failed rows": restricted,
                         "Fail share (%)": round(100.0 * restricted / max(n, 1), 4), "Rows in arm": n})
    sub_rows.append({"Arm": "valid", "Sub-filter": "I1 composite (as written)",
                     "Failed rows": int((df[df.arm == "valid"]["I1_pass_aswritten"] == 0).sum()),
                     "Fail share (%)": round(100.0 * (df[df.arm == "valid"]["I1_pass_aswritten"] == 0).mean(), 4),
                     "Rows in arm": int((df.arm == "valid").sum())})
    sub_rows.append({"Arm": "flagged", "Sub-filter": "I1 composite (as written)",
                     "Failed rows": int((df[df.arm == "flagged"]["I1_pass_aswritten"] == 0).sum()),
                     "Fail share (%)": round(100.0 * (df[df.arm == "flagged"]["I1_pass_aswritten"] == 0).mean(), 4),
                     "Rows in arm": int((df.arm == "flagged").sum())})
    sub_rows.append({"Arm": "valid", "Sub-filter": "I1 composite (refined spec)",
                     "Failed rows": int((df[df.arm == "valid"]["I1_pass"] == 0).sum()),
                     "Fail share (%)": round(100.0 * (df[df.arm == "valid"]["I1_pass"] == 0).mean(), 4),
                     "Rows in arm": int((df.arm == "valid").sum())})
    sub_rows.append({"Arm": "flagged", "Sub-filter": "I1 composite (refined spec)",
                     "Failed rows": int((df[df.arm == "flagged"]["I1_pass"] == 0).sum()),
                     "Fail share (%)": round(100.0 * (df[df.arm == "flagged"]["I1_pass"] == 0).mean(), 4),
                     "Rows in arm": int((df.arm == "flagged").sum())})
    sub_df = pd.DataFrame(sub_rows)

    # I4 在标定窗口与漂移窗口上的失败率对照（暴露时间漂移的影响）
    drift_rows = []
    in_train = df["Timestamp"] < SPLIT_TS
    for col in TARGET_COLS:
        k = CH_KEY[col]
        fail = df["I4_pass_%s" % k] == 0
        for seg, mask in [("calibration window (train)", in_train),
                          ("hold-out window (test)", ~in_train)]:
            m = mask & (df["arm"] == "valid")
            drift_rows.append({
                "Channel": CH_EN[col], "Segment": seg,
                "Rows": int(m.sum()),
                "I4 failures": int((fail & m).sum()),
                "I4 fail rate (%)": round(100.0 * (fail & m).sum() / max(int(m.sum()), 1), 4),
            })
    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(os.path.join(OUT_DIR, "gate_I4_drift_effect.csv"), index=False, encoding="utf-8-sig")

    # 正文表：不变量重放结果
    n_valid = int((df.arm == "valid").sum())
    n_flag = int((df.arm == "flagged").sum())
    paper_rows = []
    i1_fail_valid = int((df[df.arm == "valid"]["I1_pass"] == 0).sum())
    i1_fail_flag = int((df[df.arm == "flagged"]["I1_pass"] == 0).sum())
    paper_rows.append({
        "Invariant": "I1 input admissibility",
        "Rows evaluated": n_valid + n_flag,
        "Failures, valid arm": i1_fail_valid,
        "Failures, exclusion arm": i1_fail_flag,
        "Detection rate on exclusion arm (%)": round(100.0 * i1_fail_flag / max(n_flag, 1), 2),
    })
    i2_fail_valid = int((df[df.arm == "valid"]["I2_aligned"] == 0).sum())
    i2_fail_flag = int((df[df.arm == "flagged"]["I2_aligned"] == 0).sum())
    paper_rows.append({
        "Invariant": "I2 temporal alignment (alignment sub-check)",
        "Rows evaluated": n_valid + n_flag,
        "Failures, valid arm": i2_fail_valid,
        "Failures, exclusion arm": i2_fail_flag,
        "Detection rate on exclusion arm (%)": round(100.0 * i2_fail_flag / max(n_flag, 1), 2),
    })
    for col in TARGET_COLS:
        k = CH_KEY[col]
        fv = int((df[df.arm == "valid"]["I3_pass_%s" % k] == 0).sum())
        ff = int((df[df.arm == "flagged"]["I3_pass_%s" % k] == 0).sum())
        paper_rows.append({
            "Invariant": "I3 numerical provenance [%s]" % CH_EN[col],
            "Rows evaluated": n_valid + n_flag,
            "Failures, valid arm": fv,
            "Failures, exclusion arm": ff,
            "Detection rate on exclusion arm (%)": round(100.0 * ff / max(n_flag, 1), 2),
        })
        fv = int((df[df.arm == "valid"]["I4_pass_%s" % k] == 0).sum())
        ff = int((df[df.arm == "flagged"]["I4_pass_%s" % k] == 0).sum())
        paper_rows.append({
            "Invariant": "I4 action admissibility [%s]" % CH_EN[col],
            "Rows evaluated": n_valid + n_flag,
            "Failures, valid arm": fv,
            "Failures, exclusion arm": ff,
            "Detection rate on exclusion arm (%)": round(100.0 * ff / max(n_flag, 1), 2),
        })
    paper_df = pd.DataFrame(paper_rows)

    # 复合放行门控（I1 ∧ I3 ∧ I4）——这才是真正决定放行与否的判据
    for col in TARGET_COLS:
        k = CH_KEY[col]
        fv = int((df[df.arm == "valid"]["released_%s" % k] == 0).sum())
        ff = int((df[df.arm == "flagged"]["released_%s" % k] == 0).sum())
        paper_rows.append({
            "Invariant": "Composite release gate I1^I3^I4 [%s]" % CH_EN[col],
            "Rows evaluated": n_valid + n_flag,
            "Failures, valid arm": fv,
            "Failures, exclusion arm": ff,
            "Detection rate on exclusion arm (%)": round(100.0 * ff / max(n_flag, 1), 2),
        })
    paper_df = pd.DataFrame(paper_rows)
    return route_df, sub_df, paper_df, drift_df


def main():
    log("=" * 78)
    log("门控重放 I1-I4　生成时间 %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    log("=" * 78)

    df = load_archive()
    log("全档行数 %d（有效臂 %d + 检出臂 %d）"
        % (len(df), (df.arm == "valid").sum(), (df.arm == "flagged").sum()))

    df = add_i1(df)
    df = add_i2(df)
    df, tau_map = add_model_i3_i4(df)

    route_df, sub_df, paper_df, drift_df = build_tables(df, tau_map)

    # 逐例记录
    base_cols = ["row_id", "Timestamp", "arm", "exclude_reason"] + FEATURE_COLS + TARGET_COLS
    verdict_cols = [c for c in df.columns if c.startswith(("I1_", "I2_", "I3_", "I4_", "route_", "released_", "model_", "hist_"))]
    out_cols = base_cols + verdict_cols

    valid_df = df[df.arm == "valid"][out_cols].copy()
    flag_df = df[df.arm == "flagged"][out_cols].copy()
    valid_df.to_csv(os.path.join(OUT_DIR, "gate_replay_per_row.csv"), index=False, encoding="utf-8-sig")
    flag_df.to_csv(os.path.join(OUT_DIR, "gate_replay_flagged_arm.csv"), index=False, encoding="utf-8-sig")
    route_df.to_csv(os.path.join(OUT_DIR, "gate_decision_summary.csv"), index=False, encoding="utf-8-sig")
    sub_df.to_csv(os.path.join(OUT_DIR, "gate_subfilter_breakdown.csv"), index=False, encoding="utf-8-sig")
    paper_df.to_csv(os.path.join(OUT_DIR, "Table_Invariant_Replay.csv"), index=False, encoding="utf-8-sig")

    # 未裁剪输出 vs 采纳包络：暴露表 1 的执行器包络问题
    env_rows = []
    for col in TARGET_COLS:
        k = CH_KEY[col]
        obs = df[col].to_numpy(dtype=float)
        lo_p, hi_p = OUT_BOUNDS_PAPER[col]
        lo_a, hi_a = OUT_BOUNDS_ADOPTED[col]
        pred = df["model_%s" % k].to_numpy(dtype=float)
        histv = df["hist_%s" % k].to_numpy(dtype=float)
        env_rows.append({
            "Channel": CH_EN[col],
            "Paper envelope (L/h)": "[%.0f, %.0f]" % (lo_p, hi_p),
            "Adopted envelope (L/h)": "[%.0f, %.0f]" % (lo_a, hi_a),
            "Observed max (L/h)": round(float(np.nanmax(obs)), 4),
            "Observed > paper upper bound": int(np.nansum(obs > hi_p)),
            "Observed > adopted upper bound": int(np.nansum(obs > hi_a)),
            "Model max (L/h)": round(float(np.nanmax(pred)), 4),
            "Model > paper upper bound": int(np.nansum(pred > hi_p)),
            "History evidence > paper upper bound": int(np.nansum(histv > hi_p)),
        })
    env_df = pd.DataFrame(env_rows)
    env_df.to_csv(os.path.join(OUT_DIR, "gate_envelope_consistency.csv"), index=False, encoding="utf-8-sig")

    # I2 门限敏感性
    i2sens = i2_sensitivity(df)
    i2sens.to_csv(os.path.join(OUT_DIR, "gate_I2_delta_sensitivity.csv"), index=False, encoding="utf-8-sig")

    # 清单
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "10_gate_replay_I1_I4.py",
        "rows_total": int(len(df)),
        "rows_valid_arm": int((df.arm == "valid").sum()),
        "rows_exclusion_arm": int((df.arm == "flagged").sum()),
        "split_timestamp": str(SPLIT_TS),
        "calibration_set": "valid arm, Timestamp < split (35,241 rows)",
        "predictor": {"type": "RandomForestRegressor", "n_estimators": 100,
                      "random_state": SEED, "n_jobs": -1,
                      "fit_rows": int(((df.arm == "valid") & (df.Timestamp < SPLIT_TS)).sum())},
        "I1_parameters": {"tau_z": TAU_Z, "jump_window_min": JUMP_WINDOW,
                          "jump_min_periods": JUMP_MIN_PERIODS,
                          "stuck_window_min": STUCK_WINDOW, "sigma_stuck": SIGMA_STUCK,
                          "max_gap_min": MAX_GAP_MIN,
                          "stuck_exempt_channels": STUCK_EXEMPT_CHANNELS},
        "I2_parameters": {"V_eff_m3": V_EFF_M3, "V_eff_status": "unverified nominal value (manuscript says so)",
                          "delta_dose_L_per_h": DELTA_DOSE_L_PER_H},
        "I4_parameters": {"hist_window_min": HIST_WINDOW_MIN,
                          "tau_delta_quantile": TAU_DELTA_QUANTILE,
                          "tau_delta_by_channel": tau_map},
        "input_bounds": {k: list(v[:2]) for k, v in INPUT_BOUNDS.items()},
        "output_envelope_paper": {k: list(v) for k, v in OUT_BOUNDS_PAPER.items()},
        "output_envelope_adopted": {k: list(v) for k, v in OUT_BOUNDS_ADOPTED.items()},
        "note": "No simulated data. Thresholds are from the manuscript, from the published SCADA envelope, or calibrated on the training window only.",
    }
    with open(os.path.join(OUT_DIR, "gate_replay_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    # 控制台摘要
    log("")
    log("--- 子过滤器命中 ---")
    log(sub_df.to_string(index=False))
    log("")
    log("--- 不变量重放结果表 ---")
    log(paper_df.to_string(index=False))
    log("")
    log("--- 执行器包络一致性 ---")
    log(env_df.to_string(index=False))
    log("")
    log("--- I4 失败率：标定窗口 vs 漂移窗口 ---")
    log(drift_df.to_string(index=False))
    log("")
    log("--- I2 归因受限比例对 delta 的敏感性 ---")
    log(i2sens.to_string(index=False))
    log("")
    log("--- 路由分布（仅 release 行）---")
    rel = route_df[route_df.Route == "release"]
    log(rel.to_string(index=False))
    dump_log()
    print("\n输出目录:", OUT_DIR)


if __name__ == "__main__":
    main()
