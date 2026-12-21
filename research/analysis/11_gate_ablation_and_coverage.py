# -*- coding: utf-8 -*-
"""Gate ablation and risk-coverage analysis for the four feed-rate channels."""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "recomputed_gates")
LOG_PATH = os.path.join(OUT_DIR, "run_11_ablation_log.txt")
_LOG = []


def log(msg=""):
    print(msg)
    _LOG.append(str(msg))


def dump_log():
    with open(LOG_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_LOG) + "\n")


SPLIT_TS = pd.Timestamp("2026-01-25 21:08:00")

N_RANDOM_SEEDS = 50          # 随机扣留基线的重复次数
RANDOM_SEED_BASE = 20260101  # 固定种子，保证可复现

TARGET_COLS = ["加矾流量（北池）", "加矾流量（南池）", "2#加氯流量", "3#加氯流量"]
CH_KEY = {"加矾流量（北池）": "N", "加矾流量（南池）": "S",
          "2#加氯流量": "C2", "3#加氯流量": "C3"}
CH_EN = {"加矾流量（北池）": "North Pool alum", "加矾流量（南池）": "South Pool alum",
         "2#加氯流量": "No.2 chlorine", "3#加氯流量": "No.3 chlorine"}
FEATURE_COLS = ["进水浊度", "进水PH", "进水氨氮", "进水溶解氧", "进水流量",
                "沉淀水PH1", "沉淀水PH2", "沉淀水PH3", "沉淀水PH4"]


def load():
    v = pd.read_csv(os.path.join(OUT_DIR, "gate_replay_per_row.csv"))
    f = pd.read_csv(os.path.join(OUT_DIR, "gate_replay_flagged_arm.csv"))
    v["Timestamp"] = pd.to_datetime(v["Timestamp"])
    f["Timestamp"] = pd.to_datetime(f["Timestamp"])
    return v, f


def ablation(v, f):
    variants = {
        "Full gate (I1^I3^I4)": ("I1_pass", True, True),
        "w/o I1": (None, True, True),
        "w/o I3": ("I1_pass", False, True),
        "w/o I4": ("I1_pass", True, False),
        "No gate (release everything)": (None, False, False),
    }
    rows = []
    for col in TARGET_COLS:
        k = CH_KEY[col]
        for name, (use_i1, use_i3, use_i4) in variants.items():
            def mask(frame):
                m = np.ones(len(frame), dtype=bool)
                if use_i1:
                    m &= frame["I1_pass"].to_numpy() == 1
                if use_i3:
                    m &= frame["I3_pass_%s" % k].to_numpy() == 1
                if use_i4:
                    m &= frame["I4_pass_%s" % k].to_numpy() == 1
                return m
            mv = mask(v)
            mf = mask(f)
            rows.append({
                "Channel": CH_EN[col],
                "Variant": name,
                "Valid-arm coverage (%)": round(100.0 * mv.sum() / len(v), 4),
                "Exclusion-arm detection (%)": round(100.0 * (~mf).sum() / len(f), 4),
                "Released rows in exclusion arm": int(mf.sum()),
                "Blocked rows in exclusion arm": int((~mf).sum()),
            })
    return pd.DataFrame(rows)


def safety_counts(f):
    rows = []
    for col in TARGET_COLS:
        k = CH_KEY[col]
        released = f["released_%s" % k].to_numpy() == 1
        for reason, sub in f.groupby(f["exclude_reason"].fillna("")):
            idx = sub.index
            n = len(sub)
            rel = int(released[idx].sum())
            rows.append({
                "Channel": CH_EN[col],
                "Exclusion reason": reason,
                "Invalid rows": n,
                "Ungated released (counterfactual)": n,
                "Gated released": rel,
                "Gated blocked": n - rel,
            })
    return pd.DataFrame(rows)


def coverage_error(v):
    """覆盖率--误差曲线。真值 = 实测投加量；判据 = I4 的 delta（门控口径）与特征马氏距离（反例口径）。"""
    test = v[v["Timestamp"] >= SPLIT_TS].reset_index(drop=True)
    tr = v[v["Timestamp"] < SPLIT_TS]

    # 特征空间马氏距离（只用训练窗口估计，评估窗口应用）
    mu = tr[FEATURE_COLS].mean()
    sd = tr[FEATURE_COLS].std().replace(0, 1)
    Ztr = ((tr[FEATURE_COLS] - mu) / sd).to_numpy(dtype=float)
    Zte = ((test[FEATURE_COLS] - mu) / sd).to_numpy(dtype=float)
    Si = np.linalg.pinv(np.cov(Ztr.T))

    def mdist(Z):
        return np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", Z, Si, Z)))

    ood = mdist(Zte)
    rows = []
    for col in TARGET_COLS:
        k = CH_KEY[col]
        obs = test[col].to_numpy(dtype=float)
        pred = test["model_%s" % k].to_numpy(dtype=float)
        err = np.abs(obs - pred)
        delta = test["I4_delta_%s" % k].to_numpy(dtype=float)
        base_ok = (test["I1_pass"].to_numpy() == 1) & (test["I3_pass_%s" % k].to_numpy() == 1)

        for criterion, signal in [("I4 model-history deviation", delta),
                                  ("Feature-space Mahalanobis distance", ood)]:
            finite = np.isfinite(signal) & base_ok
            if finite.sum() == 0:
                continue
            for q in np.linspace(0.0, 1.0, 21):
                thr = np.nanquantile(signal[finite], q)
                keep = finite & (signal <= thr)
                if keep.sum() == 0:
                    continue
                rows.append({
                    "Channel": CH_EN[col], "Criterion": criterion,
                    "Coverage (%)": round(100.0 * keep.sum() / max(finite.sum(), 1), 4),
                    "Released MAE (L/h)": round(float(err[keep].mean()), 4),
                    "Released rows": int(keep.sum()),
                })

        # --- 选择性预测基线 A：随机扣留（同候选池、同覆盖率，多种子） ---
        # 候选池与门控一致：I1 与 I3 均通过、且 Δ 可计算。
        pool = np.flatnonzero(base_ok & np.isfinite(delta))
        n_pool = int(pool.size)
        for q in np.linspace(0.0, 1.0, 21):
            k = int(round(q * n_pool))
            if k == 0:
                continue
            vals = np.empty(N_RANDOM_SEEDS, dtype=float)
            for s in range(N_RANDOM_SEEDS):
                rng = np.random.default_rng(RANDOM_SEED_BASE + s)
                sel = rng.choice(n_pool, size=k, replace=False)
                vals[s] = err[pool[sel]].mean()
            rows.append({
                "Channel": CH_EN[col],
                "Criterion": "Random withholding (equal coverage)",
                "Coverage (%)": round(100.0 * k / max(n_pool, 1), 4),
                "Released MAE (L/h)": round(float(vals.mean()), 4),
                "Released rows": int(k),
                "MAE p05 (L/h)": round(float(np.percentile(vals, 5)), 4),
                "MAE p95 (L/h)": round(float(np.percentile(vals, 95)), 4),
            })

        # --- 选择性预测基线 B：不可部署的 oracle 上界（按残差绝对值排序） ---
        # 该曲线需要知道真值，任何部署系统都无法实现，仅用于给出可达下界。
        order = np.argsort(err[pool])
        for q in np.linspace(0.0, 1.0, 21):
            k = int(round(q * n_pool))
            if k == 0:
                continue
            keep_idx = pool[order[:k]]
            rows.append({
                "Channel": CH_EN[col],
                "Criterion": "Oracle (residual-ranked, non-deployable)",
                "Coverage (%)": round(100.0 * k / max(n_pool, 1), 4),
                "Released MAE (L/h)": round(float(err[keep_idx].mean()), 4),
                "Released rows": int(k),
            })

        # 无门控参照点
        rows.append({"Channel": CH_EN[col], "Criterion": "No gate (reference)",
                     "Coverage (%)": 100.0,
                     "Released MAE (L/h)": round(float(err.mean()), 4),
                     "Released rows": int(len(err))})
    return pd.DataFrame(rows)


def tau_sensitivity(v):
    """tau_delta 在测试窗口上的覆盖率与放行误差（正文敏感性分析用）。"""
    test = v[v["Timestamp"] >= SPLIT_TS].reset_index(drop=True)
    rows = []
    for col in TARGET_COLS:
        k = CH_KEY[col]
        obs = test[col].to_numpy(dtype=float)
        pred = test["model_%s" % k].to_numpy(dtype=float)
        err = np.abs(obs - pred)
        delta = test["I4_delta_%s" % k].to_numpy(dtype=float)
        base_ok = (test["I1_pass"].to_numpy() == 1) & (test["I3_pass_%s" % k].to_numpy() == 1)
        for tau in [0.05, 0.10, 0.13, 0.20, 0.30, 0.45, 0.60, 0.80, 1.00, 2.00]:
            keep = base_ok & np.isfinite(delta) & (delta <= tau)
            rows.append({
                "Channel": CH_EN[col], "tau_delta": tau,
                "Coverage (%)": round(100.0 * keep.sum() / len(test), 4),
                "Released MAE (L/h)": round(float(err[keep].mean()), 4) if keep.sum() else np.nan,
                "Released rows": int(keep.sum()),
            })
    return pd.DataFrame(rows)


def fig_ablation(abl):
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    variants = ["Full gate (I1^I3^I4)", "w/o I1", "w/o I3", "w/o I4", "No gate (release everything)"]
    x = np.arange(len(variants))
    width = 0.2
    colors = ["#2b6cb0", "#2f855a", "#b7791f", "#9b2c2c"]
    for i, col in enumerate([CH_EN[c] for c in TARGET_COLS]):
        sub = abl[abl.Channel == col].set_index("Variant")
        vals = [sub.loc[v, "Exclusion-arm detection (%)"] for v in variants]
        ax.bar(x + (i - 1.5) * width, vals, width, label=col, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(["Full", "w/o I1", "w/o I3", "w/o I4", "No gate"], fontsize=9)
    ax.set_ylabel("Detection on excluded (invalid) rows (%)")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Invariant-level ablation: detection on the 588 real invalid rows")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, "fig_gate_ablation.%s" % ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


CRIT_STYLES = [
    ("I4 model-history deviation", "o-", "#2b6cb0", r"Gate: $\Delta_{t,k}$"),
    ("Random withholding (equal coverage)", "--", "#718096", "Random withholding (equal coverage)"),
    ("Oracle (residual-ranked, non-deployable)", ":", "#9b2c2c", "Oracle (non-deployable upper bound)"),
    ("Feature-space Mahalanobis distance", "-.", "#c05621", "Feature-space Mahalanobis"),
]


def compare_at_common_coverage(ce, target=60.0):
    """在共同覆盖率附近给出门控、随机扣留、oracle 与无门控的放行 MAE 对照。"""
    rows = []
    for col in [CH_EN[c] for c in TARGET_COLS]:
        sub = ce[ce.Channel == col]
        row = {"Channel": col}
        for crit, short in [
            ("I4 model-history deviation", "Gate"),
            ("Random withholding (equal coverage)", "Random"),
            ("Oracle (residual-ranked, non-deployable)", "Oracle"),
            ("Feature-space Mahalanobis distance", "Mahalanobis"),
        ]:
            s = sub[sub.Criterion == crit]
            if not len(s):
                continue
            i = (s["Coverage (%)"] - target).abs().idxmin()
            row["%s coverage (%%)" % short] = float(s.loc[i, "Coverage (%)"])
            row["%s MAE (L/h)" % short] = float(s.loc[i, "Released MAE (L/h)"])
        ref = sub[sub.Criterion == "No gate (reference)"]
        if len(ref):
            row["No-gate MAE (L/h)"] = float(ref["Released MAE (L/h)"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def fig_coverage_error(ce):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0), sharey=False)
    legend_handles = []
    for ax, col in zip(axes, [CH_EN[c] for c in TARGET_COLS]):
        sub = ce[ce.Channel == col]
        # 纵轴范围按门控曲线与无门控参照确定，避免反例信号在极低覆盖率处的
        # 尖峰把主区间压缩到看不见。
        _g = sub[sub.Criterion == "I4 model-history deviation"]["Released MAE (L/h)"]
        _r = sub[sub.Criterion == "No gate (reference)"]["Released MAE (L/h)"]
        _ymax = max([float(_g.max()) if len(_g) else 0.0,
                     float(_r.iloc[0]) if len(_r) else 0.0])
        if _ymax > 0:
            ax.set_ylim(0.0, 1.12 * _ymax)
        for crit, style, color, label in CRIT_STYLES:
            s = sub[sub.Criterion == crit].sort_values("Coverage (%)")
            if not len(s):
                continue
            ln, = ax.plot(s["Coverage (%)"], s["Released MAE (L/h)"], style,
                          ms=3.2, lw=1.4, color=color, label=label)
            if ax is axes[0]:
                legend_handles.append(ln)
            if crit.startswith("Random withholding"):
                ax.fill_between(s["Coverage (%)"], s["MAE p05 (L/h)"], s["MAE p95 (L/h)"],
                                color=color, alpha=0.20, lw=0)
        ref = sub[sub.Criterion == "No gate (reference)"]
        if len(ref):
            ln = ax.axhline(float(ref["Released MAE (L/h)"].iloc[0]), color="black", ls=":",
                            lw=1.2, label="No gate (ungated reference)")
            if ax is axes[0]:
                legend_handles.append(ln)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("Coverage (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Released MAE (L/h)")
    fig.suptitle(u"Coverage\u2013error trade-off on the hold-out window (reference = observed dosing)",
                 fontsize=10)
    fig.legend(handles=legend_handles,
               labels=[h.get_label() for h in legend_handles],
               loc="upper center", ncol=max(len(legend_handles), 1), fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, "fig_coverage_error.%s" % ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    log("=" * 78)
    log("门控消融与覆盖率实验　%s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    log("=" * 78)
    v, f = load()
    log("有效臂 %d 行，检出臂 %d 行" % (len(v), len(f)))

    abl = ablation(v, f)
    abl.to_csv(os.path.join(OUT_DIR, "gate_ablation_results.csv"), index=False, encoding="utf-8-sig")

    sc = safety_counts(f)
    sc.to_csv(os.path.join(OUT_DIR, "safety_invariant_counts.csv"), index=False, encoding="utf-8-sig")

    ce = coverage_error(v)
    ce.to_csv(os.path.join(OUT_DIR, "coverage_error_curve.csv"), index=False, encoding="utf-8-sig")

    cc = compare_at_common_coverage(ce)
    cc.to_csv(os.path.join(OUT_DIR, "coverage_error_baselines_60pct.csv"),
              index=False, encoding="utf-8-sig")

    ts = tau_sensitivity(v)
    ts.to_csv(os.path.join(OUT_DIR, "tau_sensitivity_curve.csv"), index=False, encoding="utf-8-sig")

    fig_ablation(abl)
    fig_coverage_error(ce)

    log("")
    log("--- 消融 ---")
    log(abl.to_string(index=False))
    log("")
    log("--- 安全不变量计数（按无效类型）---")
    log(sc.to_string(index=False))
    log("")
    log("--- 无门控参照点（测试窗口）---")
    log(ce[ce.Criterion == "No gate (reference)"].to_string(index=False))
    log("")
    log("--- 共同 60%% 覆盖率对照：门控 / 随机扣留（%d 种子）/ oracle / 无门控 ---" % N_RANDOM_SEEDS)
    log(cc.to_string(index=False))
    log("")
    log("--- tau_delta 敏感性（测试窗口）---")
    log(ts.to_string(index=False))
    dump_log()
    print("\n输出目录:", OUT_DIR)


if __name__ == "__main__":
    main()
