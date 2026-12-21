# -*- coding: utf-8 -*-
"""Cross-model replay with 60-observation history and moving-block bootstrap intervals."""

import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATE_DIR = os.path.join(BASE, "recomputed_gates")
PER_ROW = os.path.join(GATE_DIR, "gate_replay_per_row.csv")
LOG_PATH = os.path.join(GATE_DIR, "run_14_cross_model_log.txt")

SEED = 42
SPLIT_TS = pd.Timestamp("2026-01-25 21:08:00")
FEATURE_COLS = ["进水浊度", "进水PH", "进水氨氮", "进水溶解氧", "进水流量",
                "沉淀水PH1", "沉淀水PH2", "沉淀水PH3", "沉淀水PH4"]
TARGET_COLS = ["加矾流量（北池）", "加矾流量（南池）", "2#加氯流量", "3#加氯流量"]
CH_KEY = {"加矾流量（北池）": "N", "加矾流量（南池）": "S",
          "2#加氯流量": "C2", "3#加氯流量": "C3"}
CH_EN = {"加矾流量（北池）": "North Pool alum", "加矾流量（南池）": "South Pool alum",
         "2#加氯流量": "No.2 chlorine", "3#加氯流量": "No.3 chlorine"}
BOUNDS = {c: (0.0, 100.0) for c in TARGET_COLS}

HIST_WINDOW_MIN = 60
TAU_Q = 0.95
TARGET_COVERAGE = 0.60
BLOCK_MIN = 60
N_BOOT = 2000
BOOT_SEED = 20260101

MODELS = ["Historical Average", "Linear Regression", "SVR",
          "Gradient Boosting (GBRT)", "Proposed Random Forest"]

_LOG = []


def log(msg=""):
    print(msg)
    _LOG.append(str(msg))


def dump_log():
    with open(LOG_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_LOG) + "\n")


def load_rows():
    cols = ["Timestamp", "arm", "I1_pass"] + FEATURE_COLS + TARGET_COLS
    cols += ["hist_%s" % k for k in CH_KEY.values()]
    cols += ["I4_mode_locked_%s" % k for k in CH_KEY.values()]
    cols += ["model_%s" % k for k in CH_KEY.values()]
    df = pd.read_csv(PER_ROW, usecols=cols)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    log("per-row archive: %d rows, %s .. %s"
        % (len(df), df["Timestamp"].min(), df["Timestamp"].max()))
    return df


def fit_predict(df):
    """Refit the phase-2 estimators on the fitting window and predict every row."""
    train = (df["Timestamp"] < SPLIT_TS).to_numpy()
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    Y = df[TARGET_COLS].to_numpy(dtype=float)
    Xtr, Ytr = X[train], Y[train]
    scaler = StandardScaler().fit(Xtr)

    rf = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
    rf.fit(Xtr, Ytr)
    rf_all = rf.predict(X)
    log("fitting rows %d, predicted rows %d" % (train.sum(), len(df)))

    per = {}
    for i, col in enumerate(TARGET_COLS):
        y = Ytr[:, i]
        per[("Historical Average", col)] = np.full(X.shape[0], float(np.mean(y)))
        per[("Linear Regression", col)] = (
            LinearRegression().fit(Xtr, y).predict(X))
        per[("SVR", col)] = (
            SVR(kernel="rbf", C=10.0, epsilon=0.1)
            .fit(scaler.transform(Xtr), y)
            .predict(scaler.transform(X)))
        per[("Gradient Boosting (GBRT)", col)] = (
            GradientBoostingRegressor(n_estimators=100, random_state=SEED)
            .fit(Xtr, y)
            .predict(X))

    preds = {}
    for name in MODELS:
        mat = np.empty((X.shape[0], len(TARGET_COLS)), dtype=float)
        for i, col in enumerate(TARGET_COLS):
            raw = rf_all[:, i] if name == "Proposed Random Forest" else per[(name, col)]
            mat[:, i] = np.maximum(0.0, raw)
        preds[name] = mat

    # consistency check against the random forest of the gate replay
    worst = 0.0
    for i, col in enumerate(TARGET_COLS):
        k = CH_KEY[col]
        ref = df["model_%s" % k].to_numpy(dtype=float)
        diff = np.nanmax(np.abs(preds["Proposed Random Forest"][:, i] - ref))
        worst = max(worst, float(diff))
    log("max |RF refit - RF in gate replay| = %.6f L/h" % worst)
    return preds


def boot_indices(n, block, n_boot, seed):
    """Non-overlapping moving-block bootstrap over contiguous minute rows."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    offsets = np.arange(block)
    for _ in range(n_boot):
        starts = rng.integers(0, n_blocks, size=n_blocks)
        idx = (starts[:, None] * block + offsets[None, :]).ravel()
        yield idx[idx < n]


def evaluate(df, preds):
    train = (df["Timestamp"] < SPLIT_TS).to_numpy()
    test = ~train
    n_test = int(test.sum())
    i1 = df["I1_pass"].to_numpy() == 1

    rows = []
    curves = []
    summary = {}

    for mi, name in enumerate(MODELS):
        boot_ungated = {c: [] for c in TARGET_COLS}
        boot_gated60 = {c: [] for c in TARGET_COLS}
        boot_reduce = {c: [] for c in TARGET_COLS}

        for ci, col in enumerate(TARGET_COLS):
            k = CH_KEY[col]
            lo, hi = BOUNDS[col]
            h = df["hist_%s" % k].to_numpy(dtype=float)
            p = preds[name][:, ci]
            obs = df[col].to_numpy(dtype=float)

            undec = ~np.isfinite(h) | ~np.isfinite(p)
            model_in = np.isfinite(p) & (p >= lo) & (p <= hi)
            hist_in = np.isfinite(h) & (h >= lo) & (h <= hi)
            i3 = (model_in & hist_in) | undec
            delta = np.where(undec, np.nan,
                             np.abs(p - h) / np.maximum(np.abs(h), 1e-9))
            tau = float(np.nanquantile(delta[train], TAU_Q))
            locked = df["I4_mode_locked_%s" % k].to_numpy() == 1
            i4 = ((delta <= tau) & ~locked) | undec
            released = i1 & i3 & i4 & test

            err = np.abs(obs - p)
            err_t = err[test]
            delta_t = delta[test]
            elig_t = (i1 & i3)[test]
            obs_t = obs[test]
            pred_t = p[test]

            pool = np.flatnonzero(elig_t & np.isfinite(delta_t))
            n_pool = int(pool.size)
            k60 = int(round(TARGET_COVERAGE * n_pool))
            order = np.argsort(delta_t[pool], kind="stable")
            keep60 = pool[order[:k60]]

            mae_ungated = float(err_t.mean())
            rmse_ungated = float(np.sqrt((err_t ** 2).mean()))
            mae_tau = float(err[released].mean())
            cov_tau = 100.0 * float(released.sum()) / n_test
            mae60 = float(err_t[keep60].mean())
            red60 = 100.0 * (1.0 - mae60 / mae_ungated)

            # coverage-error curve for this estimator and channel
            for q in np.linspace(0.0, 1.0, 21):
                kq = int(round(q * n_pool))
                if kq == 0:
                    continue
                sel = pool[order[:kq]]
                curves.append({
                    "Estimator": name, "Channel": CH_EN[col],
                    "Coverage (%)": round(100.0 * kq / n_pool, 4),
                    "Released MAE (L/h)": round(float(err_t[sel].mean()), 4),
                    "Released rows": int(kq),
                })

            # paired block bootstrap
            rng_seed = BOOT_SEED + 1000 * mi + ci
            for idx in boot_indices(n_test, BLOCK_MIN, N_BOOT, rng_seed):
                e = err_t[idx]
                mae_b = float(e.mean())
                d = delta_t[idx]
                el = elig_t[idx] & np.isfinite(d)
                npool_b = int(el.sum())
                if npool_b == 0:
                    continue
                kb = int(round(TARGET_COVERAGE * npool_b))
                if kb == 0:
                    continue
                pos = np.flatnonzero(el)
                # top-kb selection is faster with argpartition than with a full sort
                ordr = np.argpartition(d[pos], kb - 1)[:kb]
                selb = pos[ordr]
                mae_g = float(e[selb].mean())
                boot_ungated[col].append(mae_b)
                boot_gated60[col].append(mae_g)
                boot_reduce[col].append(100.0 * (1.0 - mae_g / mae_b))

            def ci(vals, lo_q=2.5, hi_q=97.5):
                v = np.asarray(vals, dtype=float)
                v = v[np.isfinite(v)]
                if v.size == 0:
                    return (float("nan"), float("nan"))
                return (float(np.percentile(v, lo_q)),
                        float(np.percentile(v, hi_q)))

            u_lo, u_hi = ci(boot_ungated[col])
            g_lo, g_hi = ci(boot_gated60[col])
            r_lo, r_hi = ci(boot_reduce[col])

            ss_res = float(((obs_t - pred_t) ** 2).sum())
            ss_tot = float(((obs_t - obs_t.mean()) ** 2).sum())
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

            rows.append({
                "Estimator": name, "Channel": CH_EN[col],
                "Tau (calibrated)": round(tau, 4),
                "Ungated MAE (L/h)": round(mae_ungated, 4),
                "Ungated MAE CI low": round(u_lo, 4),
                "Ungated MAE CI high": round(u_hi, 4),
                "Coverage at tau (%)": round(cov_tau, 4),
                "Released MAE at tau (L/h)": round(mae_tau, 4),
                "Released MAE at 60% (L/h)": round(mae60, 4),
                "Released MAE at 60% CI low": round(g_lo, 4),
                "Released MAE at 60% CI high": round(g_hi, 4),
                "Relative reduction at 60% (%)": round(red60, 4),
                "Relative reduction CI low": round(r_lo, 4),
                "Relative reduction CI high": round(r_hi, 4),
                "Ungated RMSE (L/h)": round(rmse_ungated, 4),
                "R2": round(float(r2), 4),
            })

        reds = [r for r in rows if r["Estimator"] == name]
        summary[name] = {
            "Estimator": name,
            "Mean ungated MAE (L/h)": round(float(np.mean([r["Ungated MAE (L/h)"] for r in reds])), 4),
            "Mean released MAE at 60% (L/h)": round(float(np.mean([r["Released MAE at 60% (L/h)"] for r in reds])), 4),
            "Mean relative reduction (%)": round(float(np.mean([r["Relative reduction at 60% (%)"] for r in reds])), 4),
            "Min relative reduction (%)": round(float(np.min([r["Relative reduction at 60% (%)"] for r in reds])), 4),
            "Max relative reduction (%)": round(float(np.max([r["Relative reduction at 60% (%)"] for r in reds])), 4),
        }
        all_red = np.concatenate([np.asarray(boot_reduce[c], dtype=float) for c in TARGET_COLS])
        all_red = all_red[np.isfinite(all_red)]
        summary[name]["Mean reduction CI low"] = round(float(np.percentile(all_red, 2.5)), 4)
        summary[name]["Mean reduction CI high"] = round(float(np.percentile(all_red, 97.5)), 4)

    return pd.DataFrame(rows), pd.DataFrame(curves), pd.DataFrame(list(summary.values()))


def figure(detail, summ):
    chans = [CH_EN[c] for c in TARGET_COLS]
    models = [m for m in MODELS]
    x = np.arange(len(models))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))

    ung = [float(np.mean([detail[(detail.Estimator == m) &
                                (detail.Channel == c)]["Ungated MAE (L/h)"].iloc[0]
                          for c in chans])) for m in models]
    gat = [float(np.mean([detail[(detail.Estimator == m) &
                                (detail.Channel == c)]["Released MAE at 60% (L/h)"].iloc[0]
                          for c in chans])) for m in models]
    ax = axes[0]
    ax.bar(x - width / 2, ung, width, color="#a0aec0", label="Ungated")
    ax.bar(x + width / 2, gat, width, color="#2b6cb0", label="Released at 60 % coverage")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" (GBRT)", "\n(GBRT)").replace("Proposed ", "")
                        for m in models], fontsize=7)
    ax.set_ylabel("MAE (L/h)", fontsize=8)
    ax.set_title("Mean error over the four dosing channels", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(zip(ung, gat)):
        ax.text(i - width / 2, v[0], " %.2f" % v[0], ha="center", va="bottom", fontsize=7)
        ax.text(i + width / 2, v[1], " %.2f" % v[1], ha="center", va="bottom", fontsize=7)

    ax = axes[1]
    n_ch = len(chans)
    w = 0.8 / n_ch
    colors = ["#2f855a", "#38a169", "#68d391", "#9ae6b4"]
    for j, c in enumerate(chans):
        vals = [float(detail[(detail.Estimator == m) & (detail.Channel == c)]
                      ["Relative reduction at 60% (%)"].iloc[0]) for m in models]
        ax.bar(x - 0.4 + w * (j + 0.5), vals, w, color=colors[j], label=c)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" (GBRT)", "\n(GBRT)").replace("Proposed ", "")
                        for m in models], fontsize=7)
    ax.set_ylabel("Error reduction relative to ungated (%)", fontsize=8)
    ax.set_title("Reduction at 60 % coverage, by channel", fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(GATE_DIR, "fig_cross_model_gate.%s" % ext),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load_rows()
    preds = fit_predict(df)
    detail, curves, summ = evaluate(df, preds)

    detail.to_csv(os.path.join(GATE_DIR, "cross_model_gate.csv"),
                  index=False, encoding="utf-8-sig")
    summ.to_csv(os.path.join(GATE_DIR, "cross_model_gate_summary.csv"),
                index=False, encoding="utf-8-sig")
    curves.to_csv(os.path.join(GATE_DIR, "cross_model_gate_curve.csv"),
                  index=False, encoding="utf-8-sig")
    figure(detail, summ)

    log("")
    log("--- per estimator and channel ---")
    log("%-26s %-18s %7s %7s %7s %7s %8s"
        % ("Estimator", "Channel", "MAE", "60%MAE", "cov_tau", "reduc", "RMSE"))
    for _, r in detail.iterrows():
        log("%-26s %-18s %7.2f %7.2f %7.1f %7.1f %8.2f"
            % (r["Estimator"], r["Channel"], r["Ungated MAE (L/h)"],
               r["Released MAE at 60% (L/h)"], r["Coverage at tau (%)"],
               r["Relative reduction at 60% (%)"], r["Ungated RMSE (L/h)"]))
    log("")
    log("--- summary ---")
    for _, r in summ.iterrows():
        log("%-26s mean MAE %.2f -> %.2f, reduction %.1f%% [%.1f, %.1f], range %.1f-%.1f"
            % (r["Estimator"], r["Mean ungated MAE (L/h)"],
               r["Mean released MAE at 60% (L/h)"], r["Mean relative reduction (%)"],
               r["Mean reduction CI low"], r["Mean reduction CI high"],
               r["Min relative reduction (%)"], r["Max relative reduction (%)"]))
    dump_log()


if __name__ == "__main__":
    main()
