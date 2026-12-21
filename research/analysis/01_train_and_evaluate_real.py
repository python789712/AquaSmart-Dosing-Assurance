"""Five estimators evaluated on a chronological split of the site archive."""
import json
import os
import platform
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# ----------------------------------------------------------------------------
# Paths and schema
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_CSV = os.path.join(BASE_DIR, "01_dataset", "cleaned_scada_matrix_44052.csv")
OUT_DIR = os.path.join(BASE_DIR, "recomputed_models")
os.makedirs(OUT_DIR, exist_ok=True)

FEATURE_COLS = [
    "进水浊度", "进水PH", "进水氨氮", "进水溶解氧", "进水流量",
    "沉淀水PH1", "沉淀水PH2", "沉淀水PH3", "沉淀水PH4",
]
TARGET_COLS = ["加矾流量（北池）", "加矾流量（南池）", "2#加氯流量", "3#加氯流量"]

TARGET_LABEL = {
    "加矾流量（北池）": "North Pool alum",
    "加矾流量（南池）": "South Pool alum",
    "2#加氯流量": "No.2 chlorine",
    "3#加氯流量": "No.3 chlorine",
}
SHEET_NAME = {
    "加矾流量（北池）": "North_Pool_Alum",
    "加矾流量（南池）": "South_Pool_Alum",
    "2#加氯流量": "No.2_Chlorine",
    "3#加氯流量": "No.3_Chlorine",
}

SEED = 42
TRAIN_RATIO = 0.80

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


class _Tee:
    """Write console output to a log file as well, so the run is auditable."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except Exception:
                pass
        return len(data)

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def W(name):
    return os.path.join(OUT_DIR, name)


# Metric helpers (identical convention to the authors' original script)
# ----------------------------------------------------------------------------
def safe_mape(y_true, y_pred):
    mask = np.asarray(y_true) != 0
    if np.sum(mask) == 0:
        return float("nan")
    return float(
        np.mean(np.abs((np.asarray(y_true)[mask] - np.asarray(y_pred)[mask])
                       / np.asarray(y_true)[mask])) * 100.0
    )


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = safe_mape(y_true, y_pred)
    if np.std(y_true) < 1e-5:
        r2 = "N/A"
        r2_uncentered = float("nan")
    else:
        r2 = round(float(r2_score(y_true, y_pred)), 4)
        r2_uncentered = float("nan")
    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 2) if mape == mape else "N/A",
        "R2": r2,
        "R2_uncentered": r2_uncentered,
    }


def load_matrix():
    if not os.path.exists(IN_CSV):
        raise FileNotFoundError(
            "Cleaned SCADA matrix not found: %s. Run Phase-1 build script first." % IN_CSV
        )
    df = pd.read_csv(IN_CSV, encoding="utf-8-sig").rename(columns={'x_t1_influent_turbidity_NTU': '进水浊度', 'x_t2_influent_pH': '进水PH', 'x_t3_influent_ammonia_nitrogen_mg_per_L': '进水氨氮', 'x_t4_influent_dissolved_oxygen_mg_per_L': '进水溶解氧', 'x_t5_influent_flow_m3_per_h': '进水流量', 'x_t6_sedimentation_pool1_pH': '沉淀水PH1', 'x_t7_sedimentation_pool2_pH': '沉淀水PH2', 'x_t8_sedimentation_pool3_pH': '沉淀水PH3', 'x_t9_sedimentation_pool4_pH': '沉淀水PH4', 'u_Cl2_no2_chlorine_L_per_h': '2#加氯流量', 'u_Cl3_no3_chlorine_L_per_h': '3#加氯流量', 'u_AlN_north_pool_alum_L_per_h': '加矾流量（北池）', 'u_AlS_south_pool_alum_L_per_h': '加矾流量（南池）', 'timestamp': 'Timestamp', 'exclusion_reason': 'exclude_reason'})
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    missing = [c for c in FEATURE_COLS + TARGET_COLS if c not in df.columns]
    if missing:
        raise KeyError("Missing expected columns: %s" % missing)
    return df


def main():
    t0 = datetime.now()
    df = load_matrix()
    n_total = len(df)
    n_train = int(n_total * TRAIN_RATIO)
    train_df = df.iloc[:n_train].reset_index(drop=True)
    test_df = df.iloc[n_train:].reset_index(drop=True)

    X_train = train_df[FEATURE_COLS].to_numpy(dtype=float)
    y_train = train_df[TARGET_COLS].to_numpy(dtype=float)
    X_test = test_df[FEATURE_COLS].to_numpy(dtype=float)
    y_test = test_df[TARGET_COLS].to_numpy(dtype=float)
    timestamps = test_df["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()

    print("[1/6] data loaded: total=%d train=%d test=%d" % (n_total, n_train, len(test_df)))
    print("      train window: %s -> %s" % (train_df["Timestamp"].iloc[0], train_df["Timestamp"].iloc[-1]))
    print("      test  window: %s -> %s" % (test_df["Timestamp"].iloc[0], test_df["Timestamp"].iloc[-1]))

    # ---------------- models (original configuration) ----------------
    print("[2/6] fitting models ...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    rf = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred_rf_raw = rf.predict(X_test)

    model_preds_raw = {"Proposed Random Forest": pred_rf_raw}
    model_preds = {"Proposed Random Forest": np.maximum(0.0, pred_rf_raw)}

    per_channel_raw = {"Proposed Random Forest": pred_rf_raw}

    for idx, tgt in enumerate(TARGET_COLS):
        y_tr = y_train[:, idx]
        y_te = y_test[:, idx]

        pred_avg = np.full(shape=y_te.shape, fill_value=float(np.mean(y_tr)))
        lr = LinearRegression()
        lr.fit(X_train, y_tr)
        pred_lr = lr.predict(X_test)
        svr = SVR(kernel="rbf", C=10.0, epsilon=0.1)
        svr.fit(X_train_s, y_tr)
        pred_svr = svr.predict(X_test_s)
        gbrt = GradientBoostingRegressor(n_estimators=100, random_state=SEED)
        gbrt.fit(X_train, y_tr)
        pred_gbrt = gbrt.predict(X_test)

        for name, pred in [
            ("Historical Average", pred_avg),
            ("Linear Regression", pred_lr),
            ("SVR", pred_svr),
            ("Gradient Boosting (GBRT)", pred_gbrt),
        ]:
            model_preds_raw.setdefault(name, np.zeros_like(y_test))
            model_preds_raw[name][:, idx] = pred
            model_preds.setdefault(name, np.zeros_like(y_test))
            model_preds[name][:, idx] = np.maximum(0.0, pred)
        print("      channel %-20s fitted (train mean=%.4f, test mean=%.4f)"
              % (TARGET_LABEL[tgt], float(np.mean(y_tr)), float(np.mean(y_te))))

    model_order = [
        "Historical Average", "Linear Regression", "SVR",
        "Gradient Boosting (GBRT)", "Proposed Random Forest",
    ]

    # ---------------- metrics ----------------
    print("[3/6] computing metrics ...")
    metric_rows = []
    rf_rows = []
    for idx, tgt in enumerate(TARGET_COLS):
        label = TARGET_LABEL[tgt]
        y_te = y_test[:, idx]
        for name in model_order:
            pred = model_preds[name][:, idx]
            m = compute_metrics(y_te, pred)
            metric_rows.append({
                "Target Process Channel": label,
                "Model / Baseline": name,
                "MAE (L/h)": m["MAE"],
                "RMSE (L/h)": m["RMSE"],
                "MAPE (%)": m["MAPE"],
                "R2": m["R2"],
                "Test Samples": len(y_te),
            })
            if name == "Proposed Random Forest":
                rf_rows.append({
                    "Channel": label,
                    "MAE (L/h)": m["MAE"],
                    "RMSE (L/h)": m["RMSE"],
                    "MAPE (%)": m["MAPE"],
                    "R2": m["R2"],
                    "Test Samples": len(y_te),
                })
    metrics_df = pd.DataFrame(metric_rows)
    rf_metrics_df = pd.DataFrame(rf_rows)

    metrics_df.to_csv(W("Table_baseline_comparison_real.csv"),
                      index=False, encoding="utf-8-sig")
    rf_metrics_df.to_csv(W("RF_forensic_metrics_real.csv"),
                         index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(W("RF_metrics_real.xlsx")) as w:
        rf_metrics_df.to_excel(w, sheet_name="RF_metrics", index=False)
        metrics_df.to_excel(w, sheet_name="Baseline_Metrics_Summary", index=False)

    # ---------------- observed vs predicted arrays ----------------
    print("[4/6] exporting observed-predicted arrays ...")
    array_xlsx = W("rf_observed_predicted_arrays_real.xlsx")
    arrays_long = []
    with pd.ExcelWriter(array_xlsx) as w:
        for idx, tgt in enumerate(TARGET_COLS):
            label = TARGET_LABEL[tgt]
            obs = y_test[:, idx]
            pred_raw = model_preds_raw["Proposed Random Forest"][:, idx]
            pred_clip = model_preds["Proposed Random Forest"][:, idx]
            block = pd.DataFrame({
                "Test_Sample_Index": np.arange(1, len(obs) + 1),
                "Timestamp": timestamps,
                "Observed_Value (L/h)": obs,
                "Predicted_Value (L/h)": pred_clip,
                "Predicted_Value_Raw (L/h)": pred_raw,
            })
            block.to_excel(w, sheet_name=SHEET_NAME[tgt], index=False)
            tmp = block.copy()
            tmp.insert(1, "Channel", label)
            arrays_long.append(tmp)
    arrays_long_df = pd.concat(arrays_long, ignore_index=True)
    arrays_long_df.to_csv(W("rf_observed_predicted_arrays_real.csv"),
                          index=False, encoding="utf-8-sig")

    # full arrays for every model (needed for the negative-prediction audit)
    all_model_rows = []
    for idx, tgt in enumerate(TARGET_COLS):
        for name in model_order:
            all_model_rows.append(pd.DataFrame({
                "Channel": TARGET_LABEL[tgt],
                "Model": name,
                "Timestamp": timestamps,
                "Observed_Value (L/h)": y_test[:, idx],
                "Predicted_Raw (L/h)": model_preds_raw[name][:, idx],
                "Predicted_Clipped (L/h)": model_preds[name][:, idx],
            }))
    all_model_df = pd.concat(all_model_rows, ignore_index=True)
    all_model_df.to_csv(W("all_models_observed_predicted_real.csv"),
                        index=False, encoding="utf-8-sig")

    # ---------------- negative-prediction audit ----------------
    print("[5/6] auditing negative values ...")
    neg_rows = []
    for idx, tgt in enumerate(TARGET_COLS):
        label = TARGET_LABEL[tgt]
        y_te = y_test[:, idx]
        for name in model_order:
            p_raw = model_preds_raw[name][:, idx]
            n_neg = int(np.sum(p_raw < 0))
            neg_rows.append({
                "Channel": label,
                "Model": name,
                "Observed negative count": int(np.sum(y_te < 0)),
                "Observed min (L/h)": float(np.min(y_te)),
                "Raw negative predictions": n_neg,
                "Raw negative share (%)": round(100.0 * n_neg / len(y_te), 4),
                "Raw prediction min (L/h)": round(float(np.min(p_raw)), 6),
                "After-clipping negative predictions": int(np.sum(np.maximum(0.0, p_raw) < 0)),
            })
    # fast path: RF tree-level (filled later by script 3)
    neg_df = pd.DataFrame(neg_rows)
    neg_df.to_csv(W("negative_prediction_audit_real.csv"),
                  index=False, encoding="utf-8-sig")

    # training-target non-negativity (the analytic reason a tree ensemble
    # cannot output a negative value when every training label is >= 0)
    train_target_bounds = {
        TARGET_LABEL[t]: {
            "train_min": float(np.min(y_train[:, i])),
            "train_max": float(np.max(y_train[:, i])),
            "train_mean": float(np.mean(y_train[:, i])),
        }
        for i, t in enumerate(TARGET_COLS)
    }

    # ---------------- figures ----------------
    print("[6/6] drawing figures ...")
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    # Diagnostic plot: observed vs predicted (proposed RF)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11))
    for idx, tgt in enumerate(TARGET_COLS):
        ax = axes.flatten()[idx]
        obs = y_test[:, idx]
        pred = model_preds["Proposed Random Forest"][:, idx]
        ax.scatter(obs, pred, s=8, alpha=0.25, color="#1f77b4", edgecolors="none")
        lo = min(obs.min(), pred.min())
        hi = max(obs.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.6, label="1:1 reference")
        m = compute_metrics(obs, pred)
        ax.set_title("%s\nMAE=%.3f  RMSE=%.3f  R2=%s"
                     % (TARGET_LABEL[tgt], m["MAE"], m["RMSE"], m["R2"]))
        ax.set_xlabel("Observed dosage (L/h)")
        ax.set_ylabel("Predicted dosage (L/h)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(W("diagnostic_rf_observed_vs_predicted_real.pdf"), bbox_inches="tight")
    fig.savefig(W("diagnostic_rf_observed_vs_predicted_real.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Diagnostic plot: array-level failure diagnostics (real arrays)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    # (A) signed residuals
    ax = axes[0, 0]
    for idx, tgt in enumerate(TARGET_COLS):
        res = y_test[:, idx] - model_preds["Proposed Random Forest"][:, idx]
        ax.hist(res, bins=80, histtype="step", lw=1.3, label=TARGET_LABEL[tgt])
        lo, hi = np.percentile(res, [1, 99])
        ax.axvline(lo, color="grey", ls=":", lw=0.8)
        ax.axvline(hi, color="grey", ls=":", lw=0.8)
    ax.axvline(0, color="k", lw=1)
    ax.set_title("(A) Signed residual distributions (RF)")
    ax.set_xlabel("observed - predicted (L/h)")
    ax.set_ylabel("count")
    ax.legend(fontsize=7)
    ax.grid(True, ls="--", alpha=0.35)
    # (B) ECDF of |residual|
    ax = axes[0, 1]
    for idx, tgt in enumerate(TARGET_COLS):
        absres = np.sort(np.abs(y_test[:, idx] - model_preds["Proposed Random Forest"][:, idx]))
        ax.plot(absres, np.arange(1, len(absres) + 1) / len(absres),
                lw=1.3, label=TARGET_LABEL[tgt])
    ax.set_xlim(0, 15)
    ax.set_title("(B) Empirical CDF of absolute residual (RF)")
    ax.set_xlabel("|residual| (L/h)")
    ax.set_ylabel("cumulative probability")
    ax.legend(fontsize=7)
    ax.grid(True, ls="--", alpha=0.35)
    # (C) counts below the 0 L/h lower bound
    ax = axes[1, 0]
    x = np.arange(len(TARGET_COLS))
    width = 0.14
    series = [
        ("Observed", [int(np.sum(y_test[:, i] < 0)) for i in range(len(TARGET_COLS))]),
        ("RF (raw)", [int(np.sum(model_preds_raw["Proposed Random Forest"][:, i] < 0)) for i in range(len(TARGET_COLS))]),
        ("LR (raw)", [int(np.sum(model_preds_raw["Linear Regression"][:, i] < 0)) for i in range(len(TARGET_COLS))]),
        ("SVR (raw)", [int(np.sum(model_preds_raw["SVR"][:, i] < 0)) for i in range(len(TARGET_COLS))]),
        ("GBRT (raw)", [int(np.sum(model_preds_raw["Gradient Boosting (GBRT)"][:, i] < 0)) for i in range(len(TARGET_COLS))]),
    ]
    for k, (name, vals) in enumerate(series):
        ax.bar(x + (k - 2) * width, vals, width, label=name, color=colors[k])
        for xi, v in zip(x + (k - 2) * width, vals):
            if v > 0:
                ax.annotate(str(v), (xi, v), ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([TARGET_LABEL[t] for t in TARGET_COLS], fontsize=8, rotation=10)
    ax.set_title("(C) Values below the 0 L/h lower bound")
    ax.set_ylabel("count")
    ax.legend(fontsize=7)
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    # (D) number of unique observed values (log scale)
    ax = axes[1, 1]
    u = [len(np.unique(y_test[:, i])) for i in range(len(TARGET_COLS))]
    bars = ax.bar([TARGET_LABEL[t] for t in TARGET_COLS], u, color="#4c72b0")
    ax.set_yscale("log")
    ax.set_title("(D) Unique observed values in the hold-out test set")
    ax.set_ylabel("unique values (log scale)")
    ax.tick_params(axis="x", labelrotation=10, labelsize=8)
    for b, v in zip(bars, u):
        ax.annotate(str(v), (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=8)
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(W("diagnostic_array_failure_diagnostics_real.pdf"), bbox_inches="tight")
    fig.savefig(W("diagnostic_array_failure_diagnostics_real.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Supplementary -- feature importance (RF, MDI) with the 9 real features
    fig, ax = plt.subplots(figsize=(9, 5.5))
    imp = rf.feature_importances_
    order = np.argsort(imp)[::-1]
    eng = ["Influent Turbidity", "Influent pH", "Influent NH3-N", "Influent DO",
           "Influent Flow Rate", "Sedimentation pH-1", "Sedimentation pH-2",
           "Sedimentation pH-3", "Sedimentation pH-4"]
    ax.barh([eng[i] for i in order][::-1], imp[order][::-1], color="#4c72b0")
    ax.set_xlabel("Mean decrease in impurity (MDI)")
    ax.set_title("Random-forest feature importance, real SCADA data")
    ax.grid(True, axis="x", ls="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(W("fig_rf_feature_importance_real.pdf"), bbox_inches="tight")
    fig.savefig(W("fig_rf_feature_importance_real.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------- summary ----------------
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_matrix": IN_CSV,
        "rows_total": int(n_total),
        "rows_train": int(n_train),
        "rows_test": int(len(test_df)),
        "train_window": [str(train_df["Timestamp"].iloc[0]), str(train_df["Timestamp"].iloc[-1])],
        "test_window": [str(test_df["Timestamp"].iloc[0]), str(test_df["Timestamp"].iloc[-1])],
        "split": "strict chronological 80/20 after Phase-1 cleaning",
        "seed": SEED,
        "features": FEATURE_COLS,
        "targets": TARGET_COLS,
        "train_target_bounds": train_target_bounds,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "runtime_seconds": None,
    }
    summary["runtime_seconds"] = round((datetime.now() - t0).total_seconds(), 1)
    with open(W("phase2_training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 78)
    print("RF performance (Random Forest, real hold-out test set, N=%d per channel)" % len(test_df))
    print(rf_metrics_df.to_string(index=False))
    print("=" * 78)
    print("Negative predictions (raw, before physical clipping):")
    print(neg_df[["Channel", "Model", "Raw negative predictions", "Raw prediction min (L/h)"]]
          .to_string(index=False))
    print("=" * 78)
    print("runtime: %.1f s -> outputs in %s" % (summary["runtime_seconds"], OUT_DIR))


if __name__ == "__main__":
    _log_path = W("run_01_training_log.txt")
    _log = open(_log_path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, _log)
    sys.stderr = _Tee(sys.__stderr__, _log)
    try:
        main()
    finally:
        sys.stdout.flush()
        _log.close()
