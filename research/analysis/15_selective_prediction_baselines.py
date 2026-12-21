# -*- coding: utf-8 -*-
"""Compare selective prediction rules on the chronological hold-out."""

import csv
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = Path(os.environ.get("PRIVATE_SUPPLEMENT", HERE.parent))
OUTPUT = Path(os.environ.get("SELECTIVE_OUTPUT", HERE / "results"))
OUTPUT.mkdir(exist_ok=True, parents=True)

FEATURES = ["进水浊度", "进水PH", "进水氨氮", "进水溶解氧", "进水流量",
            "沉淀水PH1", "沉淀水PH2", "沉淀水PH3", "沉淀水PH4"]
TARGETS = ["加矾流量（北池）", "加矾流量（南池）", "2#加氯流量", "3#加氯流量"]
CHANNELS = ["North PAC", "South PAC", "No.2 chlorine", "No.3 chlorine"]
GATE_COLUMNS = ["I4_delta_N", "I4_delta_S", "I4_delta_C2", "I4_delta_C3"]

COVERAGE_GRID = np.arange(0.02, 1.0001, 0.01)
CONFORMAL_QUANTILE = 0.90
KNN_NEIGHBOURS = 5
CALIBRATION_FRACTION = 0.2


def first_existing(*paths):
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("None of these exist: " + ", ".join(str(p) for p in paths))


def load_inputs():
    replay = first_existing(
        PACKAGE_ROOT / "04_safety_tests" / "gate_replay_per_row.csv",
        HERE / "gate_replay_per_row.csv",
    )
    split = first_existing(
        PACKAGE_ROOT / "02_model_results" / "train_test_split_index.csv",
    )
    forest = first_existing(
        PACKAGE_ROOT / "02_model_results" / "random_forest_default.joblib",
    )
    return replay, split, forest


def risk_coverage(error, score):
    order = np.argsort(score, kind="mergesort")
    ordered = error[order]
    cumulative = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)
    coverage = np.arange(1, len(ordered) + 1) / len(ordered)
    picks = np.searchsorted(coverage, COVERAGE_GRID, side="left")
    picks = np.clip(picks, 0, len(cumulative) - 1)
    return COVERAGE_GRID, cumulative[picks]


def aurc(error, score):
    coverage, risk = risk_coverage(error, score)
    # numpy renamed trapz to trapezoid in 2.0; support both.
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return float(integrate(risk, coverage) / (coverage[-1] - coverage[0]))


def main():
    replay_path, split_path, forest_path = load_inputs()
    frame = pd.read_csv(replay_path, low_memory=False)
    split = pd.read_csv(split_path)
    # The split index was written after Phase-1 cleaning, so it carries the 44,052
    # released rows while the replay file also carries the 588 excluded ones. The
    # two are joined on the timestamp, which both files record.
    split["Timestamp"] = pd.to_datetime(split["timestamp"])
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"])
    frame = frame.merge(split[["Timestamp", "split"]], on="Timestamp", how="left")
    fitting = frame[frame["split"] == "fitting"].reset_index(drop=True)
    holdout = frame[frame["split"] == "hold-out"].reset_index(drop=True)
    print(f"fitting {len(fitting)} rows, hold-out {len(holdout)} rows")

    mean = fitting[FEATURES].mean()
    sd = fitting[FEATURES].std().replace(0, 1.0)
    z_fit = ((fitting[FEATURES] - mean) / sd).to_numpy(dtype=np.float64)
    z_hold = ((holdout[FEATURES] - mean) / sd).to_numpy(dtype=np.float64)

    selectors = {}

    # kNN distance in the standardised feature space.
    neighbours = NearestNeighbors(n_neighbors=KNN_NEIGHBOURS).fit(z_fit)
    distance, _ = neighbours.kneighbors(z_hold)
    selectors["knn_distance"] = distance[:, -1]

    # Mahalanobis distance.
    covariance = np.cov(z_fit, rowvar=False) + np.eye(z_fit.shape[1]) * 1e-6
    inverse = np.linalg.pinv(covariance)
    centred = z_hold - z_fit.mean(axis=0)
    selectors["mahalanobis"] = np.sqrt(np.einsum("ij,jk,ik->i", centred, inverse, centred))

    # Forest dispersion and the per-tree quantile spread.
    forest = joblib.load(forest_path)
    # The forest was fitted on raw measurements. Standardize distances only.
    if hasattr(forest, "feature_names_in_") and list(forest.feature_names_in_) != FEATURES:
        raise ValueError("Forest feature order differs from replay")
    x_hold_forest = holdout[FEATURES].to_numpy(dtype=np.float64)
    tree_predictions = np.stack([tree.predict(x_hold_forest) for tree in forest.estimators_])
    selectors["forest_dispersion"] = tree_predictions.std(axis=0)
    selectors["forest_quantile_spread"] = (
        np.quantile(tree_predictions, 0.9, axis=0) - np.quantile(tree_predictions, 0.1, axis=0))

    # The deployed gate's criterion, and the oracle upper bound.
    selectors["gate_history_deviation"] = holdout[GATE_COLUMNS].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(42)
    selectors["random"] = rng.random((len(holdout), len(CHANNELS)))

    observed = holdout[TARGETS].to_numpy(dtype=np.float64)
    predicted = holdout[["model_N", "model_S", "model_C2", "model_C3"]].to_numpy(dtype=np.float64)
    error = np.abs(predicted - observed)
    selectors["oracle"] = error.copy()

    # Calibration slice: the last part of the fitting period, used to set the
    # threshold that a conformal-style rule would carry into the hold-out.
    calibration_size = int(len(fitting) * CALIBRATION_FRACTION)
    calibration = fitting.iloc[-calibration_size:].reset_index(drop=True)
    z_cal = ((calibration[FEATURES] - mean) / sd).to_numpy(dtype=np.float64)
    x_cal_forest = calibration[FEATURES].to_numpy(dtype=np.float64)
    cal_tree = np.stack([tree.predict(x_cal_forest) for tree in forest.estimators_])
    for data, trees in [(holdout, tree_predictions), (calibration, cal_tree)]:
        reference = data[["model_N", "model_S", "model_C2", "model_C3"]].to_numpy()
        diff = np.abs(trees.mean(axis=0) - reference)
        print("Maximum absolute difference from archived predictions:", diff.max())
        np.testing.assert_allclose(trees.mean(axis=0), reference, rtol=0, atol=1e-4)
    cal_error = np.abs(calibration[["model_N", "model_S", "model_C2", "model_C3"]]
                       .to_numpy(dtype=np.float64)
                       - calibration[TARGETS].to_numpy(dtype=np.float64))
    cal_distance, _ = neighbours.kneighbors(z_cal)
    cal_centred = z_cal - z_fit.mean(axis=0)
    calibration_scores = {
        "knn_distance": cal_distance[:, -1],
        "mahalanobis": np.sqrt(np.einsum("ij,jk,ik->i", cal_centred, inverse, cal_centred)),
        "forest_dispersion": cal_tree.std(axis=0),
        "forest_quantile_spread": np.quantile(cal_tree, 0.9, axis=0)
        - np.quantile(cal_tree, 0.1, axis=0),
        "gate_history_deviation": calibration[GATE_COLUMNS].to_numpy(dtype=np.float64),
        "oracle": cal_error,
    }

    curve_rows, aurc_rows, conformal_rows = [], [], []
    summary = {"unit": "absolute error against the recorded historical dose, L/h",
               "holdout_rows": int(len(holdout)), "channels": {},
               "selectors": list(selectors)}
    for index, channel in enumerate(CHANNELS):
        channel_summary = {}
        no_gate = float(error[:, index].mean())
        channel_summary["no_gate_mae"] = round(no_gate, 4)
        for name, score in selectors.items():
            values = score[:, index] if score.ndim > 1 else score
            coverage, risk = risk_coverage(error[:, index], values)
            for c, r in zip(coverage, risk):
                curve_rows.append({"channel": channel, "selector": name,
                                   "coverage": round(float(c), 4),
                                   "released_mae": round(float(r), 4)})
            value = aurc(error[:, index], values)
            aurc_rows.append({"channel": channel, "selector": name,
                              "aurc": round(value, 4),
                              "aurc_relative_to_no_gate": round(value / no_gate, 4)})
            channel_summary[name] = {"aurc": round(value, 4),
                                     "aurc_relative": round(value / no_gate, 4)}
            if name in calibration_scores:
                cal_values = (calibration_scores[name][:, index]
                              if calibration_scores[name].ndim > 1
                              else calibration_scores[name])
                threshold = float(np.quantile(cal_values, CONFORMAL_QUANTILE))
                released = values <= threshold
                conformal_rows.append({
                    "channel": channel, "selector": name,
                    "calibration_threshold": round(threshold, 4),
                    "holdout_coverage": round(float(released.mean()), 4),
                    "holdout_mae": round(float(error[released, index].mean())
                                         if released.any() else float("nan"), 4),
                })
        summary["channels"][channel] = channel_summary

    def write(name, rows):
        path = OUTPUT / name
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("wrote", name, len(rows), "rows")

    write("selective_prediction_curves.csv", curve_rows)
    write("selective_prediction_aurc.csv", aurc_rows)
    write("selective_prediction_conformal.csv", conformal_rows)
    (OUTPUT / "selective_prediction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for channel in CHANNELS:
        line = " ".join(f"{name}={summary['channels'][channel][name]['aurc_relative']:.3f}"
                        for name in ("gate_history_deviation", "forest_dispersion",
                                     "forest_quantile_spread", "knn_distance",
                                     "mahalanobis", "random", "oracle"))
        print(f"{channel:18s} relative AURC: {line}")


if __name__ == "__main__":
    main()