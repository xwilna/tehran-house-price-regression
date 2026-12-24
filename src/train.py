"""Compare regressors for Tehran house prices (log-target).

Usage:
    python -m src.train                    # documented synthetic data
    python -m src.train --csv listings.csv # your real listings CSV

Writes artifacts/metrics.json and plots (PNG, git-ignored).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import generate_synthetic, load_csv

ARTIFACTS = "artifacts"
NUMERIC = ["area_m2", "rooms", "building_age_years", "floor",
           "elevator", "parking", "storage", "area_per_room"]
CATEGORICAL = ["district", "tier"]


def add_features(df):
    df = df.copy()
    df["area_per_room"] = df["area_m2"] / df["rooms"]
    return df


def make_preprocessor(scale=False):
    num = Pipeline([("scaler", StandardScaler())]) if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def regression_metrics(y_true_price, pred_price):
    return {
        "rmse_million_toman": round(float(np.sqrt(mean_squared_error(y_true_price, pred_price))), 1),
        "mae_million_toman": round(float(mean_absolute_error(y_true_price, pred_price)), 1),
        "mape_pct": round(float(np.mean(np.abs(y_true_price - pred_price) / y_true_price) * 100), 2),
        "r2": round(float(r2_score(y_true_price, pred_price)), 4),
        "r2_log_price": round(float(r2_score(np.log(y_true_price), np.log(pred_price))), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="real listings CSV (default: synthetic data)")
    ap.add_argument("--n", type=int, default=4000, help="synthetic rows")
    args = ap.parse_args()
    os.makedirs(ARTIFACTS, exist_ok=True)

    if args.csv:
        df, source = load_csv(args.csv), f"user CSV: {args.csv}"
    else:
        df = generate_synthetic(n=args.n, seed=42)
        source = "SYNTHETIC data from src.data.generate_synthetic (seed=42)"
    df = add_features(df)
    X, y_log = df[NUMERIC + CATEGORICAL], np.log(df["price_million_toman"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=42)
    print(f"source: {source}\nrows={len(df)} train={len(X_train)} test={len(X_test)}")

    models = {
        "ridge": Pipeline([("prep", make_preprocessor(scale=True)),
                           ("reg", Ridge(alpha=1.0))]),
        "random_forest": Pipeline([("prep", make_preprocessor()),
                                   ("reg", RandomForestRegressor(
                                       n_estimators=400, min_samples_leaf=2,
                                       n_jobs=-1, random_state=42))]),
        "hist_gradient_boosting": Pipeline([
            ("prep", make_preprocessor()),
            ("reg", HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.06, random_state=42))]),
    }
    results = {"data_source": source, "n_rows": int(len(df)),
               "target": "log(price_million_toman), metrics reported on price scale",
               "price_million_toman_summary": {
                   k: round(float(v), 1) for k, v in
                   df["price_million_toman"].describe()[["mean", "50%", "min", "max"]].items()},
               "models": {}}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        pred_price = np.exp(model.predict(X_test))
        results["models"][name] = regression_metrics(np.exp(y_test), pred_price)
        m = results["models"][name]
        print(f"{name:26s} MAPE={m['mape_pct']:.2f}%  MAE={m['mae_million_toman']:,.0f}M Toman  "
              f"R2={m['r2']:.4f}  R2(log)={m['r2_log_price']:.4f}")

    best = min(results["models"], key=lambda n: results["models"][n]["mape_pct"])
    results["best_model_by_mape"] = best

    perm = permutation_importance(fitted[best], X_test, y_test,
                                  n_repeats=5, random_state=42,
                                  scoring="neg_root_mean_squared_error")
    imp = sorted(zip(X_test.columns, perm.importances_mean),
                 key=lambda t: t[1], reverse=True)
    results["permutation_importance"] = {
        "model": best, "scoring": "increase in log-price RMSE when shuffled",
        "features": [{"feature": f, "importance": round(float(v), 4)} for f, v in imp]}

    fig, ax = plt.subplots(figsize=(6, 5))
    pred_price = np.exp(fitted[best].predict(X_test))
    ax.scatter(np.exp(y_test) / 1000, pred_price / 1000, s=8, alpha=0.5)
    lims = [0, max(np.exp(y_test).max(), pred_price.max()) / 1000]
    ax.plot(lims, lims, "r--")
    ax.set_xlabel("Actual price (billion Toman)")
    ax.set_ylabel("Predicted price (billion Toman)")
    ax.set_title(f"Predicted vs actual — {best} (test set)")
    fig.savefig(os.path.join(ARTIFACTS, "pred_vs_actual.png"), bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(ARTIFACTS, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nBest model by MAPE: {best}")
    print("Permutation importance:", [(f["feature"], f["importance"])
                                      for f in results["permutation_importance"]["features"]])


if __name__ == "__main__":
    main()
