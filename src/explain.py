"""
explain.py
──────────
SHAP explainability for the Power Outage Risk ML model.

Generates:
  outputs/shap/shap_summary.png      — global feature importance (bar)
  outputs/shap/shap_beeswarm.png     — beeswarm plot (direction of impact)
  outputs/shap/shap_report.csv       — per-utility SHAP values
  outputs/shap/top_drivers.json      — top 5 risk drivers for each utility

Usage:
    python -m src.explain
    python -m src.explain --top 5 --out outputs/shap
"""

from __future__ import annotations
import argparse
import json
import warnings
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from pathlib import Path


FEATURE_COLS = None   # auto-detected from model at runtime

FEATURE_LABELS = {
    "weather_event_count":                       "Storm Event Count",
    "total_damage_usd":                          "Total Storm Damage ($)",
    "total_property_damage_usd":                 "Property Damage ($)",
    "total_crops_damage_usd":                    "Crop Damage ($)",
    "INJURIES_DIRECT":                           "Direct Injuries",
    "INJURIES_INDIRECT":                         "Indirect Injuries",
    "DEATHS_DIRECT":                             "Direct Deaths",
    "DEATHS_INDIRECT":                           "Indirect Deaths",
    "MAGNITUDE":                                 "Storm Magnitude",
    "months_with_events":                        "Months with Storm Activity",
    "County_Count":                              "Counties Served",
    "IEEE_AllEvents_SAIFI_times_per_yr":         "SAIFI (outages/yr)",
    "IEEE_AllEvents_CAIDI_min_per_interruption": "CAIDI (min/interruption)",
    "IEEE_NoMED_SAIDI_min_per_yr":               "SAIDI excl. Major Events",
    "IEEE_NoMED_SAIFI_times_per_yr":             "SAIFI excl. Major Events",
    "human_impact_score":                        "Human Impact Score",
    "log_total_damage":                          "Log Storm Damage",
    "TRE":  "NERC: TRE", "FRCC": "NERC: FRCC", "MRO": "NERC: MRO",
    "NPCC": "NERC: NPCC","RFC":  "NERC: RFC",   "SERC":"NERC: SERC",
    "SPP":  "NERC: SPP", "WECC": "NERC: WECC",  "CAISO":"ISO: CAISO",
    "ERCOT":"ISO: ERCOT","PJM":  "ISO: PJM",    "NYISO":"ISO: NYISO",
    "MISO": "ISO: MISO", "ISONE":"ISO: ISONE",
}


def load_data(data_dir: str = "data", model=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = Path(data_dir) / "gold" / "utility_features.parquet"
    df   = pd.read_parquet(path)
    # Auto-detect feature columns from model if possible
    if model is not None:
        try:
            from sklearn.pipeline import Pipeline
            est = model[-1] if isinstance(model, Pipeline) else model
            if hasattr(est, "feature_names_in_"):
                cols = list(est.feature_names_in_)
            elif hasattr(model, "feature_names_in_"):
                cols = list(model.feature_names_in_)
            else:
                # Try getting from ColumnTransformer inside pipeline
                ct = model[0] if isinstance(model, Pipeline) else None
                if ct and hasattr(ct, "feature_names_in_"):
                    cols = list(ct.feature_names_in_)
                else:
                    cols = [c for c in df.columns
                            if c not in ("Utility Number","Utility Name","State",
                                         "Ownership","NERC Region","risk_category",
                                         "risk_score","high_risk","saidi_rank_pct",
                                         "saifi_rank_pct","estimated_annual_loss_usd",
                                         "nerc_sla_breach_risk","sla_breach_margin_min")]
        except Exception:
            cols = [c for c in df.columns
                    if df[c].dtype in ("float64","int64","float32","int32")]
    else:
        cols = [c for c in df.columns
                if df[c].dtype in ("float64","int64","float32","int32")]
    available = [c for c in cols if c in df.columns]
    X = df[available].fillna(0)
    return df, X


def run(data_dir: str = "data", model_path: str = "outputs/models/best_model.pkl",
        out_dir: str = "outputs/shap", top_n: int = 5) -> dict:

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading model and data...")
    model = joblib.load(model_path)
    df, X = load_data(data_dir, model)
    available = X.columns.tolist()

    # Rename for readable labels in plots
    X_plot = X.rename(columns={c: FEATURE_LABELS.get(c, c) for c in available})

    print("Computing SHAP values...")
    from sklearn.pipeline import Pipeline
    # Handle sklearn Pipeline — extract final estimator and transform X
    if isinstance(model, Pipeline):
        X_transformed = model[:-1].transform(X)
        final_estimator = model[-1]
        import pandas as _pd
        X_transformed = _pd.DataFrame(X_transformed, columns=X.columns) if hasattr(X_transformed, 'shape') and len(X_transformed.shape) == 2 else X
        try:
            explainer  = shap.LinearExplainer(final_estimator, X_transformed)
            shap_values = explainer.shap_values(X_transformed)
        except Exception:
            explainer  = shap.KernelExplainer(
                lambda x: model.predict_proba(x)[:, 1], shap.sample(X, 50))
            shap_values = explainer.shap_values(X, nsamples=50)
        X = X_transformed
    else:
        try:
            explainer  = shap.LinearExplainer(model, X)
            shap_values = explainer.shap_values(X)
        except Exception:
            explainer  = shap.KernelExplainer(
                lambda x: model.predict_proba(x)[:, 1], shap.sample(X, 50))
            shap_values = explainer.shap_values(X, nsamples=50)

    # ── Global summary bar chart ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_plot, plot_type="bar",
                      show=False, color="#E74C3C")
    plt.title("Global Feature Importance — Power Outage Risk Model",
              fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Mean |SHAP value| (impact on model output)", fontsize=11)
    plt.tight_layout()
    bar_path = out / "shap_summary.png"
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {bar_path}")

    # ── Beeswarm plot ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_values, X_plot, show=False)
    plt.title("SHAP Beeswarm — Feature Impact Direction & Magnitude",
              fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    bee_path = out / "shap_beeswarm.png"
    plt.savefig(bee_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {bee_path}")

    # ── Per-utility SHAP CSV ──────────────────────────────────────────
    shap_df = pd.DataFrame(shap_values, columns=available)
    shap_df.columns = [FEATURE_LABELS.get(c, c) for c in available]
    shap_df.insert(0, "Utility Name", df["Utility Name"].values)
    shap_df.insert(1, "State",        df["State"].values)
    shap_df.insert(2, "risk_category", df["risk_category"].values)
    shap_df.insert(3, "risk_score",   df["risk_score"].round(4).values)
    csv_path = out / "shap_report.csv"
    shap_df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    # ── Top N drivers per utility (JSON) ──────────────────────────────
    drivers = []
    feat_labels = [FEATURE_LABELS.get(c, c) for c in available]
    for i, row in df.iterrows():
        sv = shap_values[i] if i < len(shap_values) else shap_values[-1]
        top_idx = np.argsort(np.abs(sv))[::-1][:top_n]
        drivers.append({
            "utility":       row["Utility Name"],
            "state":         row["State"],
            "risk_category": row["risk_category"],
            "risk_score":    round(float(row["risk_score"]), 4),
            "top_drivers": [
                {
                    "feature": feat_labels[j],
                    "shap_value": round(float(sv[j]), 4),
                    "direction": "increases risk" if sv[j] > 0 else "decreases risk"
                }
                for j in top_idx
            ]
        })
    json_path = out / "top_drivers.json"
    json_path.write_text(json.dumps(drivers, indent=2))
    print(f"  Saved: {json_path}")

    # ── Global top features summary ───────────────────────────────────
    mean_abs = np.abs(shap_values).mean(axis=0)
    global_importance = sorted(
        zip(feat_labels, mean_abs), key=lambda x: x[1], reverse=True
    )
    result = {
        "model":            model_path,
        "utilities_scored": len(df),
        "top_features":     [{"feature": f, "mean_abs_shap": round(v, 4)}
                             for f, v in global_importance[:top_n]],
        "outputs": {
            "bar_chart":   str(bar_path),
            "beeswarm":    str(bee_path),
            "csv_report":  str(csv_path),
            "json_drivers": str(json_path),
        }
    }
    print("\nTop global risk drivers:")
    for item in result["top_features"]:
        print(f"  {item['feature']:40s} {item['mean_abs_shap']:.4f}")
    return result


def main():
    ap = argparse.ArgumentParser(description="SHAP explainability for the risk model")
    ap.add_argument("--data-dir",    default="data")
    ap.add_argument("--model",       default="outputs/models/best_model.pkl")
    ap.add_argument("--out",         default="outputs/shap")
    ap.add_argument("--top",         type=int, default=5)
    a = ap.parse_args()
    run(a.data_dir, a.model, a.out, a.top)


if __name__ == "__main__":
    main()
