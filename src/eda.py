# src/eda.py
import os, json
import numpy as np
import pandas as pd
from typing import Dict, List

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def summarize_dataframe(df: pd.DataFrame) -> Dict:
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
        "numeric_describe": df.describe(include=[np.number]).round(3).to_dict(),
        "categorical_describe": df.describe(include=['object','category']).to_dict()
    }

def detect_outliers_iqr(df: pd.DataFrame, numeric_cols: List[str]) -> Dict:
    info = {}
    for c in numeric_cols:
        if c not in df.columns: 
            continue
        x = df[c].dropna().astype(float)
        if x.empty: 
            continue
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        lb, ub = q1 - 1.5*iqr, q3 + 1.5*iqr
        outlier_mask = (df[c] < lb) | (df[c] > ub)
        info[c] = {
            "q1": float(q1), "q3": float(q3), "iqr": float(iqr),
            "lower_bound": float(lb), "upper_bound": float(ub),
            "outliers_count": int(outlier_mask.sum())
        }
    return info

def run_eda(csv_path: str, numeric_cols: List[str], out_json: str):
    df = load_data(csv_path)
    report = {
        "overview": summarize_dataframe(df),
        "outliers_iqr": detect_outliers_iqr(df, numeric_cols)
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[EDA] saved → {out_json}")
    return df
