# src/viz.py
import os
import pandas as pd
import matplotlib.pyplot as plt

def hist_numeric(df: pd.DataFrame, cols, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    for c in cols:
        if c not in df.columns: 
            continue
        plt.figure()
        df[c].dropna().plot(kind="hist", bins=20, edgecolor="black")
        plt.title(f"Distribution of {c}")
        plt.xlabel(c); plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"dist_{c}.png"))
        plt.close()

def top_categories(df: pd.DataFrame, cat_col: str, k: int, outdir: str):
    if not cat_col or cat_col not in df.columns: 
        return
    os.makedirs(outdir, exist_ok=True)
    counts = df[cat_col].value_counts().head(k)
    plt.figure()
    counts.plot(kind="bar")
    plt.title(f"Top {k} of {cat_col}")
    plt.xlabel(cat_col); plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"top_{cat_col}.png"))
    plt.close()

def corr_heatmap(df: pd.DataFrame, cols, outdir: str):
    num = df[cols].dropna()
    if num.empty: 
        return
    corr = num.corr(numeric_only=True)
    plt.figure()
    plt.imshow(corr, interpolation='nearest')
    plt.xticks(range(len(cols)), cols, rotation=45, ha='right')
    plt.yticks(range(len(cols)), cols)
    # اكتب قيمة الارتباط داخل كل خانة
    for i in range(len(cols)):
        for j in range(len(cols)):
            plt.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center")
    plt.title("Correlation Heatmap"); plt.colorbar()
    plt.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    plt.savefig(os.path.join(outdir, "corr_heatmap.png"))
    plt.close()

def run_viz(df: pd.DataFrame, numeric_cols, cat_col, k, outdir):
    hist_numeric(df, numeric_cols, outdir)
    top_categories(df, cat_col, k, outdir)
    corr_heatmap(df, numeric_cols, outdir)
    print(f"[VIZ] figures → {outdir}")
