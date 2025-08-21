# run.py
import os, yaml
from src.eda import run_eda
from src.viz import run_viz
from src.sentiment import run_sentiment


def main(cfg_path="config.yaml"):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    csv_path   = cfg["dataset_path"]
    text_col   = cfg["text_column"]
    numeric    = cfg.get("numeric_columns", [])
    cat_col    = cfg.get("category_column")
    out_dir    = cfg.get("output_dir", "reports")
    figs_dir   = cfg.get("figures_dir", "reports/figures")
    topk       = int(cfg.get("top_k_categories", 10))

    # 1) EDA
    eda_json = os.path.join(out_dir, "eda_report.json")
    df = run_eda(csv_path, numeric, eda_json)

    # 2) Visualization
    run_viz(df, numeric, cat_col, topk, figs_dir)

    # 3) Sentiment
    run_sentiment(csv_path, text_col, "data/processed/sentiment_results.csv")

if __name__ == "__main__":
    main()
