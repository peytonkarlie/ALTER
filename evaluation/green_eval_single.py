#!/usr/bin/env python3
"""GREEN score evaluation for a single prediction CSV.

Usage: CUDA_VISIBLE_DEVICES=0 python green_eval_single.py --csv <pred.csv> --name ALTER --save_dir <dir>
The input CSV must contain the columns GT_combined_report and Pred_combined_report.
"""
import argparse, os, sys
import pandas as pd

EVALDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVALDIR)
import green_eval_all_models as g
from green_score.green import GREEN

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--name", default="ALTER")
    ap.add_argument("--save_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.save_dir, exist_ok=True)
    print(f"Init GREEN {g.MODEL_PATH}", flush=True)
    scorer = GREEN(model_name=g.MODEL_PATH, output_dir="/tmp/green_eval_single", compute_summary_stats=False)
    row, rdf = g.eval_model(a.name, a.csv, scorer)
    print("GREEN result:", row, flush=True)
    if rdf is not None:
        rdf.to_csv(os.path.join(a.save_dir, f"green_details_{a.name.lower()}.csv"), index=False)
    pd.DataFrame([row]).to_csv(os.path.join(a.save_dir, "green_summary.csv"), index=False)
    print(f"saved → {a.save_dir}/green_summary.csv", flush=True)
