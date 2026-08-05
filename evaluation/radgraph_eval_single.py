"""RadGraph-F1 evaluation for a single prediction CSV.

Requires the radgraph environment (transformers 4.x, F1RadGraph radgraph-xl).
Usage: CUDA_VISIBLE_DEVICES=0 python radgraph_eval_single.py --csv <pred.csv> --name ALTER --save_dir <dir>
The input CSV must contain the columns GT_combined_report and Pred_combined_report.
Writes <save_dir>/radgraph_summary.csv.
"""
import os
import argparse
import pandas as pd

import radgraph_eval_all_models as r
from radgraph import F1RadGraph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--name", default="ALTER")
    ap.add_argument("--save_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.save_dir, exist_ok=True)

    print("Initializing F1RadGraph (radgraph-xl, CPU)...", flush=True)
    scorer = F1RadGraph(reward_level='all', model_type='radgraph-xl', cuda=-1)
    row = r.eval_model(a.name, a.csv, scorer)
    print("RadGraph result:", row, flush=True)
    pd.DataFrame([row]).to_csv(os.path.join(a.save_dir, "radgraph_summary.csv"), index=False)
    print(f"saved → {a.save_dir}/radgraph_summary.csv", flush=True)


if __name__ == "__main__":
    main()
