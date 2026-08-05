#!/usr/bin/env python3
"""CE-F1 (clinical efficacy) evaluation for a single prediction CSV.

Usage: CUDA_VISIBLE_DEVICES=0 python ce_eval_single.py --csv <pred.csv> --name ALTER --save_dir <dir>
The input CSV must contain the columns GT_combined_report and Pred_combined_report.
"""
import argparse, os, sys
import torch

EVALDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVALDIR)  # classifier.py and ce_eval_all_models.py both live in evaluation/
import ce_eval_all_models as ce

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--name", default="ALTER")
    ap.add_argument("--save_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.save_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Loading RadBertClassifier from {ce.MODEL_PATH} → {device}", flush=True)
    model = ce.RadBertClassifier(n_classes=ce.NUM_LABELS)
    model.load_state_dict(torch.load(ce.MODEL_PATH, map_location=device), strict=False)
    model = model.to(device).eval()
    res = ce.eval_model_ce(a.name, a.csv, model, device, a.save_dir)
    print("CE result:", res, flush=True)
    # Write the summary row
    import csv as _csv
    with open(os.path.join(a.save_dir, "ce_summary.csv"), "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(res.keys())); w.writeheader(); w.writerow(res)
