"""GREEN score scoring helpers, based on the GREEN-RadLlama2-7b model.

Used by green_eval_single.py.
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

# Use local patched GREEN (batch_encode_plus → __call__ for transformers 5.x compat)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'GREEN'))
from green_score.green import GREEN

MODEL_PATH = os.environ.get('GREEN_MODEL_PATH', '/path/to/GREEN-RadLlama2-7b')  # set GREEN_MODEL_PATH env var


def strip_region_prefix(text):
    text = re.sub(r"The region \d+ is [^:]+: ", "", str(text))
    return re.sub(r'\s+', ' ', text).strip()


def eval_model(name, csv_path, scorer):
    df = pd.read_csv(csv_path)
    preds = [strip_region_prefix(p) for p in df['Pred_combined_report'].tolist()]
    gts = [strip_region_prefix(g) for g in df['GT_combined_report'].tolist()]

    print(f"\n{'='*60}", flush=True)
    print(f"  GREEN Score: {name} ({len(df)} samples)", flush=True)
    print(f"{'='*60}", flush=True)

    mean_score, std_score, green_scores, summary, results_df = scorer(refs=gts, hyps=preds)

    # compute_summary_stats=False returns None for mean/std, compute manually
    if mean_score is None:
        green_scores_clean = [s for s in green_scores if s is not None]
        mean_score = np.mean(green_scores_clean) if green_scores_clean else 0.0
        std_score = np.std(green_scores_clean) if green_scores_clean else 0.0

    print(f"  GREEN Score: {mean_score:.4f}±{std_score:.4f}", flush=True)

    return {
        "Model": name,
        "GREEN": f"{mean_score:.4f}±{std_score:.4f}",
    }, results_df

