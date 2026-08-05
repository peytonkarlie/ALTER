"""RadGraph-F1 scoring helpers.

Requires the radgraph environment (transformers 4.x). Used by radgraph_eval_single.py.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

from radgraph import F1RadGraph


def strip_region_prefix(text):
    text = re.sub(r"The region \d+ is [^:]+: ", "", str(text))
    return re.sub(r'\s+', ' ', text).strip()


def eval_model(name, csv_path, scorer):
    df = pd.read_csv(csv_path)
    preds = [strip_region_prefix(p) for p in df['Pred_combined_report'].tolist()]
    gts = [strip_region_prefix(g) for g in df['GT_combined_report'].tolist()]

    print(f"\n{'='*60}", flush=True)
    print(f"  RadGraph-F1: {name} ({len(df)} samples)", flush=True)
    print(f"{'='*60}", flush=True)

    # Process in batches to avoid OOM
    batch_size = 64
    all_rewards_partial = []
    all_rewards_complete = []
    all_rewards_all = []
    for i in range(0, len(preds), batch_size):
        batch_preds = preds[i:i+batch_size]
        batch_gts = gts[i:i+batch_size]
        (_, reward_list, _, _) = scorer(refs=batch_gts, hyps=batch_preds)
        # reward_list is tuple of 3 lists: (partial, complete, all)
        all_rewards_partial.extend(reward_list[0])
        all_rewards_complete.extend(reward_list[1])
        all_rewards_all.extend(reward_list[2])
        print(f"    Batch {i//batch_size + 1}/{(len(preds)-1)//batch_size + 1}: "
              f"partial={np.mean(reward_list[0]):.4f} complete={np.mean(reward_list[1]):.4f} "
              f"all={np.mean(reward_list[2]):.4f}", flush=True)

    rg_partial = np.mean(all_rewards_partial)
    rg_complete = np.mean(all_rewards_complete)
    rg_all = np.mean(all_rewards_all)
    print(f"  RadGraph-F1 (partial): {rg_partial:.4f}", flush=True)
    print(f"  RadGraph-F1 (complete): {rg_complete:.4f}", flush=True)
    print(f"  RadGraph-F1 (all): {rg_all:.4f}", flush=True)

    return {
        "Model": name,
        "RG-F1(partial)": f"{rg_partial:.4f}",
        "RG-F1(complete)": f"{rg_complete:.4f}",
        "RG-F1(all)": f"{rg_all:.4f}",
    }

