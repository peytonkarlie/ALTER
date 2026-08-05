"""NLG evaluation pipeline for a prediction CSV.

  1. Strip the "The region N is X: " prefixes (Layer 2 / no-prefix)
  2. Compute NLG metrics (BLEU-1~4, METEOR, ROUGE-1/2/L, CIDEr)
  3. Save results to CSV

Usage:
    python eval_rltd.py --input <pred.csv> --output_dir <dir>
"""
import argparse
import os
import re
import random

import evaluate
import numpy as np
import pandas as pd
import torch
from pycocoevalcap.cider.cider import Cider


def setup_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def strip_region_prefix(text):
    """Remove 'The region N is <name>: ' prefixes from combined report text."""
    text = re.sub(r"The region \d+ is [^:]+: ", "", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def compute_nlg(predictions, references, bleu_eval, meteor_eval, rouge_eval):
    """Compute per-sample NLG scores and return dict of arrays."""
    bleu_scores = {n: [] for n in range(1, 5)}
    meteor_scores = []
    rouge1_scores, rouge2_scores, rougeL_scores = [], [], []

    for pred, ref in zip(predictions, references):
        for n in range(1, 5):
            r = bleu_eval.compute(predictions=[pred], references=[[ref]], max_order=n, smooth=True)
            bleu_scores[n].append(r['bleu'])
        meteor_scores.append(meteor_eval.compute(predictions=[pred], references=[[ref]])['meteor'])
        r = rouge_eval.compute(predictions=[pred], references=[[ref]])
        rouge1_scores.append(r['rouge1'])
        rouge2_scores.append(r['rouge2'])
        rougeL_scores.append(r['rougeL'])

    # CIDEr
    cider_scorer = Cider()
    gts_dict = {str(i): [ref] for i, ref in enumerate(references)}
    res_dict = {str(i): [pred] for i, pred in enumerate(predictions)}
    _, cider_per_sample = cider_scorer.compute_score(gts_dict, res_dict)

    return dict(
        bleu=bleu_scores,
        meteor=meteor_scores,
        rouge1=rouge1_scores,
        rouge2=rouge2_scores,
        rougeL=rougeL_scores,
        cider=list(cider_per_sample),
    )


def print_and_collect(scores, n_samples):
    results = {}
    for n in range(1, 5):
        m, s = np.mean(scores['bleu'][n]), np.std(scores['bleu'][n])
        print(f"  BLEU-{n}: {m:.4f}±{s:.4f}")
        results[f"BLEU-{n}"] = f"{m:.4f}±{s:.4f}"

    m, s = np.mean(scores['meteor']), np.std(scores['meteor'])
    print(f"  METEOR: {m:.4f}±{s:.4f}")
    results["METEOR"] = f"{m:.4f}±{s:.4f}"

    for key, label in [('rouge1', 'ROUGE-1'), ('rouge2', 'ROUGE-2'), ('rougeL', 'ROUGE-L')]:
        m, s = np.mean(scores[key]), np.std(scores[key])
        print(f"  {label}: {m:.4f}±{s:.4f}")
        results[label] = f"{m:.4f}±{s:.4f}"

    m, s = np.mean(scores['cider']), np.std(scores['cider'])
    print(f"  CIDEr: {m:.4f}±{s:.4f}")
    results["CIDEr"] = f"{m:.4f}±{s:.4f}"
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to raw inference CSV")
    parser.add_argument("--output_dir", required=True, help="Directory to save results")
    args = parser.parse_args()

    setup_seed(42)
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} samples from {args.input}")

    bleu_eval = evaluate.load("bleu")
    meteor_eval = evaluate.load("meteor")
    rouge_eval = evaluate.load("rouge")

    # --- Layer 1: Raw ---
    print(f"\n[Layer 1] Raw ({len(df)} samples)...")
    preds_raw = df['Pred_combined_report'].tolist()
    gts_raw = df['GT_combined_report'].tolist()
    scores_l1 = compute_nlg(preds_raw, gts_raw, bleu_eval, meteor_eval, rouge_eval)
    results_l1 = print_and_collect(scores_l1, len(df))
    pd.DataFrame([results_l1]).to_csv(os.path.join(args.output_dir, "layer1_raw_nlg_eval.csv"), index=False)

    # --- Layer 2: No-prefix ---
    print(f"\n[Layer 2] No-prefix ({len(df)} samples)...")
    preds_nopfx = [strip_region_prefix(p) for p in preds_raw]
    gts_nopfx = [strip_region_prefix(g) for g in gts_raw]

    # Save stripped CSV for reference
    df_nopfx = df.copy()
    df_nopfx['GT_combined_report'] = gts_nopfx
    df_nopfx['Pred_combined_report'] = preds_nopfx
    df_nopfx.to_csv(os.path.join(args.output_dir, "predictions_rm_prefix.csv"), index=False)

    scores_l2 = compute_nlg(preds_nopfx, gts_nopfx, bleu_eval, meteor_eval, rouge_eval)
    results_l2 = print_and_collect(scores_l2, len(df))
    pd.DataFrame([results_l2]).to_csv(os.path.join(args.output_dir, "layer2_nopfx_nlg_eval.csv"), index=False)

    print(f"\nSaved results to {args.output_dir}/")


if __name__ == "__main__":
    main()
