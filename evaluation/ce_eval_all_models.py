"""CE (clinical efficacy) scoring helpers.

Follows the Reg2RG ce_evaluation.py procedure:
1. Load RadBertClassifier (RadBERT + an 18-class classification head).
2. Infer the 18 multi-label categories for both the reference and the generated report.
3. Compare the two label sets to obtain weighted precision / recall / F1.

Used by ce_eval_single.py.
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, SequentialSampler
from sklearn.metrics import multilabel_confusion_matrix, classification_report

# Add ce_evaluator path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'ce_evaluator_ct2rep'))
from classifier import RadBertClassifier
from dataset import CTDataset
from model_trainer import ModelTrainer
from torch.optim import AdamW
from scipy.special import expit


MODEL_PATH = os.environ.get('RADBERT_CLASSIFIER_PATH', '/path/to/RadBertClassifier.pth')  # set RADBERT_CLASSIFIER_PATH env var
GPU_ID = 3

LABEL_COLS = [
    'Medical material', 'Arterial wall calcification', 'Cardiomegaly',
    'Pericardial effusion', 'Coronary artery wall calcification', 'Hiatal hernia',
    'Lymphadenopathy', 'Emphysema', 'Atelectasis', 'Lung nodule',
    'Lung opacity', 'Pulmonary fibrotic sequela', 'Pleural effusion',
    'Mosaic attenuation pattern', 'Peribronchial thickening', 'Consolidation',
    'Bronchiectasis', 'Interlobular septal thickening',
]
NUM_LABELS = len(LABEL_COLS)


def strip_region_prefix(text):
    text = re.sub(r"The region \d+ is [^:]+: ", "", str(text))
    return re.sub(r'\s+', ' ', text).strip()


def infer_labels(model, df, report_column, device):
    """Run RadBertClassifier inference on a report column, return (N, 18) binary labels."""
    test_data = CTDataset(df, NUM_LABELS, LABEL_COLS, report_column, max_length=512, infer=True)
    test_sampler = SequentialSampler(test_data)
    test_dataloader = DataLoader(test_data, sampler=test_sampler, batch_size=2,
                                 num_workers=4, pin_memory=True)

    model.eval()
    pred_logits = np.zeros(NUM_LABELS).reshape(1, NUM_LABELS)
    with torch.no_grad():
        for input_ids, attention_mask in test_dataloader:
            input_ids = torch.squeeze(input_ids).to(device)
            attention_mask = torch.squeeze(attention_mask).to(device)
            logits = model(input_ids, attention_mask)
            pred_logits = np.concatenate((pred_logits, logits.detach().cpu().numpy()), axis=0)

    pred_logits = pred_logits[1:]
    pred_labels = expit(pred_logits)
    pred_labels[pred_labels >= 0.5] = 1
    pred_labels[pred_labels < 0.5] = 0
    return pred_labels


def compute_ce_metrics(gt_labels, pred_labels):
    """Compute weighted CE-P/R/F1, exactly as Reg2RG ce_evaluation.py."""
    cm = multilabel_confusion_matrix(gt_labels, pred_labels)
    precision_list, recall_list, f1_list, support_list = [], [], [], []

    for matrix in cm:
        TN, FP, FN, TP = matrix.ravel()
        precision = TP / (TP + FP) if (TP + FP) != 0 else 0
        recall = TP / (TP + FN) if (TP + FN) != 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
        support = TP + FN
        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)
        support_list.append(support)

    total_support = np.sum(support_list)
    w_precision = np.sum([p * s for p, s in zip(precision_list, support_list)]) / total_support
    w_recall = np.sum([r * s for r, s in zip(recall_list, support_list)]) / total_support
    w_f1 = np.sum([f * s for f, s in zip(f1_list, support_list)]) / total_support

    return w_precision, w_recall, w_f1


def eval_model_ce(model_name, csv_path, model, device, save_dir):
    """Run CE evaluation for one model."""
    print(f"\n{'='*60}", flush=True)
    print(f"  CE Evaluation: {model_name}", flush=True)
    print(f"{'='*60}", flush=True)

    df = pd.read_csv(csv_path)
    # Strip region prefixes (same as Reg2RG flow)
    df['GT_combined_report'] = df['GT_combined_report'].apply(strip_region_prefix)
    df['Pred_combined_report'] = df['Pred_combined_report'].apply(strip_region_prefix)
    print(f"  Samples: {len(df)}", flush=True)

    print(f"  Inferring GT labels...", flush=True)
    gt_labels = infer_labels(model, df, 'GT_combined_report', device)
    print(f"  Inferring Pred labels...", flush=True)
    pred_labels = infer_labels(model, df, 'Pred_combined_report', device)

    w_p, w_r, w_f1 = compute_ce_metrics(gt_labels, pred_labels)
    print(f"  CE-Precision: {w_p:.4f}", flush=True)
    print(f"  CE-Recall:    {w_r:.4f}", flush=True)
    print(f"  CE-F1:        {w_f1:.4f}", flush=True)

    # Save detailed metrics (same format as Reg2RG)
    cm = multilabel_confusion_matrix(gt_labels, pred_labels)
    p_list, r_list, f1_list, s_list = [], [], [], []
    for matrix in cm:
        TN, FP, FN, TP = matrix.ravel()
        p = TP / (TP + FP) if (TP + FP) != 0 else 0
        r = TP / (TP + FN) if (TP + FN) != 0 else 0
        f = 2 * (p * r) / (p + r) if (p + r) != 0 else 0
        p_list.append(p); r_list.append(r); f1_list.append(f); s_list.append(TP + FN)

    metrics_df = pd.DataFrame({
        'Label': LABEL_COLS, 'Precision': p_list, 'Recall': r_list,
        'F1 Score': f1_list, 'Support': s_list,
    })
    total_s = np.sum(s_list)
    metrics_df.loc[len(metrics_df)] = ['Weighted Average', w_p, w_r, w_f1, total_s]

    os.makedirs(save_dir, exist_ok=True)
    metrics_df.to_csv(os.path.join(save_dir, f'ce_metrics_{model_name.lower()}.csv'), index=False)

    return {"Model": model_name, "CE-Precision": f"{w_p:.4f}", "CE-Recall": f"{w_r:.4f}", "CE-F1": f"{w_f1:.4f}"}

