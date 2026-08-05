from dataclasses import dataclass, field
from typing import Optional

import transformers


@dataclass
class ModelArguments:
    # ── Language model ────────────────────────────────────────────────────────
    lang_encoder_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to RadLLaMA-7b (or compatible LLaMA-based) model directory."},
    )
    tokenizer_path: str = field(
        default=None,
        metadata={"help": "Path to the tokenizer. Usually same as lang_encoder_path."},
    )
    # ── Vision backbone ───────────────────────────────────────────────────────
    pretrained_visual_encoder: Optional[str] = field(
        default=None,
        metadata={"help": "Path to RadFM ViT-3D pretrained weights (.pth)."},
    )
    pretrained_adapter: Optional[str] = field(
        default=None,
        metadata={"help": "Path to RadFM Perceiver resampler pretrained weights (.pth)."},
    )
    # ── Prior-report text encoder (frozen RadBERT) ────────────────────────────
    history_text_model_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to RadBERT-RoBERTa-4m model directory (frozen encoder)."},
    )
    history_text_trainable: bool = field(
        default=False,
        metadata={"help": "Whether to fine-tune the history text encoder. Default: frozen."},
    )
    # ── ViT feature cache ─────────────────────────────────────────────────────
    feature_cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Optional pre-extracted frozen ViT feature cache directory."},
    )
    # ── RPD module (Regional Proxy Differencing) ──────────────────────────────
    use_mgtdt: bool = field(
        default=True,
        metadata={"help": "Enable RPD explicit delta-token per region (region_num=34). Keep True for ALTER."},
    )
    rta_mode: str = field(
        default="cross_attn",
        metadata={"help": "RPD proxy mode. 'cross_attn' is the published ALTER configuration."},
    )
    deg_mode: str = field(
        default="explicit_token",
        metadata={"help": "RPD delta-token mode. 'explicit_token' is the published ALTER configuration."},
    )
    # ── ICF module (Interval Change Fusion) ───────────────────────────────────
    use_icf: bool = field(
        default=True,
        metadata={"help": "Enable ICF soft-prompt injection. Keep True for ALTER."},
    )
    icf_aux_weight: float = field(
        default=0.1,
        metadata={"help": "Weight on ICF auxiliary status-prediction BCE loss during training."},
    )
    icf_n_soft: int = field(
        default=4,
        metadata={"help": "Number of ICF soft-prompt tokens. Must match training checkpoint."},
    )
    icf_gamma_init: float = field(
        default=0.0,
        metadata={"help": "ReZero gate init for ICF status soft-prompt (>0 activates injection)."},
    )
    icf_ss_gt_prob: float = field(
        default=1.0,
        metadata={"help": "Teacher-forcing probability for ICF during training (1.0 = full GT)."},
    )
    # Visual-progression path of ICF
    use_progression: bool = field(
        default=True,
        metadata={"help": "Enable label-derived progression conditioning in ICF."},
    )
    progression_gamma_init: float = field(
        default=0.0,
        metadata={"help": "ReZero gate init for label-progression soft-prompt."},
    )
    use_visual_progression: bool = field(
        default=True,
        metadata={"help": "Enable visual-diff progression in ICF (reads RPD delta features; preferred over label path)."},
    )
    visual_progression_gamma_init: float = field(
        default=0.0,
        metadata={"help": "ReZero gate init for visual-diff progression (>0 activates)."},
    )
    # ── CE auxiliary head (optional, disabled by default) ─────────────────────
    ce_aux_num_labels: int = field(
        default=0,
        metadata={"help": "Number of classes for optional CE auxiliary head (0 = disabled)."},
    )
    ce_aux_weight: float = field(
        default=0.1,
        metadata={"help": "Weight on optional CE auxiliary BCE loss."},
    )


@dataclass
class DataArguments:
    # ── Dataset root paths ────────────────────────────────────────────────────
    data_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory of the RadGenome-ChestCT dataset."},
    )
    mask_folder: Optional[str] = field(
        default=None,
        metadata={"help": "Directory containing per-study region mask .npy files (train split)."},
    )
    report_file: Optional[str] = field(
        default=None,
        metadata={"help": "Path to train_region_report.csv."},
    )
    case_file: Optional[str] = field(
        default=None,
        metadata={"help": "Path to train_case_disorders.csv."},
    )
    reports_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory containing CT-RATE radiology text reports."},
    )
    history_tokenizer_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to RadBERT-RoBERTa-4m tokenizer. Usually same as history_text_model_path."},
    )
    monai_cache_dir: Optional[str] = field(
        default="/tmp/alter_cache_train",
        metadata={"help": "MONAI persistent cache directory for preprocessed tensors."},
    )
    # ── Pre-extracted frozen ViT feature cache ─────────────────────────────────
    vit_cache_dir: Optional[str] = field(default=None)
    # ── CT-RATE multi-abnormality labels (for ICF auxiliary supervision) ───────
    abnormality_label_csv: Optional[str] = field(
        default=None,
        metadata={"help": "Path to multi-abnormality labels CSV (train_predicted_labels.csv from CT-RATE)."},
    )
    # ── ICF: emit abnormality status text for prompt injection ─────────────────
    use_icf: bool = field(
        default=True,
        metadata={"help": "Emit ICF status text for teacher-forcing prompt injection."},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    output_dir: Optional[str] = field(
        default="./outputs/alter_radgenome",
        metadata={"help": "Directory for checkpoints and logs."},
    )
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    pin_memory: bool = field(default=True)
    eval_steps: int = field(default=500)
    save_safetensors: bool = field(default=False)
