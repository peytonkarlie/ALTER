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
    history_text_trainable: bool = field(default=False)
    feature_cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Optional pre-extracted frozen ViT feature cache directory."},
    )
    ckpt_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the ALTER model checkpoint (model.safetensors or pytorch_model.bin)."},
    )
    # ── RPD module flags (must match training checkpoint) ─────────────────────
    use_mgtdt: bool = field(
        default=True,
        metadata={"help": "Enable RPD explicit delta-token (region_num=34). Must match training checkpoint."},
    )
    rta_mode: str = field(
        default="cross_attn",
        metadata={"help": "RPD proxy mode. Must match training checkpoint. Default: 'cross_attn'."},
    )
    deg_mode: str = field(
        default="explicit_token",
        metadata={"help": "RPD delta-token mode. Must match training checkpoint. Default: 'explicit_token'."},
    )
    # ── ICF module flags (must match training checkpoint) ─────────────────────
    use_icf: bool = field(
        default=True,
        metadata={"help": "Enable ICF soft-prompt injection. Must match training checkpoint."},
    )
    icf_n_soft: int = field(
        default=4,
        metadata={"help": "Number of ICF soft-prompt tokens. Must match training checkpoint."},
    )
    icf_gamma_init: float = field(
        default=0.0,
        metadata={"help": "ReZero gate init; overwritten by loaded checkpoint value."},
    )
    use_progression: bool = field(
        default=True,
        metadata={"help": "Enable label-derived progression in ICF. Must match training checkpoint."},
    )
    progression_gamma_init: float = field(
        default=0.0,
        metadata={"help": "ReZero gate init for label-progression; overwritten by checkpoint."},
    )
    use_visual_progression: bool = field(
        default=True,
        metadata={"help": "Enable visual-diff progression in ICF (VDP). Must match training checkpoint."},
    )
    visual_progression_gamma_init: float = field(
        default=0.0,
        metadata={"help": "ReZero gate init for visual-diff progression; overwritten by checkpoint."},
    )
    # ── ICF inference mode ────────────────────────────────────────────────────



@dataclass
class DataArguments:
    # ── Dataset paths ─────────────────────────────────────────────────────────
    data_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory of the RadGenome-ChestCT dataset."},
    )
    mask_folder: Optional[str] = field(
        default=None,
        metadata={"help": "Directory containing per-study region mask .npy files (validation split)."},
    )
    report_file: Optional[str] = field(
        default=None,
        metadata={"help": "Path to validation_region_report.csv."},
    )
    case_file: Optional[str] = field(
        default=None,
        metadata={"help": "Path to validation_case_disorders.csv."},
    )
    reports_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory containing CT-RATE radiology text reports."},
    )
    history_tokenizer_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to RadBERT-RoBERTa-4m tokenizer."},
    )
    monai_cache_dir: Optional[str] = field(default="/tmp/alter_cache_valid")
    result_path: Optional[str] = field(
        default="./results/alter_radgenome_predictions.csv",
        metadata={"help": "Output CSV path for generated reports."},
    )
    shard_id: int = field(default=0, metadata={"help": "Shard index (0-based) for parallel inference."})
    num_shards: int = field(default=1, metadata={"help": "Total number of shards for parallel inference."})

