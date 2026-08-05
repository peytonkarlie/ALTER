# ALTER inference configuration — RadGenome-ChestCT validation split
#
# Launch command:
# bash scripts/test_radgenome.sh alter

experiment_name="alter_radgenome"

cuda_devices="0"

# ── Model checkpoints ─────────────────────────────────────────────────────────
lang_encoder_path="/path/to/RadLLaMA-7b"
tokenizer_path="/path/to/RadLLaMA-7b"
pretrained_visual_encoder="/path/to/RadFM_vit3d.pth"
pretrained_adapter="/path/to/RadFM_perceiver_fc.pth"
history_text_model_path="/path/to/RadBERT-RoBERTa-4m"
history_tokenizer_path="/path/to/RadBERT-RoBERTa-4m"

# ── Dataset paths ─────────────────────────────────────────────────────────────
data_folder="/path/to/RadGenome_ChestCT/dataset"
mask_folder="/path/to/RadGenome_ChestCT/dataset/valid_region_mask"
report_file="/path/to/RadGenome_ChestCT/dataset/radgenome_files/validation_region_report.csv"
case_file="/path/to/RadGenome_ChestCT/dataset/radgenome_files/validation_case_disorders.csv"
reports_root="/path/to/CT_RATE/dataset/radiology_text_reports"

# ── Checkpoint to evaluate ────────────────────────────────────────────────────
# Point this to the checkpoint produced by training (e.g. checkpoint-best).
ckpt_path="$(dirname "$0")/../../outputs/$experiment_name/checkpoint-best"

# ── Output ────────────────────────────────────────────────────────────────────
monai_cache_dir="/tmp/alter_cache_valid"
result_path="$(dirname "$0")/../../results/${experiment_name}_predictions.csv"

# ── Module switches (must match the training checkpoint) ─────────────────────
use_mgtdt=True
rta_mode="cross_attn"
deg_mode="explicit_token"
use_icf=True
icf_n_soft=4
use_progression=False
use_visual_progression=True
