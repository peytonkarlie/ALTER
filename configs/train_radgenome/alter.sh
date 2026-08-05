# ALTER training configuration — RadGenome-ChestCT
# Three modules: GPI (Global Prior Integration), RPD (Regional Proxy Differencing),
# ICF (Interval Change Fusion / visual-progression variant)
#
# Launch command:
# ALTER_FORCE_VIT_TRAIN=1 bash scripts/train_radgenome.sh alter

experiment_name="alter_radgenome"
bf16=True

cuda_devices="0,1,2,3"       # adjust to available GPU indices
master_port=25391

# ── Model checkpoints ─────────────────────────────────────────────────────────
# Download these weights from the respective sources (see README.md).
lang_encoder_path="/path/to/RadLLaMA-7b"
tokenizer_path="/path/to/RadLLaMA-7b"
pretrained_visual_encoder="/path/to/RadFM_vit3d.pth"
pretrained_adapter="/path/to/RadFM_perceiver_fc.pth"
history_text_model_path="/path/to/RadBERT-RoBERTa-4m"
history_tokenizer_path="/path/to/RadBERT-RoBERTa-4m"

# ── Dataset paths ─────────────────────────────────────────────────────────────
# RadGenome-ChestCT (derived from CT-RATE, PhysioNet DUA required).
data_folder="/path/to/RadGenome_ChestCT/dataset"
mask_folder="/path/to/RadGenome_ChestCT/dataset/train_region_mask"
report_file="/path/to/RadGenome_ChestCT/dataset/radgenome_files/train_region_report.csv"
case_file="/path/to/RadGenome_ChestCT/dataset/radgenome_files/train_case_disorders.csv"
reports_root="/path/to/CT_RATE/dataset/radiology_text_reports"

# ICF abnormality pseudo-labels (from CT-RATE multi-label predictions).
abnormality_label_csv="/path/to/CT_RATE/dataset/multi_abnormality_labels/train_predicted_labels.csv"

# ── Output / cache paths ──────────────────────────────────────────────────────
monai_cache_dir="/tmp/alter_cache_train"
output_dir="$(dirname "$0")/../../outputs/$experiment_name"
deepspeed_config="$(dirname "$0")/../../ds_configs/stage2.json"

# ── GPI + RPD modules (always enabled) ───────────────────────────────────────

# ── ICF module (Interval Change Fusion) ────────────────────────────────
use_icf=True
icf_aux_weight=0.1
icf_n_soft=4
icf_gamma_init=0.02          # ReZero gate init; must be > 0 to activate soft-prompt
icf_ss_gt_prob=1.0           # teacher-forcing probability during training

# Visual-progression path of ICF (learns from RDE delta features, no label noise)
use_progression=False
progression_gamma_init=0.0
use_visual_progression=True
visual_progression_gamma_init=0.01

# Disable CE auxiliary head (mutually exclusive with ICF)



# ── Optimisation ──────────────────────────────────────────────────────────────
learning_rate=5e-5
per_device_train_batch_size=1
num_train_epochs=10
# effective_batch = per_device_batch * n_gpus * gradient_accumulation_steps = 12
# Adjust gradient_accumulation_steps inversely with n_gpus to keep effective_batch=12.
gradient_accumulation_steps=3   # for 4 GPUs; use 12 for 1 GPU, 6 for 2 GPUs
eval_strategy="no"
eval_steps=1000
save_strategy="steps"
save_steps=1000
save_total_limit=20
weight_decay=0.0
warmup_steps=100
lr_scheduler_type="constant_with_warmup"
dataloader_num_workers=6
logging_steps=1
report_to=none
