#!/bin/bash

# Require a config file name
if [ $# -eq 0 ]
then
    echo "Warning: The configuration file should be specified according to the device being used!"
    exit 1
fi

# Config file name
config_file="$1"

# Current script name
script_name=$(basename "$0" .sh)

# Load the config file
source "../configs/${script_name}/${config_file}.sh"

# Derive nproc_per_node from the number of GPUs listed in cuda_devices
nproc_per_node=$(echo $cuda_devices | tr ',' '\n' | wc -l)

deepspeed_args=""
if [ "$nproc_per_node" -gt 1 ] && [ "${USE_DEEPSPEED:-0}" = "1" ] && python -c "import deepspeed" >/dev/null 2>&1
then
    deepspeed_args="--deepspeed $deepspeed_config"
else
    echo "Running without DeepSpeed (USE_DEEPSPEED=${USE_DEEPSPEED:-0})."
fi

# Resume: prefer checkpoint-<step>, fall back to checkpoint-latest
resume_args=""
latest_checkpoint=$(ls -d "${output_dir}/checkpoint-"* 2>/dev/null | grep -E '/checkpoint-[0-9]+$' | sort -V | tail -1)
if [ -z "$latest_checkpoint" ] && [ -d "${output_dir}/checkpoint-latest" ]; then
    latest_checkpoint="${output_dir}/checkpoint-latest"
fi
if [ -n "$latest_checkpoint" ]; then
    echo "Resuming from checkpoint: $latest_checkpoint"
    resume_args="--resume_from_checkpoint $latest_checkpoint"
fi

# v2 extra args (optional — only passed if defined in config)
extra_args=""
if [ -n "$vit_cache_dir" ]; then extra_args="$extra_args --vit_cache_dir $vit_cache_dir"; fi
if [ -n "$abnormality_label_csv" ]; then extra_args="$extra_args --abnormality_label_csv $abnormality_label_csv"; fi
if [ -n "$ce_aux_num_labels" ]; then extra_args="$extra_args --ce_aux_num_labels $ce_aux_num_labels"; fi
if [ -n "$ce_aux_weight" ]; then extra_args="$extra_args --ce_aux_weight $ce_aux_weight"; fi
if [ -n "$use_mgtdt" ]; then extra_args="$extra_args --use_mgtdt $use_mgtdt"; fi
if [ -n "$deg_mode" ]; then extra_args="$extra_args --deg_mode $deg_mode"; fi
if [ -n "$rta_mode" ]; then extra_args="$extra_args --rta_mode $rta_mode"; fi
# ICF switches (must match inference)
if [ -n "$use_icf" ]; then extra_args="$extra_args --use_icf $use_icf"; fi
if [ -n "$icf_aux_weight" ]; then extra_args="$extra_args --icf_aux_weight $icf_aux_weight"; fi
# ICF: soft-prompt + scheduled sampling + progression conditioning
if [ -n "$icf_n_soft" ]; then extra_args="$extra_args --icf_n_soft $icf_n_soft"; fi
if [ -n "$icf_gamma_init" ]; then extra_args="$extra_args --icf_gamma_init $icf_gamma_init"; fi
if [ -n "$icf_ss_gt_prob" ]; then extra_args="$extra_args --icf_ss_gt_prob $icf_ss_gt_prob"; fi
if [ -n "$use_progression" ]; then extra_args="$extra_args --use_progression $use_progression"; fi
if [ -n "$progression_gamma_init" ]; then extra_args="$extra_args --progression_gamma_init $progression_gamma_init"; fi
if [ -n "$use_visual_progression" ]; then extra_args="$extra_args --use_visual_progression $use_visual_progression"; fi
if [ -n "$visual_progression_gamma_init" ]; then extra_args="$extra_args --visual_progression_gamma_init $visual_progression_gamma_init"; fi

# Log directory
log_dir="../logs"
mkdir -p "$log_dir"
log_file="${log_dir}/train_$(date +%Y%m%d_%H%M%S).log"

echo "Training log: $log_file"

# Launch training with the config parameters
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=21600 TORCH_NCCL_BLOCKING_WAIT=0 NCCL_TIMEOUT=21600 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$cuda_devices torchrun --nproc_per_node=$nproc_per_node --master-port=$master_port  ../src/${script_name}.py \
    --bf16 $bf16 \
    --lang_encoder_path "$lang_encoder_path" \
    --tokenizer_path "$tokenizer_path" \
    --pretrained_visual_encoder "$pretrained_visual_encoder" \
    --pretrained_adapter "$pretrained_adapter" \
    --history_text_model_path "$history_text_model_path" \
    --data_root "$data_folder" \
    --mask_folder "$mask_folder" \
    --report_file "$report_file" \
    --case_file "$case_file" \
    --reports_root "$reports_root" \
    --history_tokenizer_path "$history_tokenizer_path" \
    --monai_cache_dir "$monai_cache_dir" \
    --output_dir "$output_dir" \
    --per_device_train_batch_size $per_device_train_batch_size \
    --num_train_epochs $num_train_epochs \
    --gradient_accumulation_steps $gradient_accumulation_steps \
    --eval_strategy "$eval_strategy" \
    --eval_steps $eval_steps \
    --save_strategy "$save_strategy" \
    --save_steps $save_steps \
    --save_total_limit $save_total_limit \
    --learning_rate $learning_rate \
    --weight_decay $weight_decay \
    --warmup_steps $warmup_steps \
    --lr_scheduler_type "$lr_scheduler_type" \
    --dataloader_num_workers $dataloader_num_workers \
    --run_name "$experiment_name" \
    --logging_steps $logging_steps \
    --report_to "none" \
    --save_safetensors False \
    $resume_args \
    $extra_args \
    $deepspeed_args 2>&1 | tee "$log_file"
