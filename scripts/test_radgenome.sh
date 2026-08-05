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

# Module switches: forwarded when set in the config, otherwise the dataclass defaults apply
extra_args=""
if [ -n "$use_mgtdt" ]; then extra_args="$extra_args --use_mgtdt $use_mgtdt"; fi
if [ -n "$rta_mode" ]; then extra_args="$extra_args --rta_mode $rta_mode"; fi
if [ -n "$deg_mode" ]; then extra_args="$extra_args --deg_mode $deg_mode"; fi
# Optional dataset sharding: forwarded when set via env, otherwise a single full pass
if [ -n "$shard_id" ]; then extra_args="$extra_args --shard_id $shard_id"; fi
if [ -n "$num_shards" ]; then extra_args="$extra_args --num_shards $num_shards"; fi
# ICF switches (must match training)
if [ -n "$use_icf" ]; then extra_args="$extra_args --use_icf $use_icf"; fi
if [ -n "$icf_aux_weight" ]; then extra_args="$extra_args --icf_aux_weight $icf_aux_weight"; fi
# ICF: soft-prompt size + visual-diff progression (must match training checkpoint)
if [ -n "$icf_n_soft" ]; then extra_args="$extra_args --icf_n_soft $icf_n_soft"; fi
if [ -n "$icf_gamma_init" ]; then extra_args="$extra_args --icf_gamma_init $icf_gamma_init"; fi
if [ -n "$use_progression" ]; then extra_args="$extra_args --use_progression $use_progression"; fi
if [ -n "$progression_gamma_init" ]; then extra_args="$extra_args --progression_gamma_init $progression_gamma_init"; fi
if [ -n "$use_visual_progression" ]; then extra_args="$extra_args --use_visual_progression $use_visual_progression"; fi
if [ -n "$visual_progression_gamma_init" ]; then extra_args="$extra_args --visual_progression_gamma_init $visual_progression_gamma_init"; fi

# Run the Python entry point with the configured paths
CUDA_VISIBLE_DEVICES=$cuda_devices python ../src/${script_name}.py $extra_args \
    --lang_encoder_path "$lang_encoder_path" \
    --tokenizer_path "$tokenizer_path" \
    --pretrained_visual_encoder "$pretrained_visual_encoder" \
    --pretrained_adapter "$pretrained_adapter" \
    --history_text_model_path "$history_text_model_path" \
    --ckpt_path "$ckpt_path" \
    --data_root "$data_folder" \
    --mask_folder "$mask_folder" \
    --report_file "$report_file" \
    --case_file "$case_file" \
    --reports_root "$reports_root" \
    --history_tokenizer_path "$history_tokenizer_path" \
    --monai_cache_dir "$monai_cache_dir" \
    --result_path "$result_path"
