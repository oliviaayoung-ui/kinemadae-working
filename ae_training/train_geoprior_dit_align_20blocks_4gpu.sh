#!/bin/bash
# [NEW - oliviaa] dvxjdy2o resume (Option A) — 4-GPU 변형, noise aug 없음
#
# Base: train_geoprior_dit_align_104ch_v2_caption_freeze_bs2_20blocks_8gpu.sh
#       (dvxjdy2o run setup)
#
# 변경점:
#   1. 4-GPU 대응:
#      - NUM_GPUS 8 → 4
#      - grad_accum_steps 1 → 2 (effective batch 16 유지: 2 * 4 * 2)
#   2. Save 더 자주:
#      - save_ckpt_step 1000 → 100 (★ early stop 방지)
#      - eval_steps 1000 → 500
#
# Effective batch = 2 * 4GPU * 2accum = 16  (dvxjdy2o와 동일)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KINEMADAE_ROOT="$(dirname "$SCRIPT_DIR")"   # repo root (parent of ae_training/)
cd "$KINEMADAE_ROOT"

NUM_GPUS=4

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=$NUM_GPUS --standalone ae_training/train_causalvae_geoprior_dit_align.py \
    --exp_name dit_align_20blocks_4gpu_no_noise \
    --pretrained_model_name_or_path checkpoints/Wan2.1_VAE.pth \
    --add_encoder_stages '[{"mode":"downsample3d","num_res_blocks":2,"init":"zero"}]' \
    --add_decoder_before_head_stages '[{"mode":"upsample3d","num_res_blocks":2}]' \
    --z_dim 32 \
    --no_expand_conv2 \
    --unfreeze_decoder \
    --subsample_mode bilinear \
    --video_path panda70m_train.txt \
    --eval_video_path panda70m_eval.txt \
    --num_frames 17 \
    --resolution 256 \
    --batch_size 2 \
    --lr 8e-5 \
    --patchify_lr 1e-4 \
    --epochs 50 \
    --kl_weight 3e-6 \
    --perceptual_weight 3.0 \
    --disc_weight 0.5 \
    --disc_start 9999999 \
    --gan_last_layer decoder_head \
    --save_ckpt_step 100 \
    --eval_steps 500 \
    --log_steps 1 \
    --mix_precision bf16 \
    --ema \
    --ema_decay 0.999 \
    --eval_lpips \
    --find_unused_parameters \
    --dit_ckpt_dir checkpoints/Wan2.1-I2V-14B-480P \
    --align_weight 1.0 \
    --align_loss_type cosine \
    --align_layers all \
    --align_agg sum \
    --dit_timestep_mode random \
    --align_adaptive_weight \
    --adaptive_max_weight 10000 \
    --grad_accum_steps 2 \
    --patchify_init zero \
    --patchify_mask_init copy4_zero4 \
    --normalize_zprior \
    --freeze_patchify_zprior \
    --caption_metadata data/panda70m_metadata_captioned.jsonl \
    --align_num_blocks 20
