# KinemaDAE Multi-GPU Test Bundle

This is a portable subset of the KinemaDAE training stack (Wan2.1 I2V-14B based VAE + DiT).
Purpose: test multi-GPU specific optimizations (T5 FSDP sharding, single-backward adaptive,
DiT FSDP) that cannot be validated on a single GPU.

**Origin**: extracted from `/data/karlo-research_715/workspace/kinemadae/projects/oliviaa/KinemaDAE_0516/`
on 2026-05-19.

---

## What's in this repo

| Path | Purpose |
|---|---|
| `ae_training/train_causalvae_geoprior_dit_align.py` | Main training script (modified with `--use_single_backward_adaptive` + `--t5_fsdp2`) |
| `ae_training/kinemadae_geoprior.py` | VAE model (Geoprior dual-branch). Modified to support z_main split for singlebwd. |
| `ae_training/kinemadae.py` | Base Wan VAE classes |
| `ae_training/perceptual_loss.py` | LPIPS + GAN loss + adaptive weight (current 2-backward path) |
| `ae_training/discriminator.py`, `lpips_local.py`, `taming_download.py` | Loss support |
| `ae_training/ema_model.py`, `ddp_sampler.py`, `video_dataset.py`, `video_utils.py`, `transform.py`, `distrib_utils.py` | Training utilities |
| `ae_training/run_lora_*_test.sh`, `train_geoprior_dit_align_*.sh` | Test shells (1-GPU and 4-GPU) |
| `external/dit_probing/dit_feature_extractor.py` | DiT loader (modified for fresh LoRA injection) |
| `MULTI_GPU_TEST_TODO.md` | Concrete tests to run on this machine |
| `CONVERSATION_RESUME.md` | Context — what was investigated, results so far, open questions |

---

## What's NOT bundled (you must provide locally)

### 1. External library: DiffSynth-Studio
Clone at `external/DiffSynth-Studio/` (or set `KINEMADAE_DIFFSYNTH_PATH` env var):
```bash
git clone https://github.com/modelscope/DiffSynth-Studio external/DiffSynth-Studio
# (Use the version compatible with Wan2.1-I2V-14B-480P)
```

### 2. Checkpoints (~30GB)
```
checkpoints/
├── Wan2.1_VAE.pth                          # base Wan VAE
└── Wan2.1-I2V-14B-480P/                    # Wan I2V DiT bundle
    ├── diffusion_pytorch_model-0000{1..7}-of-00007.safetensors
    ├── Wan2.1_VAE.pth
    ├── models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
    ├── models_t5_umt5-xxl-enc-bf16.pth
    └── google/umt5-xxl/                     # tokenizer
```
Source: HuggingFace `Wan-AI/Wan2.1-I2V-14B-480P`

### 3. Dataset: PANDA-70M
```
panda70m_train.txt                          # newline-separated video paths
panda70m_eval.txt
data/panda70m_metadata_captioned.jsonl       # caption metadata
```

### 4. Trained VAE checkpoint (for resume / DiT training)
The Stage 1.5 VAE training (`kfbozhhx` run) checkpoint at:
```
results/.../decoder_only_freeze88k_continue_4gpu/checkpoint-142000.ckpt
```

---

## Python deps (no requirements.txt yet — install manually)

```
torch>=2.5 cuda-12.4
peft
einops
decord opencv-python pillow
wandb
colorlog tqdm
safetensors
```

---

## Quick start (multi-GPU verification)

After setup, the priority tests are in `MULTI_GPU_TEST_TODO.md`. Roughly:

1. **T5 FSDP2** — add `--t5_fsdp2` to a 4-GPU run, check peak memory drops by ~8GB/rank
2. **Single-backward adaptive** — add `--use_single_backward_adaptive` to a 4-GPU run, verify all ranks compute same coefficient
3. **Combined** — both flags + `--dit_fsdp2`, check no FSDP conflicts

Example (4-GPU, all optimizations):
```bash
bash ae_training/train_geoprior_dit_align_20blocks_4gpu_singlebwd.sh
# (add --t5_fsdp2 to that shell or the 40blocks variant)
```

---

## How the new flags work (summary)

### `--use_single_backward_adaptive`
- Wraps `z_main` in `_AdaptiveWeightingFn` (autograd.Function) inside `GeopriorDiTAlignModel.forward`
- Function returns two pass-through tensors; rec path uses one, align path the other
- During backward, Function captures `||grad_rec||` and `||grad_align||` at z_main,
  scales the align gradient by `alpha * (||grad_rec|| / ||grad_align||)`
- DDP all_reduce inside Function ensures all ranks compute identical coefficient
- **Effect**: replaces 2 explicit `autograd.grad(retain_graph=True)` calls with single `.backward()`.
  Saves ~20-30% step time. Compatible with FSDP.
- **Caveat**: measurement position differs from production (z_main vs encoder.head[-1].weight).
  Output-position ratio averages ~3.8× larger than weight-position. No clamping in current spec.

### `--t5_fsdp2`
- Wraps `pipe.text_encoder` (UMT5-XXL, ~11GB) with `fully_shard`
- Block-level (24 blocks) + outer wrap
- T5 is frozen and forward-only, so sharding result is numerically identical
- **Effect**: T5 memory split across N ranks → ~11/N GB per rank
- Verified on 1-GPU (probe script): `diff norm = 0.0` between sharded and unsharded forward
