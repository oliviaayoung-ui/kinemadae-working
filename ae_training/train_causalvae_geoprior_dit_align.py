# [NEW - oliviaa/dit_align] Geoprior VAE + DiT intermediate feature alignment training.
#
# 기존 geoprior VAE 학습에 DiT feature alignment loss 추가.
# Teacher: pretrained Wan VAE → pretrained DiT (all frozen)
# Student: geoprior z_cat (48ch) → expanded patchify → same DiT blocks (grad checkpoint)
# Alignment: per-layer feature MSE/cosine after parameter-free upsample.
#
# 가져온 것:
#   [COPIED] train_causalvae.py — 전체 training infrastructure
#   [COPIED] train_causalvae_geoprior.py — geoprior args pre-parse + _video_vae patch
#   [COPIED] dit_feature_extractor.py — load_pipeline, prepare_y, prepare_clip_feature, prepare_null_context
#   [COPIED] WanModel.forward() 구조 — blocks 순회 + gradient_checkpoint_forward
#
# 새로 작성한 것:
#   [NEW] GeopriorDiTAlignModel — forward에서 z_cat 노출하는 wrapper
#   [NEW] compute_alignment_loss — per-layer feature alignment (MSE/cosine)
#   [NEW] create_student_patchify — DiT patchify 확장 (36ch→104ch)
#   [NEW] dit_forward_with_features — blocks 순회하면서 features 수집

# ─── Geoprior pre-parse ──────────────────────────────────────
# [COPIED from train_causalvae_geoprior.py:1-55]
# geoprior 전용 args를 먼저 파싱 후 sys.argv에서 제거.
# _video_vae → _video_vae_geoprior로 패치.
import argparse
import sys
from functools import partial
import json as _json

import kinemadae_geoprior as kinemadae

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--subsample_mode', default='avg_pool',
                     choices=['avg_pool', 'stride', 'bilinear'])
_parser.add_argument('--no_dual_branch', action='store_true')
_parser.add_argument('--prior_z_dim', type=int, default=16)
_parser.add_argument('--add_decoder_tail_stages', type=str, default=None)
_parser.add_argument('--add_decoder_before_head_stages', type=str, default=None)
_parser.add_argument('--decoder_conv1_zmain_init', type=str, default='zero',
                     choices=['zero', 'pretrained'])
_parser.add_argument('--no_expand_conv2', action='store_true')
_parser.add_argument('--expand_encoder_head', action='store_true')
_known, _remaining = _parser.parse_known_args()
sys.argv = [sys.argv[0]] + _remaining

dual_branch = not _known.no_dual_branch
_tail_stages = _json.loads(_known.add_decoder_tail_stages) if _known.add_decoder_tail_stages else None
_before_head_stages = _json.loads(_known.add_decoder_before_head_stages) if _known.add_decoder_before_head_stages else None
kinemadae._video_vae = partial(
    kinemadae._video_vae_geoprior,
    dual_branch=dual_branch,
    subsample_mode=_known.subsample_mode,
    prior_z_dim=_known.prior_z_dim,
    add_decoder_tail_stages=_tail_stages,
    add_decoder_before_head_stages=_before_head_stages,
    decoder_conv1_zmain_init=_known.decoder_conv1_zmain_init,
    expand_conv2=not _known.no_expand_conv2,
    expand_encoder_head=_known.expand_encoder_head,
)
sys.modules['kinemadae'] = kinemadae

# ─── Imports ─────────────────────────────────────────────────
import os
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
try:
    from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy
    HAS_FSDP2 = True
except ImportError:
    HAS_FSDP2 = False


class CPUOffloadBlock(torch.autograd.Function):
    """Block을 CPU에 두고, forward/backward 시에만 GPU로 올리는 autograd function.
    Gradient checkpointing과 동일하게 forward 시 activation 저장하지 않고 backward 시 recompute."""

    @staticmethod
    def forward(ctx, x, block, device, context, t_mod, freqs):
        ctx.block = block
        ctx.device = device
        ctx.save_for_backward(x.detach(), context.detach(), t_mod.detach(), freqs.detach())
        block.to(device)
        with torch.no_grad():
            output = block(x, context, t_mod, freqs)
        block.to('cpu')
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, context, t_mod, freqs = ctx.saved_tensors
        block = ctx.block
        block.to(ctx.device)
        x = x.detach().requires_grad_(True)
        with torch.enable_grad():
            output = block(x, context, t_mod, freqs)
        torch.autograd.backward(output, grad_output)
        block.to('cpu')
        return x.grad, None, None, None, None, None


class _AdaptiveWeightingFn(torch.autograd.Function):
    """[NEW - oliviaa/dit_align] Single-backward adaptive weighting.
    forward(x, y) → (x, y) — pass-through, but creates separate autograd nodes.
    backward(grad_x, grad_y) → scales grad_y by alpha * ||grad_x|| / ||grad_y||
    Usage: z_rec, z_align = _AdaptiveWeightingFn.apply(z, z, align_weight, eps)
           rec_loss uses z_rec, align_loss uses z_align.
    backward 1번으로 끝남 (retain_graph 불필요).
    측정 위치 = output (Function 삽입 지점). w_at_weight 와는 일반적으로 다름.
    """
    @staticmethod
    def forward(ctx, x, y, alpha, eps):
        ctx.alpha = alpha
        ctx.eps = eps
        return x, y

    @staticmethod
    def backward(ctx, grad_x, grad_y):
        if grad_x is None or grad_y is None:
            return grad_x, grad_y, None, None
        work_dtype = torch.promote_types(grad_y.dtype, torch.float32)
        nx_sq = grad_x.detach().to(work_dtype).pow(2).sum()
        ny_sq = grad_y.detach().to(work_dtype).pow(2).sum()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(nx_sq, op=dist.ReduceOp.SUM)
            dist.all_reduce(ny_sq, op=dist.ReduceOp.SUM)
        alpha = ctx.alpha
        if torch.is_tensor(alpha):
            alpha = alpha.detach().to(nx_sq.dtype)
        ratio = (nx_sq / ny_sq.clamp_min(ctx.eps)).sqrt()
        c = (alpha * ratio).to(grad_y.dtype)
        # adaptive weight 진단용 wandb 로깅 (rank 0 + 일부 step 만)
        _AdaptiveWeightingFn._last_ratio = ratio.detach()
        _AdaptiveWeightingFn._last_c = c.detach()
        return grad_x, c * grad_y, None, None

_AdaptiveWeightingFn._last_ratio = None
_AdaptiveWeightingFn._last_c = None


from torch.utils.data import DataLoader, DistributedSampler, Subset
from PIL import Image
import logging
from colorlog import ColoredFormatter
import tqdm
from itertools import chain
import wandb
import random

_extra_wandb_config: dict = vars(_known)
import numpy as np
from pathlib import Path
from einops import rearrange
import time

try:
    import lpips
except:
    raise Exception("Need lpips to valid.")

# [COPIED from train_causalvae.py] Local imports
from kinemadae import WanVAE_, _video_vae
from perceptual_loss import LPIPSWithDiscriminator3D
from ema_model import EMA
from ddp_sampler import CustomDistributedSampler
from video_dataset import TrainVideoDataset, ValidVideoDataset
from video_utils import tensor_to_video
from distrib_utils import DiagonalGaussianDistribution

# [Modified - oliviaa] External library paths
#   Default: <repo_root>/external/DiffSynth-Studio  and  <repo_root>/external/dit_probing
#   Override via env var: KINEMADAE_DIFFSYNTH_PATH, KINEMADAE_PROBING_PATH
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DIFFSYNTH = os.environ.get(
    "KINEMADAE_DIFFSYNTH_PATH",
    os.path.join(_REPO_ROOT, "external", "DiffSynth-Studio"),
)
if _DIFFSYNTH not in sys.path:
    sys.path.insert(0, _DIFFSYNTH)
_PROBING = os.environ.get(
    "KINEMADAE_PROBING_PATH",
    os.path.join(_REPO_ROOT, "external", "dit_probing"),
)
if _PROBING not in sys.path:
    sys.path.insert(0, _PROBING)

# [COPIED from dit_feature_extractor.py] DiT pipeline + I2V conditioning
from dit_feature_extractor import (
    load_pipeline, prepare_y, prepare_clip_feature, prepare_null_context,
)
from diffsynth.diffusion.flow_match import FlowMatchScheduler
from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d, gradient_checkpoint_forward


# ─── NEW: DiT alignment 전용 클래스/함수 ─────────────────────

class GeopriorDiTAlignModel(nn.Module):
    """[NEW - oliviaa/dit_align] Geoprior VAE wrapper.
    kinemadae_geoprior.py forward() 가 z_cat 을 반환하지 않아서 wrapper 필요.
    encode → reparameterize → _encode_prior → cat → decode 를 직접 호출하여 z_cat 노출.
    student_patchify 는 DDP 밖에서 별도 관리 (forward 밖에서 사용되므로 DDP 충돌 방지).
    """
    # pretrained Wan2.1 VAE z_prior 통계 (frozen prior encoder 출력용)
    _prior_mean = torch.tensor([-0.7571, -0.7089, -0.9113,  0.1075, -0.1745,  0.9653, -0.1517,  1.5508,
                                 0.4134, -0.0715,  0.5517, -0.3632, -0.1922, -0.9497,  0.2503, -0.2921])
    _prior_inv_std = torch.tensor([1.0/2.8184, 1.0/1.4541, 1.0/2.3275, 1.0/2.6558, 1.0/1.2196, 1.0/1.7708,
                                    1.0/2.6052, 1.0/2.0743, 1.0/3.2687, 1.0/2.1526, 1.0/2.8652, 1.0/1.5579,
                                    1.0/1.6382, 1.0/1.1253, 1.0/2.8251, 1.0/1.9160])

    def __init__(self, vae, normalize_zprior=False, zmain_stats=None,
                 decoder_noise_tau_main=0.0, decoder_noise_tau_prior=0.0,
                 decoder_noise_random_mode=True,
                 decoder_noise_warmup_steps=0,
                 decoder_noise_warmup_power=1.0,
                 use_single_backward_adaptive=False,
                 single_backward_alpha=1.0,
                 single_backward_eps=1e-6):
        super().__init__()
        self.vae = vae
        self.normalize_zprior = normalize_zprior
        # [NEW - oliviaa] Single-backward adaptive weighting (_AdaptiveWeightingFn)
        # True → z_main 을 forward 에서 split, output-position ratio 로 1-backward adaptive
        # False (default) → 기존 동작 (외부에서 2-backward 로 compute_adaptive_weight)
        self.use_single_backward_adaptive = use_single_backward_adaptive
        self.single_backward_alpha = single_backward_alpha
        self.single_backward_eps = single_backward_eps
        if normalize_zprior:
            self.register_buffer('prior_mean', self._prior_mean.clone())
            self.register_buffer('prior_inv_std', self._prior_inv_std.clone())
        # [NEW - oliviaa] 변종 B: z_main도 precomputed stats로 정규화 후 alignment에 흘림.
        # 정규화된 z_main을 student_patchify에 입력 → patchify가 normed 분포에 calibrate
        # → Stage 2에서 같은 정규화 적용 시 patchify 직접 reuse 가능 (수학 변환 불필요).
        self.normalize_zmain = zmain_stats is not None
        if self.normalize_zmain:
            zm_mean = torch.tensor(zmain_stats['mean'], dtype=torch.float32)
            zm_std  = torch.tensor(zmain_stats['std'],  dtype=torch.float32)
            self.register_buffer('zmain_mean', zm_mean)
            self.register_buffer('zmain_inv_std', 1.0 / zm_std)
        # [NEW - oliviaa] RAE-style decoder noise augmentation
        # Per-sample random sigma in [0, tau], applied in normalized z space.
        # See: RAE paper (Diffusion Transformers with Representation Autoencoders).
        # Random mode per-sample: 0=main_only, 1=prior_only, 2=both
        # Curriculum: linearly ramp tau from 0 to final value over warmup_steps
        # (to avoid cold-start shock when resuming from clean-trained decoder).
        self.decoder_noise_tau_main = decoder_noise_tau_main
        self.decoder_noise_tau_prior = decoder_noise_tau_prior
        self.decoder_noise_random_mode = decoder_noise_random_mode
        self.decoder_noise_warmup_steps = decoder_noise_warmup_steps
        # power > 1: slow start, fast end (quadratic/cubic)
        # power = 1: linear
        # power < 1: fast start, slow end
        self.decoder_noise_warmup_power = decoder_noise_warmup_power
        # Counter for curriculum (per training forward call; auto-increments in self.training mode)
        self.register_buffer('_decoder_noise_step', torch.tensor(0, dtype=torch.long))

    def _norm_zprior(self, z_prior):
        if self.normalize_zprior:
            return (z_prior - self.prior_mean.view(1, -1, 1, 1, 1).to(z_prior)) * self.prior_inv_std.view(1, -1, 1, 1, 1).to(z_prior)
        return z_prior

    def _denorm_zprior(self, z_prior):
        if self.normalize_zprior:
            return z_prior / self.prior_inv_std.view(1, -1, 1, 1, 1).to(z_prior) + self.prior_mean.view(1, -1, 1, 1, 1).to(z_prior)
        return z_prior

    # [NEW - oliviaa] z_main normalize/denormalize (변종 B)
    def _norm_zmain(self, z_main):
        if self.normalize_zmain:
            return (z_main - self.zmain_mean.view(1, -1, 1, 1, 1).to(z_main)) * self.zmain_inv_std.view(1, -1, 1, 1, 1).to(z_main)
        return z_main

    def _denorm_zmain(self, z_main):
        if self.normalize_zmain:
            return z_main / self.zmain_inv_std.view(1, -1, 1, 1, 1).to(z_main) + self.zmain_mean.view(1, -1, 1, 1, 1).to(z_main)
        return z_main

    def forward(self, x):
        mu, log_var = self.vae.encode(x, scale=None)
        z_main = self.vae.reparameterize(mu, log_var)
        with torch.no_grad():
            z_prior = self.vae._encode_prior(x)
            z_prior = self._norm_zprior(z_prior)
        # [NEW - oliviaa] Single-backward adaptive: z_main 을 두 autograd 노드로 split.
        # rec 경로는 z_main_rec, align 경로는 z_main_align_src 사용.
        # backward 시 Function 이 둘의 grad ratio 로 align 쪽 scaling.
        if self.use_single_backward_adaptive:
            z_main_rec, z_main_align_src = _AdaptiveWeightingFn.apply(
                z_main, z_main, self.single_backward_alpha, self.single_backward_eps)
        else:
            z_main_rec = z_main
            z_main_align_src = z_main
        # [NEW - oliviaa] alignment 경로: z_main을 정규화 (변종 B)
        # decode 경로는 여전히 raw z_main 사용 (VAE 사전학습 호환)
        z_main_align = self._norm_zmain(z_main_align_src)
        z_cat = torch.cat([z_main_align, z_prior], dim=1)

        # [NEW - oliviaa] RAE-style decoder noise augmentation
        # Per-sample uniform sigma ∈ [0, tau_eff], applied in NORMALIZED space.
        # tau_eff = tau * warmup_factor (curriculum: linear ramp 0 → tau over warmup_steps).
        # Random mode per-sample: 0=main_only, 1=prior_only, 2=both
        if self.training and (self.decoder_noise_tau_main > 0 or self.decoder_noise_tau_prior > 0):
            B = z_main_align.shape[0]
            device = z_main_align.device
            dtype = z_main_align.dtype

            # Curriculum warmup factor (power schedule: (t/T)^power)
            # power=1: linear, power=2: quadratic (slow start, fast end)
            if self.decoder_noise_warmup_steps > 0:
                cur = int(self._decoder_noise_step.item())
                progress = min(cur / float(self.decoder_noise_warmup_steps), 1.0)
                warmup_factor = progress ** self.decoder_noise_warmup_power
            else:
                warmup_factor = 1.0
            tau_main_eff = self.decoder_noise_tau_main * warmup_factor
            tau_prior_eff = self.decoder_noise_tau_prior * warmup_factor

            # Increment counter (only in training)
            self._decoder_noise_step += 1

            if self.decoder_noise_random_mode:
                # Per-sample random mode (1/4 each):
                #   0: clean (★no noise either, preserves clean recon ability★)
                #   1: main_only (z_main noise, z_prior clean)
                #   2: prior_only (z_prior noise, z_main clean)
                #   3: both noisy
                mode = torch.randint(0, 4, (B,), device=device)
                apply_main = ((mode == 1) | (mode == 3)).view(B, 1, 1, 1, 1).to(dtype)
                apply_prior = ((mode == 2) | (mode == 3)).view(B, 1, 1, 1, 1).to(dtype)
            else:
                apply_main = torch.ones((B, 1, 1, 1, 1), device=device, dtype=dtype)
                apply_prior = torch.ones((B, 1, 1, 1, 1), device=device, dtype=dtype)

            # z_main
            if tau_main_eff > 0 and self.normalize_zmain:
                # decoder 경로용 normalized z_main 별도 계산 (rec 그래프 분리)
                z_main_align_for_dec = self._norm_zmain(z_main_rec)
                sigma_m = tau_main_eff * torch.rand(
                    (B, 1, 1, 1, 1), device=device, dtype=dtype) * apply_main
                z_main_align_noisy = z_main_align_for_dec + sigma_m * torch.randn_like(z_main_align_for_dec)
                z_main_dec = self._denorm_zmain(z_main_align_noisy)
            else:
                z_main_dec = z_main_rec

            # z_prior
            if tau_prior_eff > 0 and self.normalize_zprior:
                sigma_p = tau_prior_eff * torch.rand(
                    (B, 1, 1, 1, 1), device=device, dtype=dtype) * apply_prior
                z_prior_noisy = z_prior + sigma_p * torch.randn_like(z_prior)
                z_prior_dec = self._denorm_zprior(z_prior_noisy)
            else:
                z_prior_dec = self._denorm_zprior(z_prior)

            z_cat_raw = torch.cat([z_main_dec, z_prior_dec], dim=1)
        else:
            # decode에는 raw z_main + raw z_prior 필요 (rec 경로용 z_main_rec 사용)
            z_cat_raw = torch.cat([z_main_rec, self._denorm_zprior(z_prior)], dim=1)
        recon = self.vae.decode(z_cat_raw, scale=None)
        return recon, mu, log_var, z_cat


def compute_alignment_loss(features_stu, features_ref, grid_stu, grid_ref,
                            loss_type='mse', selected_layers=None, agg='sum'):
    """[NEW - oliviaa/dit_align] Per-layer DiT feature alignment loss.
    features_stu[l] 을 spatial reshape → trilinear upsample → features_ref[l] 과 비교.

    Args:
        features_stu: list[(B, seq_stu, D)] — student DiT block outputs (in graph)
        features_ref: list[(B, seq_ref, D)] — teacher DiT block outputs (detached)
        grid_stu: (f, h, w) — student 의 patchified spatial grid
        grid_ref: (f, h, w) — teacher 의 patchified spatial grid
        loss_type: 'mse' | 'cosine'
        selected_layers: list[int] 또는 None (전체)
        agg: 'sum' | 'mean' — layer 별 loss aggregation

    Returns:
        (total_loss, per_layer_losses dict)
    """
    per_layer = {}
    f_s, h_s, w_s = grid_stu
    f_r, h_r, w_r = grid_ref
    for l, (feat_s, feat_r) in enumerate(zip(features_stu, features_ref)):
        if selected_layers is not None and l not in selected_layers:
            continue
        B, _, D = feat_s.shape
        feat_s_3d = feat_s.reshape(B, f_s, h_s, w_s, D).permute(0, 4, 1, 2, 3)
        feat_s_up = F.interpolate(feat_s_3d.float(), size=(f_r, h_r, w_r),
                                   mode='trilinear', align_corners=False)
        feat_s_up = feat_s_up.permute(0, 2, 3, 4, 1).reshape(B, -1, D)
        # features_ref가 CPU에 있을 수 있으므로 GPU로 이동
        feat_r_gpu = feat_r.to(feat_s.device) if feat_r.device != feat_s.device else feat_r
        if loss_type == 'mse':
            loss_l = F.mse_loss(feat_s_up, feat_r_gpu.float())
        elif loss_type == 'cosine':
            loss_l = 1.0 - (F.normalize(feat_s_up, dim=-1) *
                            F.normalize(feat_r_gpu.float(), dim=-1)).sum(-1).mean()
        elif loss_type == 'l2_mean':
            loss_l = (feat_s_up - feat_r_gpu.float()).pow(2).sum(dim=-1).sqrt().mean()
        name = 'patch' if l == 0 else f'b{l-1}'
        per_layer[name] = loss_l
    losses = list(per_layer.values())
    if not losses:
        return torch.tensor(0.0), {}
    if agg == 'sum':
        total = sum(losses)
    else:
        total = sum(losses) / len(losses)
    return total, per_layer


def compute_adaptive_weight(rec_loss, align_loss, last_layer, max_weight=1e4, last_layer_output=None):
    """[NEW - oliviaa/dit_align] Adaptive weight for alignment loss.
    GAN adaptive weight 와 동일 패턴 (perceptual_loss.py 참고).
    w = ||∂rec_loss/∂last_layer|| / ||∂align_loss/∂last_layer||
    → align_loss 가 rec_loss 와 같은 스케일로 gradient 기여하도록 자동 조정.
    max_weight: 상한 clamp. 0 이하이면 clamp 없음.
    [NEW] last_layer_output: optional output tensor. 주어지면 output 위치에서도 ratio 측정 후 반환 (logging 용).
    """
    rec_grads = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
    align_grads = torch.autograd.grad(align_loss, last_layer, retain_graph=True)[0]
    w = torch.norm(rec_grads) / (torch.norm(align_grads) + 1e-6)
    w_unclamped = w.detach()
    if max_weight > 0:
        w = w.clamp(0.0, max_weight)
    # [NEW - oliviaa] output 위치 측정 (logging only, 학습엔 안 씀)
    # last_layer_output: list of encoder.head[-1] output chunks (grad-on only).
    # Chunk i 별 grad norm 의 quadratic sum = 전체 output concat 의 grad norm 과 동일.
    w_at_output = None
    if last_layer_output is not None and len(last_layer_output) > 0:
        if not hasattr(compute_adaptive_weight, "_dbg_logged"):
            compute_adaptive_weight._dbg_logged = True
            print(f"[DBG] last_layer_output: {len(last_layer_output)} chunks, "
                  f"shapes={[tuple(t.shape) for t in last_layer_output]}, "
                  f"requires_grad={[t.requires_grad for t in last_layer_output]}", flush=True)
        try:
            rec_gs = torch.autograd.grad(rec_loss, last_layer_output, retain_graph=True)
            align_gs = torch.autograd.grad(align_loss, last_layer_output, retain_graph=True)
            rec_sq = sum(g.float().pow(2).sum() for g in rec_gs)
            align_sq = sum(g.float().pow(2).sum() for g in align_gs)
            w_at_output = (rec_sq.sqrt() / (align_sq.sqrt() + 1e-6)).detach()
        except Exception as _e:
            if not hasattr(compute_adaptive_weight, "_err_logged"):
                compute_adaptive_weight._err_logged = True
                print(f"[w_at_output] autograd.grad failed: {type(_e).__name__}: {_e}", flush=True)
            w_at_output = None
    else:
        if not hasattr(compute_adaptive_weight, "_none_logged"):
            compute_adaptive_weight._none_logged = True
            print(f"[w_at_output] last_layer_output empty — hook 가 grad-on capture 못 함", flush=True)
    return w.detach(), w_unclamped, w_at_output


def create_student_patchify(dit, in_channels=104, init_mode='zero', mask_init='zero', mask_mode='single8'):
    """Pretrained patchify(36→5120) 에서 student patchify 생성.

    입력 순서 (z_cat = [z_main | z_prior]):
    mask_mode='single8' (104ch):
      [noisy_z_main(32) | noisy_z_prior(16) | mask(8) | image_z_main(32) | image_z_prior(16)]

    mask_mode='dual12' (108ch):
      [noisy_z_main(32) | noisy_z_prior(16) | mask_main(8) | mask_prior(4) | image_z_main(32) | image_z_prior(16)]

    Pretrained 36ch 구조: [noisy(16) | mask(4) | image(16)]
      - z_prior(16ch)에 pretrained weight copy → step 0에서 pretrained 동작 보존
      - z_main(32ch)은 zero/normal/kaiming init

    init_mode: 'zero' | 'normal' | 'kaiming' — z_main 채널 초기화 방식
    mask_init: 'zero' | 'copy4_zero4' | 'copy4_half4' — mask_main 8ch 초기화
    mask_mode: 'single8' | 'dual12' — mask 채널 구성
    """
    src = dit.patch_embedding  # Conv3d(36, 5120, kernel=(1,2,2), stride=(1,2,2))
    dst = nn.Conv3d(in_channels, src.out_channels,
                     kernel_size=src.kernel_size, stride=src.stride)
    # src weight layout: [:, 0:16] = noisy, [:, 16:20] = mask, [:, 20:36] = image
    with torch.no_grad():
        dst.weight.zero_()
        dst.bias.copy_(src.bias)
        # noisy_z_main (0:32) ← init_mode (zero by default)
        if init_mode == 'normal':
            nn.init.normal_(dst.weight[:, 0:32], std=0.02)
        elif init_mode == 'kaiming':
            nn.init.kaiming_uniform_(dst.weight[:, 0:32])
        # noisy_z_prior (32:48) ← pretrained noisy (0:16)
        dst.weight[:, 32:48] = src.weight[:, 0:16]

        if mask_mode == 'dual12':
            # mask_main (48:56) ← mask_init
            if mask_init == 'copy4_zero4':
                dst.weight[:, 48:52] = src.weight[:, 16:20]
            elif mask_init == 'copy4_half4':
                dst.weight[:, 48:52] = src.weight[:, 16:20] * 0.5
                dst.weight[:, 52:56] = src.weight[:, 16:20] * 0.5
            # mask_prior (56:60) ← pretrained mask copy (항상)
            dst.weight[:, 56:60] = src.weight[:, 16:20]
            # image_z_main (60:92) ← init_mode
            if init_mode == 'normal':
                nn.init.normal_(dst.weight[:, 60:92], std=0.02)
            elif init_mode == 'kaiming':
                nn.init.kaiming_uniform_(dst.weight[:, 60:92])
            # image_z_prior (92:108) ← pretrained image (20:36)
            dst.weight[:, 92:108] = src.weight[:, 20:36]
        else:  # single8
            # mask (48:56) ← mask_init
            if mask_init == 'copy4_zero4':
                dst.weight[:, 48:52] = src.weight[:, 16:20]
            elif mask_init == 'copy4_half4':
                dst.weight[:, 48:52] = src.weight[:, 16:20] * 0.5
                dst.weight[:, 52:56] = src.weight[:, 16:20] * 0.5
            # image_z_main (56:88) ← init_mode
            if init_mode == 'normal':
                nn.init.normal_(dst.weight[:, 56:88], std=0.02)
            elif init_mode == 'kaiming':
                nn.init.kaiming_uniform_(dst.weight[:, 56:88])
            # image_z_prior (88:104) ← pretrained image (20:36)
            dst.weight[:, 88:104] = src.weight[:, 20:36]
    return dst


# ─── Utilities (from train_causalvae.py) ─────────────────────

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ddp_setup():
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def setup_logger(rank):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = ColoredFormatter(
        f"[rank{rank}] %(log_color)s%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red",
        },
        reset=True,
        style="%",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.DEBUG)
    stream_handler.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(stream_handler)

    return logger

def check_unused_params(model):
    unused_params = []
    for name, param in model.named_parameters():
        if param.grad is None:
            unused_params.append(name)
    return unused_params

def set_requires_grad_optimizer(optimizer, requires_grad):
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            param.requires_grad = requires_grad

def total_params(model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params_in_millions = total_params / 1e6
    return int(total_params_in_millions)


def get_exp_name(args):
    return f"{args.exp_name}-lr{args.lr:.2e}-bs{args.batch_size}-rs{args.resolution}-sr{args.sample_rate}-fr{args.num_frames}"


def set_train(modules):
    for module in modules:
        module.train()


def set_eval(modules):
    for module in modules:
        module.eval()


def set_modules_requires_grad(modules, requires_grad):
    for module in modules:
        module.requires_grad_(requires_grad)


def save_checkpoint(
    epoch,
    current_step,
    optimizer_state,
    state_dict,
    scaler_state,
    sampler_state,
    checkpoint_dir,
    filename="checkpoint.ckpt",
    ema_state_dict={},
):
    filepath = checkpoint_dir / Path(filename)
    torch.save(
        {
            "epoch": epoch,
            "current_step": current_step,
            "optimizer_state": optimizer_state,
            "state_dict": state_dict,
            "ema_state_dict": ema_state_dict,
            "scaler_state": scaler_state,
            "sampler_state": sampler_state,
        },
        filepath,
    )
    return filepath


def valid(global_rank, rank, model, val_dataloader, precision, args, lpips_model=None):
    # [Modified - oliviaa] lpips_model을 외부에서 받아 재사용.
    # 기존에는 매 valid() 호출마다 AlexNet을 새로 할당했는데,
    # EMA 활성화 시 eval step당 2번 호출 → 두 번째 호출에서 OOM 발생.
    if args.eval_lpips and lpips_model is None:
        lpips_model = lpips.LPIPS(net="alex", spatial=True)
        lpips_model.to(rank)
        lpips_model = DDP(lpips_model, device_ids=[rank])
        lpips_model.requires_grad_(False)
        lpips_model.eval()

    bar = None
    if global_rank == 0:
        bar = tqdm.tqdm(total=len(val_dataloader), desc="Validation...")

    psnr_list = []
    lpips_list = []
    video_log = []
    num_video_log = args.eval_num_video_log

    # [NEW - oliviaa] CKNNA용 latent 수집 (dual_branch 모델에서만)
    # [MODIFIED - oliviaa/dit_align] GeopriorDiTAlignModel wrapper 경유
    raw_model = model.module if hasattr(model, 'module') else model
    if hasattr(raw_model, 'vae'):
        raw_model = raw_model.vae
    is_dual_branch = getattr(raw_model, 'dual_branch', False)
    z_main_vecs = []   # list of (B, C) CPU tensors
    z_prior_vecs = []  # list of (B, C) CPU tensors
    z_cat_vecs = []    # [NEW - oliviaa/dit_align] z_cat (student latent) for alignment CKA
    z_ref_vecs = []    # [NEW - oliviaa/dit_align] z_ref (teacher latent) for alignment CKA

    # [NEW - oliviaa/dit_align] dit_pipe 접근 — valid() 밖에서 주입
    _dit_pipe = getattr(valid, '_dit_pipe', None)

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_dataloader):
            inputs = batch["video"].to(rank)
            with torch.cuda.amp.autocast(dtype=precision):
                outputs = model(inputs)
                video_recon = outputs[0]

            # Upload videos
            if global_rank == 0:
                for i in range(len(video_recon)):
                    if num_video_log <= 0:
                        break
                    gt_video = tensor_to_video(inputs[i])
                    rec_video = tensor_to_video(video_recon[i])
                    concat_video = np.concatenate([gt_video, rec_video], axis=3)
                    video_log.append(concat_video)
                    num_video_log -= 1
            # [NEW - oliviaa] CKNNA용 latent 수집
            if is_dual_branch:
                with torch.cuda.amp.autocast(dtype=precision):
                    z_main = outputs[1]  # mu: (B, z_dim, T', H', W')
                    z_prior = raw_model._encode_prior(inputs)
                    # [NEW - oliviaa/dit_align] z_cat = concat, z_ref = teacher VAE encode
                    if len(outputs) > 3:
                        z_cat = outputs[3]  # GeopriorDiTAlignModel returns 4-tuple
                    else:
                        z_cat = torch.cat([raw_model.reparameterize(outputs[1], outputs[2]), z_prior], dim=1)
                z_main_vecs.append(z_main.mean(dim=(2, 3, 4)).detach().cpu())
                z_prior_vecs.append(z_prior.mean(dim=(2, 3, 4)).detach().cpu())
                z_cat_vecs.append(z_cat.mean(dim=(2, 3, 4)).detach().cpu())
                # [NEW - oliviaa/dit_align] teacher VAE encode → z_ref
                if _dit_pipe is not None:
                    with torch.cuda.amp.autocast(dtype=precision):
                        z_ref_batch = []
                        for i in range(inputs.shape[0]):
                            z_i = _dit_pipe.vae.encode(
                                [inputs[i].to(dtype=precision)], device=rank, tiled=True
                            )[0]
                            z_ref_batch.append(z_i.mean(dim=(1, 2, 3)))  # global avg pool → (C,)
                        z_ref_vecs.append(torch.stack(z_ref_batch).detach().cpu())

            B, C, T, H, W = inputs.shape
            inputs = rearrange(inputs, "b c t h w -> (b t) c h w").contiguous()
            video_recon = rearrange(
                video_recon, "b c t h w -> (b t) c h w"
            ).contiguous()

            # Calculate per-video PSNR (one value per video, not per batch)
            # to avoid partial-batch bias when DDP gather averages across ranks
            mse = torch.mean(torch.square(inputs - video_recon), dim=(1, 2, 3))  # (B*T,)
            psnr_frames = 20 * torch.log10(1 / torch.sqrt(mse))  # (B*T,)
            psnr_per_video = psnr_frames.view(B, T).mean(dim=1)   # (B,) mean over frames
            psnr_list.extend(psnr_per_video.detach().cpu().tolist())

            # Calculate per-video LPIPS
            if args.eval_lpips:
                lpips_frames = (
                    lpips_model.forward(inputs, video_recon)
                    .mean(dim=(1, 2, 3))  # (B*T,)
                )
                lpips_per_video = lpips_frames.view(B, T).mean(dim=1)  # (B,)
                lpips_list.extend(lpips_per_video.detach().cpu().tolist())

            if global_rank == 0:
                bar.update()
            # Release gpus memory
            torch.cuda.empty_cache()
    return psnr_list, lpips_list, video_log, z_main_vecs, z_prior_vecs, z_cat_vecs, z_ref_vecs


def gather_valid_result(psnr_list, lpips_list, video_log_list, rank, world_size,
                        z_main_vecs=None, z_prior_vecs=None):
    gathered_psnr_list = [None for _ in range(world_size)]
    gathered_lpips_list = [None for _ in range(world_size)]
    gathered_video_logs = [None for _ in range(world_size)]

    dist.all_gather_object(gathered_psnr_list, psnr_list)
    dist.all_gather_object(gathered_lpips_list, lpips_list)
    dist.all_gather_object(gathered_video_logs, video_log_list)

    # [NEW - oliviaa] drift metrics (CKNNA, CKA, cosine sim): 각 rank의 z 벡터를 gather하여 rank 0에서 계산
    drift_metrics = None
    if z_main_vecs is not None and len(z_main_vecs) > 0:
        gathered_z_main = [None for _ in range(world_size)]
        gathered_z_prior = [None for _ in range(world_size)]
        z_main_cat = torch.cat(z_main_vecs, dim=0)   # (N_local, D)
        z_prior_cat = torch.cat(z_prior_vecs, dim=0)
        dist.all_gather_object(gathered_z_main, z_main_cat)
        dist.all_gather_object(gathered_z_prior, z_prior_cat)
        if rank == 0:
            all_z_main = torch.cat(gathered_z_main, dim=0)   # (N_total, D)
            all_z_prior = torch.cat(gathered_z_prior, dim=0)
            drift_metrics = {
                "cknna":      compute_cknna(all_z_main, all_z_prior, topk=10),
                "linear_cka": compute_linear_cka(all_z_main, all_z_prior),
                "cosine_sim": compute_mean_cosine_sim(all_z_main, all_z_prior),
            }

    return (
        np.mean(list(chain(*gathered_psnr_list))),
        np.mean(list(chain(*gathered_lpips_list))) if any(gathered_lpips_list) else 0.0,
        list(chain(*gathered_video_logs)),
        drift_metrics,
    )


# [NEW - oliviaa] alignment metrics — platonic-rep/metrics.py 기반으로 구현
# Source: /data/karlo-research_715/workspace/kinemadae/projects/oliviaa/platonic-rep/metrics.py

def _hsic_unbiased(K, L):
    """Unbiased HSIC estimator (Song et al. 2012, Eq.5)"""
    m = K.shape[0]
    K_t = K.clone().fill_diagonal_(0)
    L_t = L.clone().fill_diagonal_(0)
    hsic = (
        torch.sum(K_t * L_t.T)
        + torch.sum(K_t) * torch.sum(L_t) / ((m - 1) * (m - 2))
        - 2 * torch.sum(torch.mm(K_t, L_t)) / (m - 2)
    )
    return hsic / (m * (m - 3))


def _hsic_biased(K, L):
    """Biased HSIC via centering matrix H"""
    n = K.shape[0]
    H = torch.eye(n, dtype=K.dtype) - 1.0 / n
    return torch.trace(K @ H @ L @ H)


def compute_cknna(z1, z2, topk=10):
    """
    CKNNA: kNN neighborhood에 HSIC 적용 (platonic-rep 기반)
    z1, z2: (N, D) CPU float tensors
    Returns score in [0, 1].
    """
    n = z1.shape[0]
    topk = min(topk, n - 1)
    if topk < 2:
        return 0.0
    # L2 normalize (platonic-rep test code 참고)
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    K = z1 @ z1.T  # cosine similarity matrix
    L = z2 @ z2.T
    # unbiased: 대각 -inf로 마스킹 후 topk
    K_hat = K.clone().fill_diagonal_(float('-inf'))
    L_hat = L.clone().fill_diagonal_(float('-inf'))
    _, idx_K = torch.topk(K_hat, topk, dim=1)
    _, idx_L = torch.topk(L_hat, topk, dim=1)
    mask_K = torch.zeros(n, n).scatter_(1, idx_K, 1.0)
    mask_L = torch.zeros(n, n).scatter_(1, idx_L, 1.0)
    # kNN intersection에 HSIC 적용
    sim_kl = _hsic_unbiased(mask_K * K, mask_L * L)
    sim_kk = _hsic_unbiased(mask_K * K, mask_K * K)
    sim_ll = _hsic_unbiased(mask_L * L, mask_L * L)
    return (sim_kl / (torch.sqrt(sim_kk * sim_ll) + 1e-6)).item()


def compute_linear_cka(z1, z2):
    """
    Linear CKA (platonic-rep 기반, biased HSIC)
    z1, z2: (N, D) CPU float tensors — D 달라도 됨
    Returns score in [0, 1].
    """
    z1 = z1.float()
    z2 = z2.float()
    K = z1 @ z1.T
    L = z2 @ z2.T
    hsic_kl = _hsic_biased(K, L)
    hsic_kk = _hsic_biased(K, K)
    hsic_ll = _hsic_biased(L, L)
    return (hsic_kl / (torch.sqrt(hsic_kk * hsic_ll) + 1e-6)).item()


# [NEW - oliviaa] Mean cosine similarity: per-sample 방향 유사도
# z_main(z_dim)과 z_prior(prior_z_dim)의 차원이 같을 때만 유효
def compute_mean_cosine_sim(z1, z2):
    """
    z1, z2: (N, D) CPU float tensors — D가 같아야 함
    Returns mean cosine similarity in [-1, 1], 또는 차원 불일치 시 None.
    """
    if z1.shape[1] != z2.shape[1]:
        return None  # z_dim != prior_z_dim인 경우 스킵
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    return (z1 * z2).sum(-1).mean().item()


def train(args):
    # Setup logger
    ddp_setup()
    rank = int(os.environ["LOCAL_RANK"])
    global_rank = dist.get_rank()
    logger = setup_logger(rank)

    # Init
    ckpt_dir = Path(args.ckpt_dir) / Path(get_exp_name(args))
    if global_rank == 0:
        try:
            ckpt_dir.mkdir(exist_ok=False, parents=True)
        except:
            logger.warning(f"`{ckpt_dir}` exists!")
            time.sleep(5)
    dist.barrier()

    # [Modified - oliviaa] Load generator model
    # 원본: ModelRegistry.get_model() + from_pretrained/from_config로 OSP VAE 로드
    # 변경: _video_vae()로 Wan VAE 로드. ModelRegistry는 OSP 전용 레지스트리라 불필요.
    # add_stages는 JSON 문자열로 받아 파싱 (예: '[{"mode":"downsample3d","num_res_blocks":2}]')
    import json
    add_encoder_stages = json.loads(args.add_encoder_stages) if args.add_encoder_stages else None
    add_decoder_stages = json.loads(args.add_decoder_stages) if args.add_decoder_stages else None

    model = _video_vae(
        pretrained_path=args.pretrained_model_name_or_path,
        z_dim=args.z_dim,  # [Modified - oliviaa] 하드코딩 16 → argparse에서 받음
        device='cpu',
        add_encoder_stages=add_encoder_stages,
        add_decoder_stages=add_decoder_stages,
    )

    # [NEW - oliviaa] Freeze pretrained weights, keep added stages trainable
    # Wan pretrained에서 시작하므로 기존 weight는 고정하고 새 stage만 학습
    if args.freeze_pretrained:
        for param in model.parameters():
            param.requires_grad = False
        for param in model.encoder.add_downsamples.parameters():
            param.requires_grad = True
        # [NEW - oliviaa] --unfreeze_encoder: encoder 전체 풀기 (pretrained 포함)
        if getattr(args, 'unfreeze_encoder', False):
            model.encoder.requires_grad_(True)
            if global_rank == 0:
                logger.warning("Encoder fully unfrozen (all pretrained encoder weights trainable).")
        # [NEW - oliviaa] --unfreeze_decoder: decoder 전체 풀기 (pretrained 포함)
        if getattr(args, 'unfreeze_decoder', False):
            model.decoder.requires_grad_(True)
            if global_rank == 0:
                logger.warning("Decoder fully unfrozen (all pretrained decoder weights trainable).")
        else:
            for param in model.decoder.add_upsamples.parameters():
                param.requires_grad = True
        # [NEW - oliviaa] z_dim이 pretrained(16)와 다르면 z_dim 관련 layer도 열어야 함
        # encoder head, conv1, conv2, decoder conv1이 z_dim에 의존
        if args.z_dim != 16:
            model.encoder.head[-1].requires_grad_(True)   # CausalConv3d(384→z_dim*2)
            model.conv1.requires_grad_(True)              # CausalConv3d(z_dim*2→z_dim*2)
            model.conv2.requires_grad_(True)              # CausalConv3d(z_dim→z_dim)
            model.decoder.conv1.requires_grad_(True)      # CausalConv3d(z_dim→384)
            if global_rank == 0:
                logger.warning(f"z_dim={args.z_dim} != pretrained(16). z_dim-related layers unfrozen.")
        # [NEW - oliviaa] --freeze_encoder: encoder 전체 freeze (decoder-only 학습용)
        if getattr(args, 'freeze_encoder', False):
            model.encoder.requires_grad_(False)
            model.conv1.requires_grad_(False)
            model.conv2.requires_grad_(False)
        # [NEW - oliviaa] --freeze_decoder: decoder 전체 freeze (Stage 1.5용)
        # student_patchify만 학습할 때 사용. VAE 전체가 frozen이라 rec_loss는 계산만 되고
        # gradient가 흐르지 않음 (불필요 compute지만 무시 가능).
        if getattr(args, 'freeze_decoder', False):
            model.decoder.requires_grad_(False)
            if global_rank == 0:
                logger.info("Decoder fully frozen (--freeze_decoder).")
            if global_rank == 0:
                logger.warning("Encoder fully frozen (decoder-only training mode).")
        if global_rank == 0:
            logger.warning("Pretrained weights frozen. Only added stages are trainable.")

    if global_rank == 0:
        logger.warning("Connecting to WANDB...")
        # [Modified - oliviaa] model.config 제거 — Wan VAE는 diffusers config 속성이 없음
        # [Modified - oliviaa] wandb resume 지원
        # --wandb_run_id 지정 시 해당 run을 resume, 없으면 새 run 생성
        wandb_kwargs = dict(
            project=os.environ.get("WANDB_PROJECT", "kinemadae"),
            config=dict(**vars(args), **_extra_wandb_config),
            name=get_exp_name(args),
        )
        if args.wandb_run_id:
            wandb_kwargs["id"] = args.wandb_run_id
            wandb_kwargs["resume"] = "must"
        wandb.init(**wandb_kwargs)

    dist.barrier()

    # [Modified - oliviaa] Load discriminator model
    # 원본: resolve_str_to_obj()로 문자열에서 클래스 찾기 — OSP 유틸 의존
    # 변경: LPIPSWithDiscriminator3D 직접 호출. resolve_str_to_obj 불필요.
    disc = LPIPSWithDiscriminator3D(
        disc_start=args.disc_start,
        disc_weight=args.disc_weight,
        kl_weight=args.kl_weight,
        logvar_init=args.logvar_init,
        perceptual_weight=args.perceptual_weight,
        loss_type=args.loss_type,
        wavelet_weight=args.wavelet_weight
    )
    if getattr(args, 'lpips_chunk_size', 0) > 0:
        disc.lpips_chunk_size = args.lpips_chunk_size
        if global_rank == 0:
            logger.info(f"LPIPS chunk size: {args.lpips_chunk_size} (sequential computation for memory saving)")

    # ─── [NEW - oliviaa/dit_align] DiT pipeline + student patchify ───
    # DiT blocks 1 세트만 로드 (teacher/student 공유). patchify 만 별도.
    dit_pipe = None
    dit = None
    student_patchify = None
    if args.align_weight > 0:
        # [NEW - oliviaa] Optional fresh LoRA on shared DiT. load_pipeline 가 freeze 로직 책임.
        _use_teacher_lora = bool(args.teacher_lora_target_modules)
        dit_pipe = load_pipeline(
            args.dit_ckpt_dir, f"cuda:{rank}",
            lora_checkpoint=None,
            lora_target_modules=args.teacher_lora_target_modules or "q,k,v,o,ffn.0,ffn.2",
            lora_rank=args.teacher_lora_rank,
            train_lora=_use_teacher_lora,
        )
        dit = dit_pipe.dit  # WanModel — frozen except LoRA (if train_lora)
        dit.eval()
        # freeze 는 load_pipeline 안에서 처리됨 (LoRA params 만 requires_grad=True)

    # Student patchify (FSDP 전에 생성 — pretrained weight 복사 필요)
    if args.align_weight > 0:
        _mask_ch = 12 if args.mask_mode == 'dual12' else 8
        _patchify_in_ch = (args.z_dim + _known.prior_z_dim) * 2 + _mask_ch  # noisy(48) + mask + image(48)
        student_patchify = create_student_patchify(dit, in_channels=_patchify_in_ch,
                                                    init_mode=args.patchify_init,
                                                    mask_init=args.patchify_mask_init,
                                                    mask_mode=args.mask_mode)
        student_patchify = student_patchify.to(rank)

        # z_prior patchify weight 고정 (pretrained copy 유지, z_main만 학습)
        if getattr(args, 'freeze_patchify_zprior', False):
            _z_dim = args.z_dim
            _prior_z_dim = _known.prior_z_dim
            def _zero_zprior_grad(grad):
                # z_prior: noisy(32:48), image_z_prior(마지막 16ch)
                grad[:, _z_dim:_z_dim+_prior_z_dim] = 0
                grad[:, -_prior_z_dim:] = 0
                return grad
            student_patchify.weight.register_hook(_zero_zprior_grad)
            if global_rank == 0:
                logger.info(f"Patchify z_prior channels frozen (weight[:, {_z_dim}:{_z_dim+_prior_z_dim}] + weight[:, -{_prior_z_dim}:])")
    else:
        if global_rank == 0:
            logger.info("align_weight=0: DiT and student_patchify not loaded (pure VAE training)")

    # [NEW] DiT 메모리 최적화
    _dit_offload = False
    _dit_fsdp2 = False
    _align_block_set = set()
    if args.align_weight <= 0:
        pass  # DiT not loaded
    else:
        _dit_offload = getattr(args, 'dit_cpu_offload', False)
        _dit_fsdp2 = getattr(args, 'dit_fsdp2', False)
    if global_rank == 0:
        _mem_before_fsdp = torch.cuda.memory_allocated(rank) / 1e9
        logger.info(f"GPU {rank} memory BEFORE FSDP/offload: {_mem_before_fsdp:.2f}GB")
    if dit is None:
        pass  # align_weight=0, no DiT loaded
    elif _dit_fsdp2:
        assert HAS_FSDP2, "FSDP v2 requires PyTorch 2.0+ with torch.distributed._composable.fsdp"
        _fsdp2_mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )
        _fsdp2_kw = dict(mp_policy=_fsdp2_mp, reshard_after_forward=True)
        for block in dit.blocks:
            fully_shard(block, **_fsdp2_kw)
        torch.cuda.empty_cache()
        if global_rank == 0:
            _mem_after_fsdp = torch.cuda.memory_allocated(rank) / 1e9
            _mem_reserved = torch.cuda.memory_reserved(rank) / 1e9
            logger.info(f"DiT wrapped with FSDP v2 (fully_shard, {len(dit.blocks)} blocks + embeddings + dit)")
            logger.info(f"  GPU {rank} memory after FSDP: allocated={_mem_after_fsdp:.2f}GB, reserved={_mem_reserved:.2f}GB")
            # Check if params are actually sharded
            b0 = list(dit.blocks[0].parameters())[0]
            logger.info(f"  block[0] param: type={type(b0).__name__}, shape={b0.shape}, device={b0.device}")
            if hasattr(b0, '_local_tensor'):
                logger.info(f"  block[0] local_tensor shape: {b0._local_tensor.shape}")
            pe = list(dit.patch_embedding.parameters())[0]
            logger.info(f"  patch_embedding param: type={type(pe).__name__}, shape={pe.shape}")
    elif _dit_offload:
        for block in dit.blocks:
            block.to('cpu')
        torch.cuda.empty_cache()
        if global_rank == 0:
            logger.info(f"DiT blocks offloaded to CPU ({len(dit.blocks)} blocks)")
    else:
        # [NEW - oliviaa] align에 사용할 block indices 결정 + 나머지 CPU offload
        _align_n_blocks = getattr(args, 'align_num_blocks', 40)
        _align_stride = getattr(args, 'align_block_stride', 1)
        _total_blocks = len(dit.blocks)
        if _align_stride > 1:
            _align_block_indices = list(range(0, _total_blocks, _align_stride))[:_align_n_blocks]
        else:
            _align_block_indices = list(range(min(_align_n_blocks, _total_blocks)))
        _align_block_set = set(_align_block_indices)
        if len(_align_block_set) < _total_blocks:
            for bi, block in enumerate(dit.blocks):
                if bi not in _align_block_set:
                    block.to('cpu')
            torch.cuda.empty_cache()
            if global_rank == 0:
                _mem_after_partial = torch.cuda.memory_allocated(rank) / 1e9
                logger.info(f"DiT align blocks: {sorted(_align_block_indices)} ({len(_align_block_indices)}/{_total_blocks} on GPU). "
                            f"GPU memory: {_mem_after_partial:.2f}GB")

    # FlowMatchScheduler — noise 추가용
    scheduler = FlowMatchScheduler(template="Wan")
    scheduler.set_timesteps(args.dit_num_inference_steps)

    # Text context: null prompt / per-batch caption / T5 cache
    _use_caption = getattr(args, 'caption_metadata', None) is not None
    _use_t5_cache = getattr(args, 't5_cache_dir', None) is not None
    caption_map = {}
    t5_cache = {}
    if _use_t5_cache:
        import glob as _glob_cache
        cache_files = sorted(_glob_cache.glob(os.path.join(args.t5_cache_dir, "shard_*.pt")))
        for cf in cache_files:
            shard = torch.load(cf, map_location='cpu', weights_only=False)
            t5_cache.update(shard)
            del shard
        if global_rank == 0:
            logger.info(f"Loaded {len(t5_cache)} T5 cached embeddings from {args.t5_cache_dir}")
            logger.info("T5 can be offloaded (using cache)")
    elif _use_caption:
        import json as _json_cap
        with open(args.caption_metadata) as f:
            for line in f:
                entry = _json_cap.loads(line)
                caption_map[entry['video']] = entry['prompt']
        if global_rank == 0:
            logger.info(f"Loaded {len(caption_map)} captions from {args.caption_metadata}")
            logger.info("T5 stays on GPU (per-batch encoding)")

    null_context = None
    if dit_pipe is not None:
        with torch.no_grad():
            null_context = prepare_null_context(dit_pipe)
        # T5 offload — caption mode에서는 T5가 매 배치 필요하므로 offload 불가
        if getattr(args, 't5_offload', False) and not _use_caption or _use_t5_cache:
            if dit_pipe.text_encoder is not None:
                dit_pipe.text_encoder.to('cpu')
            torch.cuda.empty_cache()
            if global_rank == 0:
                logger.info("T5 offloaded to CPU. freed ~10GB VRAM")
        # [NEW - oliviaa] T5 FSDP2 sharding — caption mode 에서 T5 가 GPU 상주해야 할 때
        #   T5-XXL ~11GB 를 N rank 로 분산해서 rank 당 ~11/N GB
        #   frozen + forward only 라 결과 수치적 동일 (sharded gather → compute → reshard)
        if getattr(args, 't5_fsdp2', False):
            assert HAS_FSDP2, "T5 FSDP v2 requires PyTorch 2.0+"
            assert dit_pipe.text_encoder is not None, "T5 not loaded (t5_offload 와 충돌)"
            _t5_mp = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
            )
            _t5_kw = dict(mp_policy=_t5_mp, reshard_after_forward=True)
            # block-level shard (메모리 더 잘게)
            _t5_enc = dit_pipe.text_encoder
            _t5_blocks = None
            for _attr in ('blocks', 'block', 'layers'):
                if hasattr(_t5_enc, _attr):
                    _t5_blocks = getattr(_t5_enc, _attr)
                    break
                # T5 는 보통 encoder.block (HF) 또는 .blocks (umt5) 구조
                if hasattr(_t5_enc, 'encoder') and hasattr(_t5_enc.encoder, _attr):
                    _t5_blocks = getattr(_t5_enc.encoder, _attr)
                    break
            if _t5_blocks is not None:
                for blk in _t5_blocks:
                    fully_shard(blk, **_t5_kw)
            fully_shard(_t5_enc, **_t5_kw)
            torch.cuda.empty_cache()
            if global_rank == 0:
                _mem_after_t5 = torch.cuda.memory_allocated(rank) / 1e9
                logger.info(f"T5 wrapped with FSDP v2 ({'block-level + outer' if _t5_blocks else 'outer only'}, {len(_t5_blocks) if _t5_blocks else '?'} blocks)")
                logger.info(f"  GPU {rank} memory after T5 FSDP: allocated={_mem_after_t5:.2f}GB")
        if global_rank == 0:
            logger.info(f"DiT loaded. student_patchify in_channels={student_patchify.in_channels}")
            logger.info(f"DiT blocks: {len(dit.blocks)}, dim={dit.dim}")

    # [NEW - oliviaa] Stage 1.5: zmain_stats 로드 (--normalize_zmain 시에만 사용)
    _zmain_stats = None
    if getattr(args, 'normalize_zmain', False):
        if not getattr(args, 'zmain_stats_path', None):
            raise ValueError("--normalize_zmain requires --zmain_stats_path")
        import json as _json_zm
        with open(args.zmain_stats_path) as _f_zm:
            _zmain_stats = _json_zm.load(_f_zm)
        if global_rank == 0:
            logger.info(f"[Stage 1.5] Loaded zmain_stats from {args.zmain_stats_path} "
                        f"(z_dim={len(_zmain_stats.get('mean', []))})")

    # GeopriorDiTAlignModel wrapper (VAE only — student_patchify 는 DDP 밖)
    # [FIX - oliviaa] student_patchify 를 DDP wrapper 안에 넣으면 forward() 밖에서
    # 사용하는 param 이 DDP gradient hook 에서 "marked ready twice" 에러 발생.
    # student_patchify 는 별도로 관리하고 backward 후 수동 all_reduce.
    model = GeopriorDiTAlignModel(
        model,
        normalize_zprior=getattr(args, 'normalize_zprior', False),
        zmain_stats=_zmain_stats,
        decoder_noise_tau_main=getattr(args, 'decoder_noise_tau_main', 0.0),
        decoder_noise_tau_prior=getattr(args, 'decoder_noise_tau_prior', 0.0),
        decoder_noise_random_mode=getattr(args, 'decoder_noise_random_mode', True),
        decoder_noise_warmup_steps=getattr(args, 'decoder_noise_warmup_steps', 0),
        decoder_noise_warmup_power=getattr(args, 'decoder_noise_warmup_power', 1.0),
        use_single_backward_adaptive=getattr(args, 'use_single_backward_adaptive', False),
        single_backward_alpha=getattr(args, 'align_weight', 1.0),
        single_backward_eps=1e-6,
    )

    model = model.to(rank)
    # [NEW - oliviaa] Stage 1.5: VAE 전체가 frozen이면 DDP wrap이 실패함
    # ("DistributedDataParallel is not needed when a module doesn't have any parameter that requires a gradient")
    # → trainable param 없으면 DDP 건너뛰고 plain model 사용. .module 인터페이스는 wrapper로 유지.
    _has_trainable_vae = any(p.requires_grad for p in model.parameters())
    if _has_trainable_vae:
        model = DDP(
            model, device_ids=[rank], find_unused_parameters=args.find_unused_parameters
        )
    else:
        if global_rank == 0:
            logger.info("VAE has no trainable params → skipping DDP wrap (Stage 1.5 patchify-only mode)")
        # Wrapper that mimics DDP interface (.module attribute + forward delegation)
        class _NoDDPWrapper:
            def __init__(self, m): self.module = m
            def __call__(self, *args, **kwargs): return self.module(*args, **kwargs)
            def parameters(self, *a, **k): return self.module.parameters(*a, **k)
            def named_parameters(self, *a, **k): return self.module.named_parameters(*a, **k)
            def state_dict(self, *a, **k): return self.module.state_dict(*a, **k)
            def load_state_dict(self, *a, **k): return self.module.load_state_dict(*a, **k)
            def train(self, mode=True): self.module.train(mode); return self
            def eval(self): self.module.eval(); return self
            def to(self, *a, **k): self.module.to(*a, **k); return self
            @property
            def training(self): return self.module.training
        model = _NoDDPWrapper(model)
    disc = disc.to(rank)
    disc = DDP(
        disc, device_ids=[rank], find_unused_parameters=args.find_unused_parameters
    )

    # Load dataset
    dataset = TrainVideoDataset(
        args.video_path,
        sequence_length=args.num_frames,
        resolution=args.resolution,
        sample_rate=args.sample_rate,
        dynamic_sample=args.dynamic_sample,
        cache_file="idx.pkl",
        is_main_process=global_rank == 0,
    )
    ddp_sampler = CustomDistributedSampler(dataset)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=ddp_sampler,
        pin_memory=True,
        num_workers=args.dataset_num_worker,
    )
    val_dataset = ValidVideoDataset(
        real_video_dir=args.eval_video_path,
        num_frames=args.eval_num_frames,
        sample_rate=args.eval_sample_rate,
        crop_size=args.eval_resolution,
        resolution=args.eval_resolution,
    )
    indices = range(args.eval_subset_size)
    val_dataset = Subset(val_dataset, indices=indices)
    val_sampler = CustomDistributedSampler(val_dataset)
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        sampler=val_sampler,
        pin_memory=True,
    )

    # [NEW - oliviaa] Additional eval dataloaders for higher resolutions
    # --eval_resolutions_hd: comma-separated list e.g. "512x512,480x832"
    hd_val_dataloaders = []  # list of (name_tag, dataloader)
    if getattr(args, 'eval_resolutions_hd', None):
        for res_str in args.eval_resolutions_hd.split(','):
            res_str = res_str.strip()
            if 'x' in res_str:
                h, w = map(int, res_str.split('x'))
                res = (h, w)
                name_tag = f"{h}x{w}"
            else:
                res = int(res_str)
                name_tag = str(res)
            hd_bs = max(1, args.eval_batch_size // 4)  # 고해상도는 batch 줄임
            hd_dataset = ValidVideoDataset(
                real_video_dir=args.eval_video_path,
                num_frames=args.eval_num_frames,
                sample_rate=args.eval_sample_rate,
                crop_size=res,
                resolution=res,
            )
            hd_subset = Subset(hd_dataset, indices=range(args.eval_subset_size))
            hd_sampler = CustomDistributedSampler(hd_subset)
            hd_loader = DataLoader(hd_subset, batch_size=hd_bs, sampler=hd_sampler, pin_memory=True)
            hd_val_dataloaders.append((name_tag, hd_loader))

    # [MODIFIED - oliviaa/dit_align] Optimizer — VAE + patchify 별도 param group.
    # model.module = GeopriorDiTAlignModel(vae, student_patchify)
    vae_module = model.module.vae
    patchify_module = student_patchify  # DDP 밖에서 별도 관리 (None if no align)

    vae_params = [p for p in vae_module.parameters() if p.requires_grad]
    patchify_params = list(patchify_module.parameters()) if patchify_module is not None else []

    # modules_to_train: set_train/set_eval 에서 사용
    if getattr(args, 'unfreeze_encoder', False):
        enc_module = vae_module.encoder
    else:
        enc_module = vae_module.encoder.add_downsamples
    if getattr(args, 'unfreeze_decoder', False):
        modules_to_train = [enc_module, vae_module.decoder]
    else:
        modules_to_train = [enc_module, vae_module.decoder.add_upsamples]
    if patchify_module is not None:
        modules_to_train.append(patchify_module)
    if getattr(args, 'expand_encoder_head', False):
        modules_to_train += [vae_module.encoder.head, vae_module.conv1]

    param_groups = [{'params': vae_params, 'lr': args.lr}]
    if patchify_params:
        param_groups.append({'params': patchify_params, 'lr': args.patchify_lr})
    # [NEW - oliviaa] Teacher DiT LoRA param group (별도 LR)
    if args.align_weight > 0 and args.teacher_lora_target_modules and dit is not None:
        lora_params = [p for n, p in dit.named_parameters() if p.requires_grad and "lora_" in n]
        if lora_params:
            param_groups.append({'params': lora_params, 'lr': args.teacher_lora_lr})
            logger.info(f"Added teacher LoRA param group: {len(lora_params)} tensors, lr={args.teacher_lora_lr}")
    gen_optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    disc_optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, disc.module.discriminator.parameters()), lr=args.lr, weight_decay=0.01
    )

    # AMP scaler
    scaler = torch.cuda.amp.GradScaler()
    disc_scaler = torch.cuda.amp.GradScaler()  # [NEW] disc 용 별도 scaler (accum과 충돌 방지)
    precision = torch.bfloat16
    if args.mix_precision == "fp16":
        precision = torch.float16
    elif args.mix_precision == "fp32":
        precision = torch.float32
    print(precision)
    
    # Load from checkpoint
    start_epoch = 0
    current_step = 0
    if args.resume_from_checkpoint:
        if not os.path.isfile(args.resume_from_checkpoint):
            raise Exception(
                f"Make sure `{args.resume_from_checkpoint}` is a ckpt file."
            )
        checkpoint = torch.load(args.resume_from_checkpoint, map_location="cpu")
        model.module.load_state_dict(checkpoint["state_dict"]["gen_model"], strict=False)
        # [FIX - oliviaa] decoder_only ckpt는 student_patchify가 빈 dict {}로 저장돼 있음 (align_weight=0).
        # 빈 dict로 strict load 시 "Missing keys" 에러 → 비어있으면 skip하고 fresh init 사용.
        _stu_pe_state = checkpoint["state_dict"].get("student_patchify")
        if _stu_pe_state and student_patchify is not None:
            student_patchify.load_state_dict(_stu_pe_state)
            logger.info(f"Loaded student_patchify from resume ckpt ({len(_stu_pe_state)} keys)")
        elif student_patchify is not None:
            logger.info("student_patchify state empty in resume ckpt → using fresh init")
        disc.module.load_state_dict(checkpoint["state_dict"]["dics_model"])
        # [NEW - oliviaa] Restore teacher DiT LoRA state if present
        _lora_state = checkpoint["state_dict"].get("teacher_dit_lora")
        if _lora_state and args.teacher_lora_target_modules and dit is not None:
            missing, unexpected = dit.load_state_dict(_lora_state, strict=False)
            logger.info(f"Loaded teacher_dit_lora from resume ckpt ({len(_lora_state)} keys, "
                        f"missing={len(missing)}, unexpected={len(unexpected)})")
        scaler.load_state_dict(checkpoint["scaler_state"])
        # [NEW - oliviaa] trainable params가 바뀐 경우 optimizer state 크기 불일치 → skip
        try:
            gen_optimizer.load_state_dict(checkpoint["optimizer_state"]["gen_optimizer"])
            disc_optimizer.load_state_dict(checkpoint["optimizer_state"]["disc_optimizer"])
        except (ValueError, KeyError) as e:
            logger.warning(f"Optimizer state 로드 스킵 (trainable params 변경으로 인한 불일치): {e}")
        ddp_sampler.load_state_dict(checkpoint["sampler_state"])
        start_epoch = checkpoint["sampler_state"]["epoch"]
        current_step = checkpoint["current_step"]
        logger.info(
            f"Checkpoint loaded from {args.resume_from_checkpoint}, starting from epoch {start_epoch} step {current_step}"
        )

    if args.ema:
        logger.warning(f"Start with EMA. EMA decay = {args.ema_decay}.")
        ema = EMA(model, args.ema_decay)
        ema.register()
        if args.resume_from_checkpoint and checkpoint.get("ema_state_dict"):
            _ema_sd = checkpoint["ema_state_dict"]
            for name, param in model.named_parameters():
                if name in _ema_sd:
                    ema.shadow[name] = _ema_sd[name].to(dtype=param.dtype, device=param.device)
            logger.info(f"EMA state loaded from checkpoint ({len(ema.shadow)} params, cast to model dtype)")

    # [NEW - oliviaa] GAN adaptive weight용 last_layer 결정
    # [MODIFIED - oliviaa/dit_align] model.module = GeopriorDiTAlignModel → .vae 경유
    if args.gan_last_layer == "add_upsamples":
        gan_last_layer = model.module.vae.decoder.add_upsamples[-1][-1].resample[-1].weight
        logger.info(f"GAN last_layer: decoder.add_upsamples[-1][-1].resample[-1] (trainable)")
    else:
        gan_last_layer = model.module.vae.decoder.head[-1].weight
        logger.info(f"GAN last_layer: decoder.head[-1] (default)")

    # [NEW - oliviaa/dit_align] Alignment adaptive weight 용 last_layer — encoder 마지막 conv
    align_last_layer = model.module.vae.encoder.head[-1].weight
    if global_rank == 0:
        logger.info(f"Align adaptive weight last_layer: encoder.head[-1]")
    # [NEW - oliviaa] encoder.head[-1] 의 output tensor 캡쳐용 forward hook
    # (compute_adaptive_weight 가 output 위치 ratio 도 측정하도록 — logging only)
    # 주의: main encoder 는 1 step 에 여러 번 호출됨
    #  - student VAE forward (grad-on, temporal chunk 별로 N회)
    #  - I2V 첫프레임 image_z_cat 인코딩 (no_grad, line 1543)
    # → grad-on chunk 만 누적했다가 compute_adaptive_weight 직전에 스냅샷.
    _captured_head_outs = []
    _capture_counter = {'n': 0}
    def _capture_head_output(_m, _inp, out):
        _capture_counter['n'] += 1
        if _capture_counter['n'] <= 5:  # 처음 5번만 출력 (디버그)
            print(f"[HOOK] capture #{_capture_counter['n']}: requires_grad={out.requires_grad}, "
                  f"grad_fn={'yes' if out.grad_fn is not None else 'no'}, shape={tuple(out.shape)}", flush=True)
        if out.requires_grad:
            _captured_head_outs.append(out)
    model.module.vae.encoder.head[-1].register_forward_hook(_capture_head_output)
    # weight 의 requires_grad 도 확인
    print(f"[INIT] encoder.head[-1].weight.requires_grad={model.module.vae.encoder.head[-1].weight.requires_grad}", flush=True)

    # Training loop
    logger.info("Prepared!")
    dist.barrier()
    if global_rank == 0:
        logger.info(f"=== Model Params ===")
        logger.info(f"Generator:\t\t{total_params(model.module)}M")
        logger.info(f"\t- Encoder:\t{total_params(model.module.vae.encoder):d}M")
        logger.info(f"\t- Decoder:\t{total_params(model.module.vae.decoder):d}M")
        if student_patchify is not None:
            logger.info(f"\t- Patchify:\t{total_params(student_patchify):d}M")
        logger.info(f"Discriminator:\t{total_params(disc.module):d}M")
        logger.info(f"===========")
        logger.info(f"Precision is set to: {args.mix_precision}!")
        logger.info("Start training!")

    # Training Bar
    bar_desc = ""
    bar = None
    if global_rank == 0:
        max_steps = (
            args.epochs * len(dataloader) if args.max_steps is None else args.max_steps
        )
        bar = tqdm.tqdm(total=max_steps, desc=bar_desc.format(current_epoch=0, loss=0))
        bar.update(current_step)
        bar_desc = "E{current_epoch} gen:{gen_loss} disc:{disc_loss} rec:{rec_loss} nll:{nll_loss} kl:{kl_loss} std:{latents_std}"
        logger.warning("Training Details: ")
        logger.warning(f" Max steps: {max_steps}")
        logger.warning(f" Dataset Samples: {len(dataloader)}")
        logger.warning(
            f" Total Batch Size: {args.batch_size} * {os.environ['WORLD_SIZE']}"
        )
    dist.barrier()

    # Training Loop
    num_epochs = args.epochs

    # [Modified - oliviaa] progress bar에 주요 메트릭 표시
    last_metrics = {"gen_loss": "-", "disc_loss": "-", "rec_loss": "-", "nll_loss": "-", "kl_loss": "-", "latents_std": "-"}

    def update_bar(bar):
        if global_rank == 0:
            bar.desc = bar_desc.format(current_epoch=epoch, **last_metrics)
            bar.update()

    # [NEW - oliviaa] LPIPS 모델을 학습 루프 전에 한 번만 생성.
    # 기존에는 valid() 내부에서 매번 생성 → EMA 있을 때 eval step당 2회 할당 → OOM.
    shared_lpips_model = None
    if args.eval_lpips:
        shared_lpips_model = lpips.LPIPS(net="alex", spatial=True)
        shared_lpips_model.to(rank)
        shared_lpips_model = DDP(shared_lpips_model, device_ids=[rank])
        shared_lpips_model.requires_grad_(False)
        shared_lpips_model.eval()

    # [NEW] grad accumulation 용 변수 초기화
    _accum = getattr(args, 'grad_accum_steps', 1)
    _loss_accum = {"g_loss": 0.0, "rec_loss": 0.0, "kl_loss": 0.0, "nll_loss": 0.0,
                   "align_loss": 0.0, "total_loss": 0.0, "align_w_adaptive": 0.0, "align_w_unclamped": 0.0}
    optimizer_step = 0

    if global_rank == 0:
        torch.cuda.empty_cache()
        _mem_train_start = torch.cuda.memory_allocated(rank) / 1e9
        _mem_train_reserved = torch.cuda.memory_reserved(rank) / 1e9
        logger.info(f"GPU {rank} memory at training start: allocated={_mem_train_start:.2f}GB, reserved={_mem_train_reserved:.2f}GB")

    for epoch in range(num_epochs):
        gen_optimizer.zero_grad()
        set_train(modules_to_train)
        ddp_sampler.set_epoch(epoch)  # Shuffle data at every epoch
        for batch_idx, batch in enumerate(dataloader):
            # [FIX - oliviaa] max_steps 도달 시 조기 종료
            if args.max_steps is not None and current_step >= args.max_steps:
                break
            inputs = batch["video"].to(rank)

            # [DEBUG] per-step memory logging
            if global_rank == 0:
                torch.cuda.reset_peak_memory_stats(rank)
                _mem_step_start = torch.cuda.memory_allocated(rank) / 1e9
                logger.info(f"[mem] step {current_step} start: allocated={_mem_step_start:.2f}GB")

            if (
                current_step % 2 == 1
                and current_step >= disc.module.discriminator_iter_start
            ):
                set_modules_requires_grad(modules_to_train, False)
                step_gen = False
                step_dis = True
            else:
                set_modules_requires_grad(modules_to_train, True)
                step_gen = True
                step_dis = False

            assert (
                step_gen or step_dis
            ), "You should backward either Gen or Dis in a step."

            with torch.cuda.amp.autocast(dtype=precision):
                # [MODIFIED - oliviaa/dit_align] GeopriorDiTAlignModel.forward() → 4-tuple
                recon, mu, log_var, z_cat = model(inputs)
                posterior = DiagonalGaussianDistribution(torch.cat([mu, log_var], dim=1))
                wavelet_coeffs = None

            # Generator Step
            if step_gen:
                with torch.cuda.amp.autocast(dtype=precision):
                    g_loss, g_log = disc(
                        inputs,
                        recon,
                        posterior,
                        optimizer_idx=0,
                        global_step=optimizer_step,
                        last_layer=gan_last_layer,
                        wavelet_coeffs=wavelet_coeffs,
                        split="train",
                    )

                # ─── [NEW - oliviaa/dit_align] DiT dual-branch alignment ───
                align_loss = torch.tensor(0.0, device=rank)
                align_per_layer = {}
                if args.align_weight > 0:
                    _align_bs = args.align_batch_size if args.align_batch_size > 0 else inputs.shape[0]
                    _align_bs = min(_align_bs, inputs.shape[0])
                    inputs_align = inputs[:_align_bs]
                    z_cat_align = z_cat[:_align_bs]
                    with torch.cuda.amp.autocast(dtype=precision):
                        # Timestep 샘플링
                        if args.dit_timestep_mode == 'random':
                            tidx = random.randint(0, len(scheduler.timesteps) - 1)
                        else:
                            # fixed: 미리 정한 timestep 순환
                            _fixed_ts = [int(x) for x in args.dit_fixed_timesteps.split(",")]
                            tidx = _fixed_ts[current_step % len(_fixed_ts)]
                        timestep = scheduler.timesteps[tidx]
                        t_tensor = torch.tensor([timestep], device=rank, dtype=precision)

                        # Branch 1: Teacher (no_grad)
                        # pretrained Wan VAE encode → noisy → teacher patchify → blocks
                        with torch.no_grad():
                            # [FIX - oliviaa] VAE encode list API: sample 별로 encode → cat.
                            # probing 코드와 동일한 패턴 (encode([tensor])[0]).
                            z_ref_list = []
                            for i in range(_align_bs):
                                z_i = dit_pipe.vae.encode(
                                    [inputs_align[i].to(dtype=precision)], device=rank, tiled=True
                                )[0].unsqueeze(0)
                                z_ref_list.append(z_i)
                            z_ref = torch.cat(z_ref_list, dim=0).to(device=rank, dtype=precision)
                            noise_ref = torch.randn_like(z_ref)
                            noisy_ref = scheduler.add_noise(z_ref, noise_ref, timestep)

                            # I2V conditioning at z_ref resolution
                            h_ref, w_ref = z_ref.shape[3] * 8, z_ref.shape[4] * 8
                            # prepare_y per sample (different images)
                            from video_utils import tensor_to_video
                            ys_ref = []
                            clips_ref = []
                            for i in range(_align_bs):
                                first_frame = inputs_align[i, :, 0]  # (3, H, W)
                                first_np = ((first_frame * 0.5 + 0.5).clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
                                pil_img = Image.fromarray(first_np)
                                ys_ref.append(prepare_y(dit_pipe, pil_img, inputs_align.shape[2], h_ref, w_ref))
                                clips_ref.append(prepare_clip_feature(dit_pipe, pil_img, h_ref, w_ref))
                            y_ref = torch.cat(ys_ref, dim=0).to(device=rank, dtype=precision)
                            clip_ref = torch.cat(clips_ref, dim=0).to(device=rank, dtype=precision)

                            # Teacher forward: patchify → blocks
                            x_ref = torch.cat([noisy_ref, y_ref], dim=1)
                            x_ref = dit.patch_embedding(x_ref)
                            f_r, h_r, w_r = x_ref.shape[2:]
                            x_ref = rearrange(x_ref, 'b c f h w -> b (f h w) c').contiguous()

                            # Time + text embeddings
                            t_emb = dit.time_embedding(
                                sinusoidal_embedding_1d(dit.freq_dim, t_tensor).to(precision))
                            t_mod = dit.time_projection(t_emb).unflatten(1, (6, dit.dim))
                            # Text context: T5 cache / per-batch caption / null prompt
                            if _use_t5_cache:
                                video_paths = batch.get("video_path", [""] * inputs.shape[0])[:_align_bs]
                                text_contexts = []
                                for p in video_paths:
                                    cached = t5_cache.get(p, None)
                                    if cached is not None:
                                        # Pad to null_context seq_len
                                        pad_len = null_context.shape[1] - cached.shape[0]
                                        if pad_len > 0:
                                            cached = torch.cat([cached, torch.zeros(pad_len, cached.shape[1])], dim=0)
                                        text_contexts.append(cached.unsqueeze(0))
                                    else:
                                        text_contexts.append(null_context.cpu())
                                text_ctx = torch.cat(text_contexts, dim=0).to(device=rank, dtype=precision)
                            elif _use_caption:
                                captions = [caption_map.get(p, "") for p in batch.get("video_path", [""] * inputs.shape[0])[:_align_bs]]
                                text_contexts = []
                                for cap in captions:
                                    ids, mask = dit_pipe.tokenizer(cap, return_mask=True, add_special_tokens=True)
                                    ids, mask = ids.to(rank), mask.to(rank)
                                    seq_lens = mask.gt(0).sum(dim=1).long()
                                    tc = dit_pipe.text_encoder(ids, mask)
                                    for i, v in enumerate(seq_lens):
                                        tc[:, v:] = 0
                                    text_contexts.append(tc)
                                text_ctx = torch.cat(text_contexts, dim=0).to(dtype=precision)
                            else:
                                text_ctx = null_context.expand(_align_bs, -1, -1)
                            context = dit.text_embedding(text_ctx)
                            clip_emb = dit.img_emb(clip_ref)
                            context = torch.cat([clip_emb, context], dim=1)

                            freqs_ref = torch.cat([
                                dit.freqs[0][:f_r].view(f_r,1,1,-1).expand(f_r,h_r,w_r,-1),
                                dit.freqs[1][:h_r].view(1,h_r,1,-1).expand(f_r,h_r,w_r,-1),
                                dit.freqs[2][:w_r].view(1,1,w_r,-1).expand(f_r,h_r,w_r,-1),
                            ], dim=-1).reshape(f_r*h_r*w_r, 1, -1).to(rank)

                            features_ref = []
                            # [NEW] patchify 직후 feature (block 0 입력)
                            if args.align_after_patchify:
                                features_ref.append(x_ref.detach().cpu())
                            for _bi, block in enumerate(dit.blocks):
                                if _bi not in _align_block_set:
                                    continue
                                if _dit_offload:
                                    block.to(rank)
                                x_ref = block(x_ref, context, t_mod, freqs_ref)
                                features_ref.append(x_ref.detach().cpu())
                                if _dit_offload:
                                    block.to('cpu')
                                elif _dit_fsdp2:
                                    from torch.distributed._composable.fsdp import _fsdp_state
                                    state = _fsdp_state._get_module_fsdp_state(block)
                                    if state and state._fsdp_param_group:
                                        state._fsdp_param_group.reshard()
                            # [DEBUG] memory after teacher forward
                            if global_rank == 0:
                                _mem_teacher = torch.cuda.memory_allocated(rank) / 1e9
                                logger.info(f"[mem] step {current_step} after teacher forward: allocated={_mem_teacher:.2f}GB")

                        # Branch 2: Student (grad flows through patchify → z_cat → encoder)
                        noise_cat = torch.randn_like(z_cat_align)
                        noisy_cat = scheduler.add_noise(z_cat_align, noise_cat, timestep)
                        if global_rank == 0 and current_step % args.log_steps == 0:
                            noisy_cat.retain_grad()
                            z_cat_align.retain_grad()

                        # I2V conditioning: geoprior VAE encode(48ch) + mask(8ch)
                        B_align, _, T_lat, H_lat, W_lat = z_cat_align.shape
                        tf_stu = 8  # geoprior VAE temporal factor
                        num_frames = inputs_align.shape[2]  # actual pixel frames (e.g., 17)
                        with torch.no_grad():
                            # image conditioning: encode first frame with geoprior VAE → 48ch
                            img_input = torch.zeros_like(inputs_align)
                            img_input[:, :, 0:1] = inputs_align[:, :, 0:1]
                            mu_img, _ = model.module.vae.encode(img_input, scale=None)
                            # [NEW - oliviaa] 변종 B: image_z_main도 정규화 (alignment 경로 일관성)
                            mu_img = model.module._norm_zmain(mu_img)
                            z_prior_img = model.module.vae._encode_prior(img_input)
                            z_prior_img = model.module._norm_zprior(z_prior_img)
                            image_z_cat = torch.cat([mu_img, z_prior_img], dim=1)  # (B_align, 48, T_lat, H_lat, W_lat)

                            # mask_main: tf=8, Wan causal 1+tf*k 구조
                            msk_main = torch.ones(B_align, num_frames, H_lat, W_lat, device=rank)
                            msk_main[:, 1:] = 0
                            msk_main = torch.cat([msk_main[:, 0:1].repeat(1, tf_stu, 1, 1), msk_main[:, 1:]], dim=1)
                            msk_main = msk_main.view(B_align, msk_main.shape[1] // tf_stu, tf_stu, H_lat, W_lat)
                            msk_main = msk_main.transpose(1, 2)  # (B_align, 8, T_lat, H_lat, W_lat)
                            msk_main = msk_main.to(dtype=precision)

                            if args.mask_mode == 'dual12':
                                # mask_prior: tf=4, prior encoder 기준 (pretrained 호환)
                                tf_prior = 4
                                num_frames_prior = (num_frames + 1) // 2  # avg_pool3d 후 프레임 수
                                msk_prior = torch.ones(B_align, num_frames_prior, H_lat, W_lat, device=rank)
                                msk_prior[:, 1:] = 0
                                msk_prior = torch.cat([msk_prior[:, 0:1].repeat(1, tf_prior, 1, 1), msk_prior[:, 1:]], dim=1)
                                msk_prior = msk_prior.view(B_align, msk_prior.shape[1] // tf_prior, tf_prior, H_lat, W_lat)
                                msk_prior = msk_prior.transpose(1, 2)  # (B_align, 4, T_lat, H_lat, W_lat)
                                msk_prior = msk_prior.to(dtype=precision)

                        if args.mask_mode == 'dual12':
                            # [noisy_z_cat(48) | mask_main(8) | mask_prior(4) | image_z_cat(48)] = 108ch
                            x_stu = torch.cat([noisy_cat, msk_main, msk_prior, image_z_cat], dim=1)
                        else:
                            # [noisy_z_cat(48) | mask(8) | image_z_cat(48)] = 104ch
                            x_stu = torch.cat([noisy_cat, msk_main, image_z_cat], dim=1)
                        if global_rank == 0 and current_step % args.log_steps == 0:
                            x_stu.retain_grad()  # input grad 확인용
                        x_stu = student_patchify(x_stu)
                        if global_rank == 0 and current_step % args.log_steps == 0:
                            x_stu.retain_grad()  # output grad 확인용
                            _patchify_output_ref = x_stu
                        f_s, h_s, w_s = x_stu.shape[2:]
                        x_stu = rearrange(x_stu, 'b c f h w -> b (f h w) c').contiguous()

                        # Student uses same t_mod, context as teacher
                        freqs_stu = torch.cat([
                            dit.freqs[0][:f_s].view(f_s,1,1,-1).expand(f_s,h_s,w_s,-1),
                            dit.freqs[1][:h_s].view(1,h_s,1,-1).expand(f_s,h_s,w_s,-1),
                            dit.freqs[2][:w_s].view(1,1,w_s,-1).expand(f_s,h_s,w_s,-1),
                        ], dim=-1).reshape(f_s*h_s*w_s, 1, -1).to(rank)

                        features_stu = []
                        # [NEW] patchify 직후 feature (block 0 입력)
                        if args.align_after_patchify:
                            features_stu.append(x_stu)
                        _use_gc = getattr(args, 'use_grad_checkpoint', False)  # FSDP에서도 사용 가능 (unshard 상태)
                        for bi, block in enumerate(dit.blocks):
                            if bi not in _align_block_set:
                                continue
                            if _dit_offload:
                                x_stu = CPUOffloadBlock.apply(x_stu, block, rank, context, t_mod, freqs_stu)
                            elif _use_gc and bi < args.grad_checkpoint_num_blocks:
                                x_stu = gradient_checkpoint_forward(
                                    block, True, False, x_stu, context, t_mod, freqs_stu)
                            else:
                                x_stu = block(x_stu, context, t_mod, freqs_stu)
                            features_stu.append(x_stu)

                        # [DEBUG] memory after student forward
                        if global_rank == 0:
                            _mem_student = torch.cuda.memory_allocated(rank) / 1e9
                            logger.info(f"[mem] step {current_step} after student forward: allocated={_mem_student:.2f}GB")

                        align_loss, align_per_layer = compute_alignment_loss(
                            features_stu, features_ref,
                            grid_stu=(f_s, h_s, w_s), grid_ref=(f_r, h_r, w_r),
                            loss_type=args.align_loss_type,
                            selected_layers=[int(x) for x in args.align_layers.split(",")] if args.align_layers != "all" else None,
                            agg=args.align_agg,
                        )

                # Total loss = AE + alignment
                # [NEW - oliviaa] single-backward 모드: _AdaptiveWeightingFn 이 model forward 안에서
                # z_main 을 split 했으므로 backward 가 자동으로 ratio scaling 적용. compute_adaptive_weight 호출 불필요.
                if getattr(args, 'use_single_backward_adaptive', False) and args.align_weight > 0 and align_loss.item() > 0:
                    _captured_head_outs.clear()  # hook 누적 청소만
                    # Function 이 backward 에서 grad_y *= alpha * ratio 적용. loss 식에선 그냥 더하면 됨.
                    total_loss = g_loss + align_loss
                    # 진단용: Function 이 마지막 backward 에서 기록한 ratio/c (값은 직전 step 의 것)
                    _last_ratio_t = _AdaptiveWeightingFn._last_ratio
                    _last_c_t = _AdaptiveWeightingFn._last_c
                    w_adaptive = (_last_c_t.float().detach().cpu() if _last_c_t is not None else torch.tensor(args.align_weight))
                    w_unclamped = (_last_ratio_t.float().detach().cpu() if _last_ratio_t is not None else torch.tensor(1.0))
                    w_at_output = w_unclamped
                elif args.align_adaptive_weight and args.align_weight > 0 and align_loss.item() > 0:
                    # [NEW - oliviaa] grad-on encoder.head outputs (student VAE chunk 별)
                    _head_chunks = list(_captured_head_outs)
                    _captured_head_outs.clear()
                    w_adaptive, w_unclamped, w_at_output = compute_adaptive_weight(
                        g_loss, align_loss, align_last_layer,
                        max_weight=args.adaptive_max_weight,
                        last_layer_output=_head_chunks)
                    total_loss = g_loss + args.align_weight * w_adaptive * align_loss
                else:
                    w_adaptive = torch.tensor(1.0)
                    w_unclamped = torch.tensor(1.0)
                    w_at_output = None
                    _captured_head_outs.clear()
                    total_loss = g_loss + args.align_weight * align_loss

                # [NEW - oliviaa/dit_align] gradient accumulation 지원
                scaled_loss = scaler.scale(total_loss / _accum)
                # [NEW] DDP no_sync: 중간 accum step 에서는 gradient sync 생략 → 통신 overhead 절감
                # current_step 은 0 부터 시작, backward 후 증가 → (current_step + 1) 패턴으로 off-by-one 방지
                _is_accum_step = (current_step + 1) % _accum == 0
                # [DEBUG] memory before backward
                if global_rank == 0:
                    _mem_pre_bwd = torch.cuda.memory_allocated(rank) / 1e9
                    logger.info(f"[mem] step {current_step} pre-backward: allocated={_mem_pre_bwd:.2f}GB")

                if _accum > 1 and not _is_accum_step:
                    with model.no_sync():
                        scaled_loss.backward()
                else:
                    scaled_loss.backward()

                # [DEBUG] memory after backward
                if global_rank == 0:
                    _mem_post_bwd = torch.cuda.memory_allocated(rank) / 1e9
                    _mem_peak = torch.cuda.max_memory_allocated(rank) / 1e9
                    logger.info(f"[mem] step {current_step} post-backward: allocated={_mem_post_bwd:.2f}GB, peak={_mem_peak:.2f}GB")

                # accumulation 완료 시에만 optimizer step
                if _is_accum_step:
                    # [FIX - oliviaa] student_patchify 는 DDP 밖이라 gradient 수동 sync
                    if dist.get_world_size() > 1 and student_patchify is not None:
                        for p in student_patchify.parameters():
                            if p.grad is not None:
                                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

                    # [NEW - oliviaa] gradient clipping + norm 로깅
                    scaler.unscale_(gen_optimizer)
                    _max_grad_norm = getattr(args, 'max_grad_norm', 0.0)
                    if _max_grad_norm > 0:
                        _all_params = list(model.parameters())
                        if student_patchify is not None:
                            _all_params += list(student_patchify.parameters())
                        torch.nn.utils.clip_grad_norm_(_all_params, _max_grad_norm)
                    if global_rank == 0 and current_step % args.log_steps == 0:
                        def _grad_norm(params):
                            grads = [p.grad for p in params if p.grad is not None]
                            if not grads:
                                return 0.0
                            return torch.cat([g.flatten() for g in grads]).norm().item()

                        _grad_log = {
                            "grad/encoder": _grad_norm(vae_module.encoder.parameters()),
                            "grad/decoder": _grad_norm(vae_module.decoder.parameters()),
                            "grad/conv1": _grad_norm(vae_module.conv1.parameters()),
                        }
                        if student_patchify is not None and student_patchify.weight.grad is not None:
                            _grad_log["grad/patchify_pretrained"] = torch.cat([student_patchify.weight.grad[:, 32:48], student_patchify.weight.grad[:, -16:]], dim=1).norm().item()
                            _grad_log["grad/patchify_added"] = torch.cat([student_patchify.weight.grad[:, :32], student_patchify.weight.grad[:, 48:-16]], dim=1).norm().item()
                            _grad_log["grad/patchify_ratio"] = (torch.cat([student_patchify.weight.grad[:, :32], student_patchify.weight.grad[:, 48:-16]], dim=1).norm() / (torch.cat([student_patchify.weight.grad[:, 32:48], student_patchify.weight.grad[:, -16:]], dim=1).norm() + 1e-10)).item()
                        if 'noisy_cat' in dir() and hasattr(noisy_cat, 'grad') and noisy_cat.grad is not None:
                            _grad_log["grad/input_z_main"] = noisy_cat.grad[:, :32].norm().item()
                            _grad_log["grad/input_z_prior"] = noisy_cat.grad[:, 32:48].norm().item()
                            _grad_log["grad/input_ratio"] = (noisy_cat.grad[:, :32].norm() / (noisy_cat.grad[:, 32:48].norm() + 1e-10)).item()
                        if 'z_cat_align' in dir() and hasattr(z_cat_align, 'grad') and z_cat_align.grad is not None:
                            _grad_log["grad/zcat_z_main"] = z_cat_align.grad[:, :32].norm().item()
                            _grad_log["grad/zcat_z_prior"] = z_cat_align.grad[:, 32:48].norm().item()
                        elif hasattr(z_cat, 'grad') and z_cat.grad is not None:
                            _grad_log["grad/zcat_z_main"] = z_cat.grad[:, :32].norm().item()
                            _grad_log["grad/zcat_z_prior"] = z_cat.grad[:, 32:48].norm().item()
                        if '_patchify_output_ref' in dir() and hasattr(_patchify_output_ref, 'grad') and _patchify_output_ref.grad is not None:
                            _grad_log["grad/patchify_output"] = _patchify_output_ref.grad.norm().item()
                        wandb.log(_grad_log, step=optimizer_step)

                    scaler.step(gen_optimizer)
                    scaler.update()
                    gen_optimizer.zero_grad()
                    if args.ema:
                        ema.update()
                # [NEW] grad accumulation: loss 누적 (accum>1 일 때)
                if _accum > 1:
                    _loss_accum["g_loss"] += g_loss.item() / _accum
                    _loss_accum["rec_loss"] += g_log['train/rec_loss'] / _accum
                    _loss_accum["kl_loss"] += g_log['train/kl_loss'] / _accum
                    _loss_accum["nll_loss"] += g_log['train/nll_loss'] / _accum
                    _loss_accum["align_loss"] += align_loss.item() / _accum
                    _loss_accum["total_loss"] += total_loss.item() / _accum
                    _loss_accum["align_w_adaptive"] = w_adaptive.item()
                    _loss_accum["align_w_unclamped"] = w_unclamped.item()
                    # [NEW - oliviaa] output 위치 측정값 로깅용
                    _loss_accum["align_w_at_output"] = w_at_output.item() if w_at_output is not None else 0.0

                # accum=1 이면 매 step 로깅, accum>1 이면 optimizer step 시에만 로깅
                _should_log = global_rank == 0 and current_step % args.log_steps == 0
                if _accum > 1:
                    _should_log = _should_log and _is_accum_step

                if _should_log:
                    if _accum > 1:
                        _gl = _loss_accum["g_loss"]
                        _rl = _loss_accum["rec_loss"]
                        _kl = _loss_accum["kl_loss"]
                        _nl = _loss_accum["nll_loss"]
                        _al = _loss_accum["align_loss"]
                        _tl = _loss_accum["total_loss"]
                        _aw = _loss_accum["align_w_adaptive"]
                    else:
                        _gl = g_loss.item()
                        _rl = g_log['train/rec_loss']
                        _kl = g_log['train/kl_loss']
                        _nl = g_log['train/nll_loss']
                        _al = align_loss.item()
                        _tl = total_loss.item()
                        _aw = w_adaptive.item()

                    latents_std = posterior.sample().std().item()
                    last_metrics["gen_loss"] = f"{_gl:.4f}"
                    last_metrics["rec_loss"] = f"{_rl:.4f}"
                    last_metrics["nll_loss"] = f"{_nl:.4f}"
                    last_metrics["kl_loss"] = f"{_kl:.6f}"
                    last_metrics["latents_std"] = f"{latents_std:.4f}"
                    wandb.log({"train/generator_loss": _gl}, step=optimizer_step)
                    wandb.log({"train/rec_loss": _rl}, step=optimizer_step)
                    wandb.log({"train/kl_loss": _kl}, step=optimizer_step)
                    wandb.log({"train/nll_loss": _nl}, step=optimizer_step)
                    wandb.log({"train/latents_std": latents_std}, step=optimizer_step)
                    wandb.log({"train/g_loss": g_log.get('train/g_loss', 0)}, step=optimizer_step)
                    wandb.log({"train/d_weight": g_log.get('train/d_weight', 0)}, step=optimizer_step)
                    if 'train/sb_loss' in g_log:
                        wandb.log({"train/sb_loss": g_log['train/sb_loss']}, step=optimizer_step)
                    if 'train/wl_loss' in g_log:
                        wandb.log({"train/wl_loss": g_log['train/wl_loss']}, step=optimizer_step)
                    wandb.log({"train/align_loss": _al}, step=optimizer_step)
                    wandb.log({"train/align_w_adaptive": _aw}, step=optimizer_step)
                    wandb.log({"train/align_w_unclamped": _loss_accum.get("align_w_unclamped", _aw)}, step=optimizer_step)
                    # [NEW - oliviaa] output 위치 측정 (logging only)
                    wandb.log({"train/align_w_at_output": _loss_accum.get("align_w_at_output", 0.0)}, step=optimizer_step)
                    wandb.log({"train/align_loss_weighted": (args.align_weight * _aw * _al)}, step=optimizer_step)
                    wandb.log({"train/total_loss": _tl}, step=optimizer_step)
                    for layer_name, layer_loss in align_per_layer.items():
                        wandb.log({f"train/align_layer/{layer_name}": layer_loss.item()}, step=optimizer_step)

                    # 누적 초기화
                    if _accum > 1:
                        for k in _loss_accum:
                            _loss_accum[k] = 0.0

            # Discriminator Step
            if step_dis:
                with torch.cuda.amp.autocast(dtype=precision):
                    d_loss, d_log = disc(
                        inputs,
                        recon,
                        posterior,
                        optimizer_idx=1,
                        global_step=optimizer_step,
                        last_layer=None,
                        split="train",
                    )
                # [NEW] disc 에도 accumulation 적용 (gen 과 동일 빈도로 update)
                disc_scaler.scale(d_loss / _accum).backward()
                if _is_accum_step:
                    disc_scaler.unscale_(disc_optimizer)
                    torch.nn.utils.clip_grad_norm_(disc.module.discriminator.parameters(), 1.0)
                    disc_scaler.step(disc_optimizer)
                    disc_scaler.update()
                    disc_optimizer.zero_grad()
                    if global_rank == 0 and current_step % args.log_steps == 0:
                        last_metrics["disc_loss"] = f"{d_loss.item():.4f}"
                        wandb.log(
                            {"train/discriminator_loss": d_loss.item()}, step=optimizer_step
                        )

            update_bar(bar)
            current_step += 1
            # [NEW] wandb step 을 optimizer step 기준으로 통일
            # accum=1 이면 current_step 과 동일, accum>1 이면 current_step // accum
            optimizer_step = current_step // _accum

            def valid_model(model, name="", dataloader=None):
                set_eval(modules_to_train)
                _loader = dataloader if dataloader is not None else val_dataloader
                # [NEW - oliviaa/dit_align] dit_pipe 를 valid() 에 주입
                valid._dit_pipe = dit_pipe
                psnr_list, lpips_list, video_log, z_main_vecs, z_prior_vecs, z_cat_vecs, z_ref_vecs = valid(
                    global_rank, rank, model, _loader, precision, args,
                    lpips_model=shared_lpips_model,
                )
                valid_psnr, valid_lpips, valid_video_log, drift_metrics = gather_valid_result(
                    psnr_list, lpips_list, video_log, rank, dist.get_world_size(),
                    z_main_vecs=z_main_vecs, z_prior_vecs=z_prior_vecs,
                )
                # [NEW - oliviaa/dit_align] z_cat vs z_ref alignment CKA
                align_metrics = None
                if z_cat_vecs and z_ref_vecs:
                    gathered_z_cat = [None for _ in range(dist.get_world_size())]
                    gathered_z_ref = [None for _ in range(dist.get_world_size())]
                    dist.all_gather_object(gathered_z_cat, torch.cat(z_cat_vecs, dim=0))
                    dist.all_gather_object(gathered_z_ref, torch.cat(z_ref_vecs, dim=0))
                    if rank == 0:
                        all_z_cat = torch.cat(gathered_z_cat, dim=0)
                        all_z_ref = torch.cat(gathered_z_ref, dim=0)
                        align_metrics = {
                            "cknna": compute_cknna(all_z_cat, all_z_ref, topk=10),
                            "linear_cka": compute_linear_cka(all_z_cat, all_z_ref),
                        }

                if global_rank == 0:
                    name = "_" + name if name != "" else name
                    wandb.log(
                        {
                            f"val{name}/recon": wandb.Video(
                                np.array(valid_video_log), fps=10
                            )
                        },
                        step=optimizer_step,
                    )
                    wandb.log({f"val{name}/psnr": valid_psnr}, step=optimizer_step)
                    wandb.log({f"val{name}/lpips": valid_lpips}, step=optimizer_step)
                    # z_main↔z_prior drift
                    if drift_metrics is not None:
                        wandb.log({f"val{name}/cknna_z_drift":      drift_metrics["cknna"]},      step=optimizer_step)
                        wandb.log({f"val{name}/linear_cka_z_drift": drift_metrics["linear_cka"]}, step=optimizer_step)
                        if drift_metrics["cosine_sim"] is not None:
                            wandb.log({f"val{name}/cosine_sim_z_drift": drift_metrics["cosine_sim"]}, step=optimizer_step)
                        cos_str = f"{drift_metrics['cosine_sim']:.4f}" if drift_metrics['cosine_sim'] is not None else "N/A (dim mismatch)"
                        logger.info(
                            f"val{name} drift — CKNNA: {drift_metrics['cknna']:.4f} | "
                            f"CKA: {drift_metrics['linear_cka']:.4f} | "
                            f"cos: {cos_str}"
                        )
                    # [NEW - oliviaa/dit_align] z_cat↔z_ref alignment metrics
                    if align_metrics is not None:
                        wandb.log({f"val{name}/cknna_z_align": align_metrics["cknna"]}, step=optimizer_step)
                        wandb.log({f"val{name}/linear_cka_z_align": align_metrics["linear_cka"]}, step=optimizer_step)
                        logger.info(
                            f"val{name} align — CKNNA: {align_metrics['cknna']:.4f} | "
                            f"CKA: {align_metrics['linear_cka']:.4f}"
                        )
                    logger.info(f"{name} Validation done.")

            # [NEW - oliviaa] --no_initial_eval 로 학습 초기 (optimizer_step ∈ {0, 1}) eval 끔.
            # optimizer_step==0 은 grad_accum 진행 중 micro-batch 마다 트리거되어서 매번 eval 돌게 됨 → 핵심 skip 대상.
            _is_initial_eval = (optimizer_step == 0 or optimizer_step == 1)
            _skip_initial = _is_initial_eval and getattr(args, 'no_initial_eval', False)
            if (optimizer_step % args.eval_steps == 0 or _is_initial_eval) and not _skip_initial:
                if global_rank == 0:
                    logger.info("Starting validation...")
                valid_model(model)
                if args.ema:
                    ema.apply_shadow()
                    valid_model(model, "ema")
                    ema.restore()
                # [NEW - oliviaa] HD resolution evals
                for _res_tag, _hd_loader in hd_val_dataloaders:
                    valid_model(model, _res_tag, dataloader=_hd_loader)
                    if args.ema:
                        ema.apply_shadow()
                        valid_model(model, f"ema_{_res_tag}", dataloader=_hd_loader)
                        ema.restore()

            # Checkpoint
            # [FIX - oliviaa] _is_accum_step 게이팅 추가
            # optimizer_step 은 _accum 개의 연속된 current_step 동안 동일 값 유지 → 게이팅 없으면
            # save_ckpt_step 경계에서 _accum 번 연속 저장됨 (예: accum=4 → checkpoint-N0,N1,N2,N3 4개 동일 파일).
            if _is_accum_step and optimizer_step % args.save_ckpt_step == 0 and global_rank == 0:
                file_path = save_checkpoint(
                    epoch,
                    current_step,
                    {
                        "gen_optimizer": gen_optimizer.state_dict(),
                        "disc_optimizer": disc_optimizer.state_dict(),
                    },
                    {
                        "gen_model": model.module.state_dict(),
                        "student_patchify": student_patchify.state_dict() if student_patchify is not None else {},
                        "dics_model": disc.module.state_dict(),
                        # [NEW - oliviaa] Teacher DiT LoRA state (only "lora_" keys)
                        "teacher_dit_lora": (
                            {n: v for n, v in dit.state_dict().items() if "lora_" in n}
                            if (args.teacher_lora_target_modules and dit is not None) else {}
                        ),
                    },
                    scaler.state_dict(),
                    ddp_sampler.state_dict(),
                    ckpt_dir,
                    f"checkpoint-{current_step}.ckpt",
                    ema_state_dict=ema.shadow if args.ema else {},
                )
                logger.info(f"Checkpoint has been saved to `{file_path}`.")

    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Distributed Training")
    # Exp setting
    parser.add_argument(
        "--exp_name", type=str, default="test", help="number of epochs to train"
    )
    parser.add_argument("--seed", type=int, default=1234, help="seed")
    # Training setting
    parser.add_argument(
        "--epochs", type=int, default=10, help="number of epochs to train"
    )
    parser.add_argument(
        "--max_steps", type=int, default=None, help="number of epochs to train"
    )
    parser.add_argument("--save_ckpt_step", type=int, default=1000, help="")
    parser.add_argument("--ckpt_dir", type=str, default="./results/", help="")
    parser.add_argument(
        "--batch_size", type=int, default=1, help="batch size for training"
    )
    parser.add_argument("--lr", type=float, default=1e-5, help="learning rate")
    parser.add_argument("--log_steps", type=int, default=5, help="log steps")
    # [Modified - oliviaa] 원본: OSP에서 encoder만 freeze하는 옵션. 현재는 --freeze_pretrained으로 대체.
    # 필요하면 나중에 재활용 가능하므로 남겨둠.
    parser.add_argument("--freeze_encoder", action="store_true", help="")
    parser.add_argument("--freeze_decoder", action="store_true",
                        help="[Stage 1.5] decoder 전체 freeze. student_patchify만 학습할 때 사용.")
    parser.add_argument("--clip_grad_norm", type=float, default=1e5, help="")

    # Data
    parser.add_argument("--video_path", type=str, default=None, help="")
    parser.add_argument("--num_frames", type=int, default=17, help="")
    parser.add_argument("--resolution", type=int, default=256, help="")
    parser.add_argument("--sample_rate", type=int, default=2, help="")
    parser.add_argument("--dynamic_sample", action="store_true", help="")
    # Generator model
    # [Removed - oliviaa] --ignore_mismatched_sizes: diffusers from_pretrained 전용 옵션, _video_vae에서 불필요
    # [Removed - oliviaa] --model_name: OSP ModelRegistry 전용, Wan VAE는 _video_vae()로 직접 로드
    # [Removed - oliviaa] --not_resume_training_process: 사용처 없음
    # [Removed - oliviaa] --model_config: OSP from_config 전용
    parser.add_argument("--find_unused_parameters", action="store_true", help="")
    # [NEW - oliviaa] latent 채널 수. pretrained=16. 변경 시 z_dim 관련 layer가 재초기화됨
    parser.add_argument("--z_dim", type=int, default=16, help="latent channel dim. pretrained=16")
    parser.add_argument(
        "--pretrained_model_name_or_path", type=str, default=None, help="path to Wan2.1_VAE.pth"
    )
    # [NEW - oliviaa] Added stages config — JSON string
    # 예: '[{"mode":"downsample3d","num_res_blocks":2}]'
    parser.add_argument("--add_encoder_stages", type=str, default=None,
                        help='JSON list of encoder stages, e.g. \'[{"mode":"downsample3d","num_res_blocks":2}]\'')
    parser.add_argument("--add_decoder_stages", type=str, default=None,
                        help='JSON list of decoder stages, e.g. \'[{"mode":"upsample3d","num_res_blocks":2}]\'')
    # [NEW - oliviaa] Freeze pretrained Wan VAE weights, train only added stages
    parser.add_argument("--freeze_pretrained", action="store_true", help="")
    # [NEW - oliviaa] freeze_pretrained 시 encoder 전체를 풀기 (add_downsamples만 푸는 기본 동작 대신)
    parser.add_argument("--unfreeze_encoder", action="store_true", help="")
    # [NEW - oliviaa] freeze_pretrained 시 decoder 전체를 풀기 (add_upsamples만 푸는 기본 동작 대신)
    parser.add_argument("--unfreeze_decoder", action="store_true", help="")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="")
    parser.add_argument(
        "--mix_precision",
        type=str,
        default="bf16",
        choices=["fp16", "bf16", "fp32"],
        help="precision for training",
    )
    parser.add_argument("--wavelet_loss", action="store_true", help="")
    parser.add_argument("--wavelet_weight", type=float, default=0.1, help="")
    # Discriminator Model
    # [Removed - oliviaa] --load_disc_from_checkpoint: 현재 미사용
    # [Removed - oliviaa] --disc_cls: resolve_str_to_obj 전용, LPIPSWithDiscriminator3D 직접 호출로 변경
    parser.add_argument("--disc_start", type=int, default=5, help="")
    parser.add_argument("--disc_weight", type=float, default=0.5, help="")
    parser.add_argument("--kl_weight", type=float, default=1e-06, help="")
    parser.add_argument("--perceptual_weight", type=float, default=1.0, help="")
    parser.add_argument("--loss_type", type=str, default="l1", help="")
    parser.add_argument("--logvar_init", type=float, default=0.0, help="")
    # [NEW - oliviaa] GAN adaptive weight 계산에 사용할 last_layer 선택
    # decoder_head: 원본 방식 (decoder.head[-1].weight). freeze_pretrained 시 사용 불가
    # add_upsamples: 추가된 decoder stage의 마지막 conv weight. freeze_pretrained 시 사용
    parser.add_argument("--gan_last_layer", type=str, default="decoder_head",
                        choices=["decoder_head", "add_upsamples"],
                        help="layer for GAN adaptive weight calculation")

    # Validation
    parser.add_argument("--eval_steps", type=int, default=1000, help="")
    parser.add_argument("--no_initial_eval", action="store_true",
                        help="Skip the initial evaluation at optimizer_step==1 (정규 eval_steps 는 유지)")
    parser.add_argument("--eval_video_path", type=str, default=None, help="")
    parser.add_argument("--eval_num_frames", type=int, default=17, help="")
    parser.add_argument("--eval_resolution", type=int, default=256, help="")
    parser.add_argument("--eval_sample_rate", type=int, default=1, help="")
    parser.add_argument("--eval_batch_size", type=int, default=8, help="")
    parser.add_argument("--eval_subset_size", type=int, default=100, help="")
    # [NEW - oliviaa] Additional HD eval resolutions, comma-separated e.g. "512x512,480x832"
    parser.add_argument("--eval_resolutions_hd", type=str, default=None, help="")
    parser.add_argument("--eval_num_video_log", type=int, default=2, help="")
    parser.add_argument("--eval_lpips", action="store_true", help="")

    # Dataset
    parser.add_argument("--dataset_num_worker", type=int, default=4, help="")

    # Wandb
    parser.add_argument("--wandb_run_id", type=str, default=None,
                        help="wandb run id to resume (e.g. '3rtlyr9o')")

    # EMA
    parser.add_argument("--ema", action="store_true", help="")
    parser.add_argument("--ema_decay", type=float, default=0.999, help="")

    # [NEW - oliviaa/dit_align] DiT alignment args
    parser.add_argument("--dit_ckpt_dir", type=str,
                        default="checkpoints/Wan2.1-I2V-14B-480P",
                        help="DiT checkpoint directory (Wan2.1-I2V-14B). "
                             "Relative to repo root by default; pass absolute path to override.")
    parser.add_argument("--align_weight", type=float, default=0.5,
                        help="alignment loss weight (0 = disable)")
    parser.add_argument("--align_loss_type", type=str, default="l2_mean",
                        choices=["mse", "cosine", "l2_mean"],
                        help="alignment loss type. l2_mean: per-token L2 norm mean (g_loss와 스케일 유사)")
    parser.add_argument("--align_layers", type=str, default="all",
                        help="DiT layers for alignment. 'all' or comma-separated indices e.g. '0,10,20,30,39'")
    parser.add_argument("--align_agg", type=str, default="sum",
                        choices=["sum", "mean"], help="layer별 loss aggregation. sum: layer 합, mean: layer 평균")
    parser.add_argument("--patchify_lr", type=float, default=1e-4,
                        help="student patchify learning rate (separate from VAE lr)")
    # [NEW - oliviaa] Teacher DiT LoRA (양쪽 trajectory 의 shared DiT 에 inject)
    parser.add_argument("--teacher_lora_target_modules", type=str, default="",
                        help="Comma-separated LoRA targets, e.g. 'q,k,v,o,k_img,v_img,ffn.0,ffn.2'. Empty = no LoRA.")
    parser.add_argument("--teacher_lora_rank", type=int, default=128,
                        help="LoRA rank for teacher DiT")
    parser.add_argument("--teacher_lora_lr", type=float, default=1e-4,
                        help="LoRA learning rate (separate param group)")
    parser.add_argument("--patchify_init", type=str, default="zero",
                        choices=["zero", "normal", "kaiming"],
                        help="추가 채널 초기화. zero: pretrained 동작 유지, normal: N(0,0.02), kaiming: Conv default")
    parser.add_argument("--patchify_mask_init", type=str, default="zero",
                        choices=["zero", "copy4_zero4", "copy4_half4"],
                        help="mask_main 8ch 초기화. zero: 전부 zero, copy4_zero4: 앞 4ch pretrained + 뒤 4ch zero, copy4_half4: 복제 × 0.5")
    parser.add_argument("--mask_mode", type=str, default="single8",
                        choices=["single8", "dual12"],
                        help="mask 채널 구성. single8: 8ch(tf=8), dual12: 8ch(tf=8)+4ch(tf=4, pretrained 호환)")
    parser.add_argument("--adaptive_max_weight", type=float, default=1e4,
                        help="adaptive weight clamp 상한. 0 이하면 clamp 없음")
    parser.add_argument("--dit_dit_offload", action="store_true",
                        help="DiT blocks를 CPU에 offload. forward/backward 시에만 GPU로 이동. ~27GB VRAM 절약")
    parser.add_argument("--dit_fsdp2", action="store_true",
                        help="FSDP v2 (fully_shard)로 DiT blocks를 GPU 간 shard. CPU offload보다 빠름")
    parser.add_argument("--dit_num_inference_steps", type=int, default=50,
                        help="FlowMatch scheduler num steps (for noise schedule)")
    parser.add_argument("--dit_timestep_mode", type=str, default="random",
                        choices=["random", "fixed"], help="timestep sampling mode")
    parser.add_argument("--dit_fixed_timesteps", type=str, default="0,12,25,37,49",
                        help="fixed timestep indices (used when dit_timestep_mode=fixed)")
    parser.add_argument("--align_after_patchify", action="store_true", default=True,
                        help="patchify 직후 (block 0 입력)에도 alignment loss 적용")
    parser.add_argument("--no_align_after_patchify", dest="align_after_patchify", action="store_false",
                        help="patchify 직후 alignment 비활성화")
    parser.add_argument("--align_adaptive_weight", action="store_true", default=True,
                        help="adaptive weight 사용 (gradient ratio 로 스케일 자동 조정)")
    parser.add_argument("--no_align_adaptive_weight", dest="align_adaptive_weight", action="store_false",
                        help="adaptive weight 비활성화 (align_weight 를 직접 스케일로 사용)")
    # [NEW - oliviaa] Single-backward adaptive weighting via _AdaptiveWeightingFn
    # True → 모델 forward 에서 z_main split, output-position ratio 로 1-bwd adaptive (FSDP 호환)
    # False (default) → 기존 2-backward (autograd.grad) + retain_graph 방식 (production 안전)
    parser.add_argument("--use_single_backward_adaptive", action="store_true",
                        help="z_main 을 _AdaptiveWeightingFn 으로 split 해 single-backward adaptive. compute_adaptive_weight 호출 생략.")
    parser.add_argument("--t5_offload", action="store_true",
                        help="null text 계산 후 T5 를 CPU 로 offload. ~10GB VRAM 절약 (caption mode에서는 무시)")
    parser.add_argument("--t5_fsdp2", action="store_true",
                        help="T5 (text encoder) 를 FSDP v2 로 샤딩. caption mode 에서 T5 GPU 상주 시 N rank 에 분산. multi-GPU 환경에서만 의미 있음.")
    parser.add_argument("--normalize_zprior", action="store_true",
                        help="z_prior를 pretrained 통계로 normalize. teacher z_ref와 scale 일치.")
    parser.add_argument("--freeze_patchify_zprior", action="store_true",
                        help="student patchify의 z_prior weight 고정 (pretrained copy 유지, z_main만 학습)")
    # [NEW - oliviaa] RAE-style decoder noise augmentation
    parser.add_argument("--decoder_noise_tau_main", type=float, default=0.0,
                        help="z_main decoder noise: per-sample sigma ~ Uniform[0, tau]. "
                             "Applied in normalized space. Default 0 = no noise. "
                             "Measured DiT inference noise std max ≈ 1.54 → recommend tau ≈ 1.8")
    parser.add_argument("--decoder_noise_tau_prior", type=float, default=0.0,
                        help="z_prior decoder noise: per-sample sigma ~ Uniform[0, tau]. "
                             "Measured DiT inference noise std max ≈ 0.95 → recommend tau ≈ 1.1")
    parser.add_argument("--decoder_noise_random_mode", action="store_true", default=True,
                        help="Per-sample random mode: main_only / prior_only / both (1/3 each). "
                             "Default True. Disable with --no_decoder_noise_random_mode")
    parser.add_argument("--no_decoder_noise_random_mode", dest="decoder_noise_random_mode",
                        action="store_false",
                        help="Always apply noise on both channels (no random mode selection)")
    parser.add_argument("--decoder_noise_warmup_steps", type=int, default=0,
                        help="Curriculum: ramp tau from 0 to final value over this many "
                             "forward steps. Use to avoid cold-start shock when resuming from "
                             "clean-trained decoder. 0 = no warmup (apply full tau immediately).")
    parser.add_argument("--decoder_noise_warmup_power", type=float, default=1.0,
                        help="Power for curriculum schedule: warmup_factor = (step/total)^power. "
                             "1.0 = linear (default). 2.0 = quadratic (slow start, fast end). "
                             "3.0 = cubic (very slow start). 0.5 = sqrt (fast start, slow end).")
    # [NEW - oliviaa] Stage 1.5 (변종 B) — z_main을 precomputed stats로 정규화 후 alignment 학습.
    # 기본값 OFF → Stage 1 (기존) 동작과 동일.
    # ON 시 student_patchify가 normalized z_main에 calibration → Stage 2에서 같은 정규화 적용 시 직접 reuse 가능.
    parser.add_argument("--normalize_zmain", action="store_true",
                        help="[Stage 1.5 변종 B] z_main을 zmain_stats로 정규화해서 alignment에 흘림")
    parser.add_argument("--zmain_stats_path", type=str, default=None,
                        help="[Stage 1.5] z_main 통계 JSON 파일 경로 (--normalize_zmain와 함께 사용)")
    parser.add_argument("--caption_metadata", type=str, default=None,
                        help="caption jsonl 경로 (video→prompt). 지정 시 per-batch text encoding, T5 offload 불가")
    parser.add_argument("--t5_cache_dir", type=str, default=None,
                        help="pre-cached T5 embeddings 디렉토리. 지정 시 T5 없이 학습, offload 가능")
    parser.add_argument("--grad_accum_steps", type=int, default=1,
                        help="gradient accumulation steps. effective_batch = batch_size * num_gpu * accum_steps")
    parser.add_argument("--use_grad_checkpoint", action="store_true",
                        help="student DiT branch 에 gradient checkpointing 적용")
    parser.add_argument("--grad_checkpoint_num_blocks", type=int, default=40,
                        help="gradient checkpoint 적용할 block 수 (앞에서부터). 40=전부, 15=앞쪽 15개만")
    parser.add_argument("--align_num_blocks", type=int, default=40,
                        help="alignment에 사용할 DiT block 수. 40=전부, 20=절반. 줄이면 activation 메모리 절약")
    parser.add_argument("--align_block_stride", type=int, default=1,
                        help="block 선택 간격. 1=연속(앞쪽 N개), 2=짝수번째(0,2,4,...). stride>1이면 전체 depth 커버")
    parser.add_argument("--align_batch_size", type=int, default=0,
                        help="alignment에 사용할 batch 크기. 0=전체 batch 사용, 1=첫 샘플만. rec은 전체 batch 유지")
    parser.add_argument("--lpips_chunk_size", type=int, default=0,
                        help="LPIPS를 chunk 단위로 순차 계산. 0=전체 한번에, >0=chunk size. batch_size>1일 때 메모리 절약")
    parser.add_argument("--max_grad_norm", type=float, default=0.0,
                        help="gradient clipping max norm. 0=비활성화, >0=clipping 적용. 7.0 권장")

    args = parser.parse_args()

    set_random_seed(args.seed)
    train(args)


if __name__ == "__main__":
    main()
