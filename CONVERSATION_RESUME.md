# Conversation Resume — 작업 맥락 요약

이 문서는 다른 서버 / 새 Claude 세션에서 작업 이어받을 때 필요한 맥락 정리입니다.

---

## 큰 그림

KinemaDAE Geoprior VAE 위에서 alignment loss + adaptive weighting 학습 중.
현재 production 본 학습 (wandb: `kfbozhhx`, 20 align blocks × 4-GPU) 진행 중이고,
optimization 들을 분리 검증해서 다음 학습 cycle 에 반영하려는 단계.

핵심 두 가지 최적화 검토 → 1-GPU 에서 구현/검증 완료, 4-GPU 환경에서 최종 확인 필요:

1. **Single-backward adaptive weighting** (`--use_single_backward_adaptive`)
2. **T5 FSDP2 sharding** (`--t5_fsdp2`)

---

## 1. Single-backward adaptive — 배경 / 결과

### 문제 발견
- 기존 `compute_adaptive_weight` 가 `encoder.head[-1].weight` 에 대해 `autograd.grad(retain_graph=True)` 두 번 호출 + 최종 `total_loss.backward()` = 사실상 3번 backward
- retain_graph 가 student DiT 40 block activation 모두 살림 → 메모리 / 시간 비용 큼
- FSDP 와 retain_graph 가 충돌 가능 (sharded param 동안 reshard 타이밍 깨짐)

### Single-backward 해법 (`_AdaptiveWeightingFn` autograd.Function)
- z_main 을 forward 시점에 (x, y) 두 텐서로 split → rec/align path 가 각각 사용
- backward 시 Function 안에서 grad_x (rec 기여) 와 grad_y (align 기여) 가 따로 도착
- ratio = ||grad_x|| / ||grad_y|| 계산, c = alpha * ratio
- return (grad_x, c * grad_y) → upstream 에 합산되어 흐름
- 한 번의 .backward() 로 끝남

### 수학적 검증 (standalone, `/tmp/verify_adaptive_fn.py`)
- Method 1: 2-backward + w_at_weight (현재 production)
- Method 2: 2-backward + w_at_output (이론적 대응)
- Method 3: `_AdaptiveWeightingFn` single-backward
- 결과: Method 3 ≡ Method 2 (diff norm = 2e-5, 부동소수점 노이즈)
- 결과: Method 3 ≠ Method 1 (측정 위치 다름)

### 실측 (1-GPU, mini test)
| 설정 | Peak GPU | Step time |
|---|---|---|
| 2 block baseline | 39.17 GB | 4.0 sec |
| 2 block singlebwd | 38.89 GB | 3.2 sec (−20%) |
| 40 block baseline (lora_40b) | 77.5 GB | 7 sec |
| 40 block singlebwd | 76.6 GB | 4.8 sec (−31%) |

→ 1-GPU 에서 시간 −20~30%, 메모리는 1GB 안팎. retain_graph activation 이 1-GPU bs=1 환경에선 작아서 메모리 절감이 작음. 4-GPU bs=2 production 에선 더 클 수도 (검증 필요).

### Trade-off
- 측정 위치: encoder.head[-1].weight → z_main output
- ratio 값: 평균 3.8× 더 큼 (chunk cancellation 부재)
- clamp 미적용 (production max=10000 없음) — 동일 학습 dynamics 보장 안 됨
- 추세는 비슷 (Pearson r = 0.56 on log scale)
- → 학습 dynamics 가 미세하게 다를 수 있어 짧은 학습으로 비교 필요

### Variant shells
- `ae_training/run_lora_mini_singlebwd_test.sh` (1-GPU mini)
- `ae_training/run_lora_40b_singlebwd_test.sh` (1-GPU 40-block)
- `ae_training/train_geoprior_dit_align_20blocks_4gpu_singlebwd.sh` (4-GPU production-like, kfbozhhx 비교용)

---

## 2. T5 FSDP2 sharding — 배경 / 결과

### 동기
- T5-XXL (~11GB) 가 caption mode 에서 GPU 상주 필요 (매 step text encoding)
- 본 학습 4-GPU 면 각 rank 마다 11GB 씩 — 합쳐서 44GB 낭비
- FSDP2 로 샤딩 → rank 당 ~2.75GB

### 구현
- `--t5_fsdp2` flag 추가
- text_encoder.blocks (24 × T5SelfAttention) block-level `fully_shard` + outer wrap
- caption mode 에서만 의미 있음 (cache/offload 와 배타)

### 검증 (1-GPU, `/tmp/probe_t5_fsdp.py`)
- `pipe.text_encoder` = `diffsynth.models.wan_video_text_encoder.WanTextEncoder`
- 구조: `token_embedding, dropout, blocks (24 × T5SelfAttention), norm`
- block-level + outer wrap: 둘 다 PASS (에러 없음)
- forward 결과: sharded vs unsharded **diff = 0.0** (수치 완전 동일)
- 1-GPU world_size=1 라 실제 shard 안 됨 — wrap path 만 검증

### 4-GPU 검증 필요
- Peak memory 가 정말 ~8GB/rank 줄어드는지
- gather overhead 가 step time 에 미치는 영향 (예상 1-3%)
- DiT FSDP2 + T5 FSDP2 같이 켰을 때 메모리 fragmentation

---

## 3. 발견한 부수 이슈들 (수정 완료, 본 학습 영향 없음)

### `w_at_output` 디버그 측정값이 wandb 에서 0
- 원인: I2V conditioning 단계의 `model.module.vae.encode(img_input)` 가 `no_grad` 안에서 main encoder 재호출 → hook 이 no_grad 텐서를 덮어씌움
- 본 학습은 `encoder.head[-1].weight` 직접 측정 (weight 는 항상 requires_grad=True) 이라 영향 없음
- 수정: hook 에서 `requires_grad=False` 캡처는 skip, list 로 누적해서 사용 직전 스냅샷

### `--no_initial_eval` 초기 step 0,1 eval skip 못함
- 원인: optimizer_step == 0 만 체크해서 step 1 eval 통과
- 수정: `(optimizer_step == 0 or optimizer_step == 1)` 둘 다 체크

### LoRA bf16 GradScaler 충돌
- 원인: bf16 텐서는 `_amp_foreach_non_finite_check_and_unscale_cuda` 미지원
- 수정: LoRA params 만 fp32 upcast (DiffSynth `add_lora_to_model` 패턴)

---

## 4. 본 학습 (kfbozhhx) 현황

- run id: `kfbozhhx`
- 145시간 진행, ~73k optimizer step
- 4-GPU bs=2 grad_accum=2 → effective bs=16
- align_num_blocks=20, align_weight=1.0, adaptive_max_weight=10000
- val_ema PSNR 28.26 → 29.58, val_ema LPIPS 0.0516 → 0.040 (꾸준한 개선 중)
- 진행 중인 또 다른 run: `xxjx16s4` (DiT 학습, 9304 step)

### 발견된 사실 (관련)
- raw adaptive ratio 가 매 step 100K~수M → max=10000 으로 **매 step clamp saturated** 상태
- 즉 현재 본 학습은 adaptive 가 의도대로 작동 안 하고 사실상 `align_loss × 10000` 고정
- → singlebwd 로 갈아엎어도 학습 dynamics 큰 차이 없을 가능성도

---

## 5. 4-GPU 환경에서 해야 할 것 (`MULTI_GPU_TEST_TODO.md` 참조)

우선순위:
1. T5 FSDP2 단독: peak memory, forward 결과 numerical equality
2. Single-backward adaptive 단독: 학습 dynamics 비교 (vs kfbozhhx)
3. 위 둘 + DiT FSDP2 함께: 종합 검증
4. (옵션) `_AdaptiveWeightingFn` 에 clamp_max 추가해서 kfbozhhx 와 더 비슷한 dynamics 만들기

---

## 6. 코드 변경 위치 요약 (다음 세션에서 빠르게 파악용)

### `ae_training/train_causalvae_geoprior_dit_align.py`
- ~L100: `_AdaptiveWeightingFn` 클래스 정의
- ~L170-200: `GeopriorDiTAlignModel.__init__` 에 `use_single_backward_adaptive`, `single_backward_alpha`, `single_backward_eps` 인자
- ~L290: `forward()` 에서 z_main split 분기
- ~L350: `compute_adaptive_weight` 에 `last_layer_output` (list) 처리
- ~L1100: T5 FSDP2 wrap (caption mode 분기 옆)
- ~L1280: hook 등록 (encoder.head[-1] output 캡처, grad-on 만)
- ~L1630: train loop 에 single-backward 분기 추가
- ~L2150: argparse `--use_single_backward_adaptive`, `--t5_fsdp2`

### `ae_training/kinemadae_geoprior.py`
- 변경 없음 (forward 는 model wrapper 에서 처리)

### `external/dit_probing/dit_feature_extractor.py`
- `inject_fresh_lora` 헬퍼 추가 (state 로딩 없이 LoRA inject + fp32 upcast)
- `load_pipeline(train_lora=True)` 옵션

---

## 7. 사용자 선호 / 작업 스타일

- 답장 톤: **짧고 큰 그림 위주**. 표/세부 수치 폭격 X. 디테일은 묻을 때만.
- 진행 시 항상 **권한 확인**: 큰 코드 변경, kill+restart, 본 학습 영향 가능한 변경 전 확인
- 검증 우선: standalone test 로 정확성 확인 → 실측 → 본 학습 전환
- 답장 작성 요청 시 forward 가능한 톤으로 (격식체보다는 캐주얼)

---

## 8. Open questions / 다음 결정 사항

- `_AdaptiveWeightingFn` 에 clamp 추가 여부 (production max_weight 호환)
- 본 학습 kfbozhhx 의 다음 cycle 부터 singlebwd 전환할지
- T5 cache (offline pre-compute) 방향도 다시 고려할지 — 디스크 700GB+ 부담
