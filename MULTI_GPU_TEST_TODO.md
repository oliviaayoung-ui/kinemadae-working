# Multi-GPU 환경에서 테스트할 항목

작성일: 2026-05-19
환경: 현재 1-GPU 라 검증 불가. 4-GPU 환경 (production) 에서 한번에 돌릴 항목.

---

## 1. T5 FSDP2 샤딩 (`--t5_fsdp2`)

### 무엇
- T5-XXL (text_encoder, ~11GB) 을 `fully_shard` 로 모든 rank 에 분산
- block-level shard + outer wrap
- frozen, forward-only 라 결과 수치적 동일 (gather → compute → reshard)

### 적용 방법
shell 에 `--t5_fsdp2` 추가. `--t5_offload` 와 동시 사용 시 충돌 (assert).

### 검증 항목
- [ ] 학습 정상 진행 (epoch 1+ 통과)
- [ ] Peak GPU 변화 측정:
  - baseline (no t5_fsdp2): 본 학습 4-GPU 의 rank0 peak 기록
  - with t5_fsdp2: 같은 setting, peak 비교
  - 기대: rank 당 약 **−8GB** (T5-XXL 11GB / 4 rank)
- [ ] Step time 변화 (gather overhead 있음, 1~3% slowdown 예상)
- [ ] text_encoder forward 결과 (`context` 값) baseline 과 numerically close
  - 검증법: 같은 caption 으로 두 setup 의 context tensor 출력해서 비교 (`torch.allclose(rtol=1e-3)`)

### 알려진 충돌 가능성
- `--t5_offload` 와 동시 사용 시 (assert 추가됨)
- `--t5_cache_dir` 사용 시 T5 자체가 사용 안 되므로 t5_fsdp2 의미 없음

---

## 2. Single-backward adaptive (`--use_single_backward_adaptive`)

### 무엇
- `_AdaptiveWeightingFn` 으로 z_main split → backward 1번에 ratio 계산
- DDP all_reduce 명시적 호출 (모든 rank 동일 coefficient)

### 1-GPU 검증 완료
- mini test (2 block): step time −20%, peak ~동일
- 40b test: step time −31%, peak −1GB

### 4-GPU 검증 항목
- [ ] 학습 정상 진행 (DDP all_reduce 작동)
- [ ] 모든 rank 의 `align_w_at_output` 동일 (wandb 확인)
- [ ] Peak GPU 절감폭 확인 — production bs=2 환경에서 1-GPU bs=1 보다 더 클 수 있음
- [ ] 학습 dynamics 비교 (vs baseline):
  - 같은 step 에서 val/lpips, val/cknna_z_align 추세 비교
  - 100~500 step 짧게 돌려서 loss curve diverge 정도 확인
- [ ] 가능하면 clamp 추가 옵션도 같이 테스트 (production max_weight=10000 와 동일 효과)

---

## 3. FSDP + single-backward 호환성

### 무엇
- single-backward 가 retain_graph 제거하므로 FSDP 와 자연스러운 호환 확인
- 현재 production `--dit_fsdp2` 와 새 `--use_single_backward_adaptive` 같이 켜기

### 검증 항목
- [ ] DiT FSDP2 + singlebwd 같이 켰을 때 학습 진행
- [ ] retain_graph 관련 에러 없음
- [ ] reshard 타이밍 충돌 없음
- [ ] T5 FSDP2 까지 셋 다 켰을 때 peak GPU 종합 절감폭

---

## 4. 본 학습 전환 절차 (singlebwd 채택 시)

1. mini 4-GPU 짧게 (~300 step) 돌려 학습 dynamics 비교
2. wandb 에서 val metric curve 가 baseline 과 비슷한지 확인
3. 비슷하면 본 학습 (e.g. `train_geoprior_dit_align_40blocks_bs1_4gpu.sh`) 에 flag 추가
4. checkpoint 호환 — param 구조 동일하므로 그대로 resume 가능
5. wandb metric 이름은 그대로지만 `align_w_at_output` 의 해석 다름 주의

---

## 5. 추가 검토

- [ ] T5 FSDP2 + bf16 mixed precision 정밀도 검증
- [ ] caption metadata 가 매우 긴 caption 일 때 T5 gather overhead 측정
- [ ] T5 와 DiT 둘 다 FSDP2 일 때 memory fragmentation 영향
- [ ] (선택) `_AdaptiveWeightingFn` 에 clamp_max 추가 옵션화 — production max_weight 호환
