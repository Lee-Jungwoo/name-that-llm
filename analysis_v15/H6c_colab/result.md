# 실험 v15-H6c 결과: PC H6 P0(Qwen3-14B-Base L18A, nf4, 예산 A)를 Colab L4에서 이어 끝냄 — 참고 숫자

- 설계: `design.md` (커밋 7c027eb). 코드 7f0157e
- 12-06 05시에 S1이 이 일을 **실험 v15-H8**로 바꿨습니다(msg_b4dcf1023609, 사용자 결정 U3: A100에서는 bf16, P0 생략).
  - H6c P0는 이 VM 안에서 끝나는 데까지만 두고 **참고로만** 보고합니다.
  - H6c 본 학습은 하지 않습니다. nf4 VM도 더 잡지 않습니다.
  - 숫자는 모두 `out/v15/H6c/p0.log`, `vmlogs/chain.log`, `logs/h6c_p0_decision.log`, `logs/h6c_p0_eval_replace.log`에서 옮겼습니다.

## 실행

| 항목 | 값 |
|---|---|
| GPU | Colab L4 (VM 1, VM_START 2026-12-06 03:04:27 KST). A100 두 번 거절: `ColabRequestError: … accelerator=A100: Bad Gateway` (`vmlogs/get_gpu_p0_vm1.log`) |
| 베이스 | T0: revision 0b0bd373 safetensors 8개 sha256, config·tokenizer md5가 PC 설계 2.1절과 같음, 4.3분 |
| 정밀도 | nf4 + bf16 autocast, GradScaler 없음 (L4 sm 8.9), 메모리 상한 10.5GiB |
| 이어 하기 점검 | 스텝 2375~2424 마이크로 배치 100개 손실 평균 **1.9279**, 띠 [1.738, 2.334], 건너뜀 0 → **맞음** |
| 배치 순서 해시 | seed 42 epoch 0, 4 x 2, 44,984행 → 7397deff4b12 (PC 로그에는 이 줄이 없어 대조 없음) |
| Stage 1 | 5,623/5,623스텝 완료, 건너뜀 0/11,246. 누적 332.5분(PC 180.3분 + L4 약 152분), GPU 최대 6.33GiB |
| Stage 2 fold 0 시드 42 | 540스텝, 2.7673초/스텝, 25.8분, GPU 최대 7.16GiB |
| 끝 | `== H6c P0 GPU DONE ==` 180.8분, chain `== CHAIN DONE: {'p0': 'DONE'} ==` (VM 남은 33분) |

L4 Stage 1 속도는 약 2.7 s/스텝(4 x 2, 곡선 점 포함)으로 추정합니다. PC 3060은 4.39 s/스텝이었습니다.

## P0 판정 입력 (design.md 5장 규칙을 기계적으로 적용, 참고)

- Stage 2 fold 0 단독 BA **0.5241** (원값 0.52407). 문턱 0.5630 → **미달**
- Stage-1만 fold 0 BA는 0.5037입니다.
- 곡선(Stage-1만 fold 0 BA):

  | 점 | 12.5% | 25% | 37.5% | 50% | 62.5% | 75% | 87.5% | 100% |
  |---|---|---|---|---|---|---|---|---|
  | BA | 0.2611 | 0.3204 | 0.3519 | 0.4574 | 0.4111 | 0.4907 | 0.5000 | 0.5037 |

  - 오름폭(100% − 75%)은 +0.0130이고, 문턱까지 남은 차이(0.5630 − BA)는 +0.0389입니다.
  - 규칙 결과: **기각 제안 (본 학습 안 함)**
- 같은 예산(예산 A) fold 0 비교:
  - 8B 앞 18층 0.5630 대비 −0.0389
  - 4B 앞 18층 0.5426 대비 −0.0185
- 참고 ntl_eval 교체(fold 0 540행만 넣음, 판정에 안 씀):
  - SK Δ **−0.0278** [−0.0537, −0.0032], P(Δ>0) 0.012, 고침 27 / 망침 42, f 0.1278
  - 작은 묶음 경로 Δ −0.0202 [−0.0410, −0.0006]
  - 같은 예산 8B fold 0 교체는 −0.0241이었습니다.
- 해석(추정): 예산 A(44,984행)·nf4에서는 14B 앞 18층이 8B보다 낮습니다.
  - 반성 보고서 실수 3("예산 A는 큰 모델이 지는 구간")과 맞는 숫자입니다.
  - 풀 전체·bf16 결과(H8)를 미리 말해 주지는 않습니다.

## 알아 둘 것: H6c 실행 사본의 T6 점검 일부가 빠져 있었음

- `make_h6c_run.py`의 T6 치환에서 원래 줄 끝의 `grad_ckpt=gc_on, grad_norm_pos=first_gn > 0, attn_pos=gn_attn > 0,`가 새 주석 뒤로 밀려 주석이 되었습니다.
  - 그래서 이 셋은 assert에서 빠졌습니다. 출력 줄에는 값이 그대로 찍혔습니다.
- 이번 실행의 값은 문제없습니다.
  - Stage 1: gradient checkpointing True, 첫 갱신 LoRA B grad norm 3.412e+00, attention 3.412e+00
  - Stage 2 fold 0 T6 줄도 같은 형식입니다.
- H8 실행 사본(`analysis_v15/H8_14b_bf16/make_h8_run.py` 5번 치환)에서 고쳤습니다.

## 산출물 (서버, `out/v15/H6c/`)

- `h6_p0_fold0_logits.npz` md5 14264b20…, `h6_p0_L42.npz` md5 31534172…, `h6_gpu_p0.json` md5 ded5df63…
- `run_p0/ntl_lora_v15h6_fold0_s42.pt` md5 0e223a2b…, `run_p0/ntl_lora_v15h6_stage1.pt`(최종 가중치, 남김)

## 지우기

nf4 이어 하기 체크포인트는 H8(bf16, 풀 전체)에 이어 쓸 수 없어 버립니다. 근거는 H8 design.md 0장입니다. 지운 뒤 아래 "삭제함" 줄을 채웁니다.

삭제함 (2026-12-06 07:0x KST, 재개용 체크포인트·smoke·작업 폴더, 사용자 12-04 결정 범위):
- `out/v15/H6c/run_p0/ntl_lora_v15h6_stage1_ckpt.pt` (117M)
- 서버 사본 `out/v15/H6/run_p0/ntl_lora_v15h6_stage1_ckpt.pt` (117M)
- `out/v15/H6c/smoke/` (74M), `out/v15/H6c/work/`, `out/v15/H6c/.tmp/`

PC 원본은 건드리지 않았습니다. 남긴 것: Stage 1·fold 0 최종 가중치, 로짓 npz, 로그, vmlogs.
