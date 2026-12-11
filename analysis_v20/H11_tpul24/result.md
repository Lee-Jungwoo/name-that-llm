# v20-H11 결과: #14 TPU-L24 q8v5 칸 — 빌드·CPU 점검 PASS, push 04:49 KST (TPU QUEUED, 결과 대기)

작성: T1 "실험 v20-H11" (task_a945999bcf06, 자기 dispatch ctx_b12be83adbc4), 2026-12-11 05:0x KST. design **a9c0b57**(결과 전).
판정 제안: **결과 대기**. 빌드 점검은 PASS. 판정 숫자(OOF Δ)는 TPU 커널이 끝난 뒤에 나옵니다.

## 1. push
- 커널 `blkbeansoymilk/ntl-v20-h11-tpul24` v1, **04:49:03 KST push**, TpuV5E8, internet 켬. 노트북 sha256 `d441af4d14d25200…`(`kernel_tpul24/`, `build_kernel.py --time-limit-h 8.3`).
- push 시점: cl6b2 COMPLETE(S1 04:4x 알림, 04:49 status COMPLETE 확인) 바로 뒤. TPU 4.43h 쓰임 / **15.57h 남음** → stop `TIME_LIMIT_H 8.3`(남은 TPU − 0.3h 규칙보다 작음).
- 05:04 status **QUEUED**. R49: 48시간(12-13 04:49) 전에는 지우지 않고, 분 단위 탐침도 하지 않습니다. 이번 주(12-12 09:00 KST 갱신 전)에 돌지 않으면 같은 바이트를 12-12 주 첫 TPU로 다시 냅니다. 두 주 안에 돌지 않으면 닫습니다.
- 입력: 대회, `blkbeansoymilk/ntl-v20h11-data`(비공개, 새로 만듦: `pool_h11.parquet` sha256 `aa7c4b72…` 77,820행, `fold_B0.csv` sha256 `d975679e…`), model `qwen-lm/qwen-3/Transformers/8b-base/1`(A와 같은 바이트). 남이 학습한 가중치는 없습니다.

## 2. 빌드 (design 3장 그대로)
- 코드: 공개 cl6 노트북 = 우리 cl6b 사본(바이트 같음 확인)에서 바꾼 곳은 다음과 같습니다(`src/`).
  - `cl6_load.py`: `final_norm` 스위치, `export_a()`(PEFT `adapter_config.json`, `adapter_model.safetensors` 키 `base_model.model.layers.{i}.{self_attn|mlp}.{proj}.lora_{A,B}.weight` fp32, `heads.pt` `norms.i.*`·`plain.*`·`centered.*`, `meta.json` labels).
  - `ntl_tpu.py`: `full` 일(held-out 없음), 빈 optimizer 그룹 뺌, stage 1 가중치는 임시 디스크로, stage 2는 A 꼴 + 원 가중치 `.pt`(변환기를 오프라인에서 고칠 수 있게), **재시도는 BS 9**(cl6b2 실측 Llama-3B peak 12.75 / 16.9 GB → Qwen3-8B 24층 BS 15가 안 들어갈 위험).
  - 큐 셀: 6일, A 꼴 폴더로 done 판단, 결과 셀은 B0 OOF `oof.npz`(ids·y·fold·labels·stage1·stage2)를 냄.
- 풀: `make_pool.py` → `logs/make_pool.log`. 후보는 82,435행이고, 클래스마다 closest-first 앞 10k를 골라 **77,820행**입니다(gemini-3.8-flash 10,000 … qwen3.8-max 809). 프롬프트 묶음 25,184개(≥2행 묶음 16,292개 / 68,928행), ystsuji 0, train·test 겹침 0.
- 손잡이: keep 24 / 36, LoRA r16 α32 dropout 0.05를 24층 × 7투영에(n_train 0), final norm 켬, EOS 없음, 첫 토큰 항상 뺌, max 384, 글 정리 없음, depths [2,4,6,8,12,16,20,24], BS 15, stage 1 1 epoch(점검 4번), stage 2 2 epoch lr × 0.5, 재컴파일 가드 600 ~ 1200 step(첫 점검 1297 step 전, 코드 assert).

## 3. CPU 시험 길 (`cpu_test.py` → `logs/cpu_test.log`)
작은 Qwen3(26층, hidden 32, 진짜 Qwen 토크나이저, bf16 저장)로 노트북 셀 전부(QUICK: train 100행, 풀 360행, `REQUIRE_XLA 0`)를 CPU에서 돌렸습니다. 그다음 **A Av20c infer.py `l24_predict` 원문**(노트북 셀 23에서 그대로 떼어 exec)으로 A 꼴 폴더를 읽었습니다.
- (a) 6일 done, 폴더 `q8v5`, `q8v5_f0..f4`: **PASS**
- (b) A 코드(fp32로 바꿈) vs 학습 코드 stage 2 held-out 예측: **최대 |Δlog p| 1.19e-06, argmax 100 / 100행**: PASS
- (c) A 코드 원문(fp16): 최대 1.92e-03, argmax 100 %: PASS
- (d) 6어댑터 + groups(centered) + train_texts(gaussian 특징) 경로가 유한값을 냄: PASS
- (e) meta.json 라벨 = A LABELS: PASS / (f) 키 336개, heads 20개: PASS
- (g) 대조: A 경로에 `no_final_norm`을 주면 0.20 차이 → final norm 켬이 실제로 맞물림: PASS
- 첫 실행의 (b)는 1.49e-02로 FAIL이었습니다. 원인은 시험 모델을 fp32로 저장한 것입니다. `save_cut`은 bf16으로 자르므로 A가 읽은 fp32 원본과 달랐습니다. 진짜 Qwen3-8B-Base는 bf16이라 이 차이가 없습니다. 시험 모델을 bf16으로 다시 저장해 비교만 다시 돌렸고 PASS입니다(cpu_test.py도 bf16으로 고침, R55 K0류: 코드 일치 탐침의 입력 고침).
- CPU 시험은 BS 9 재시도와 원 가중치 `.pt` 저장을 넣기 **전** 바이트로 돌렸습니다. 둘 다 몇 줄이고 py_compile만 확인했습니다.
- **안 한 것**: Kaggle CPU 커널로 torch_xla import·컴파일을 보는 점검. TPU 칸이 비어 push를 먼저 했습니다(spec "칸이 비는 즉시"). XLA 쪽 위험(Qwen3 컴파일, 메모리)은 실행 로그로 봅니다.
- 판정 스크립트 `judge_h11.py`를 CPU 시험 OOF로 미리 돌렸습니다. 기준 재현 0.6142(전체 행), fold 짝 점검, 부분 fold 표시가 모두 동작합니다.

## 4. 결과 (대기)
끝나면 할 일:
1. `df -h .` 확인 → `kaggle kernels output blkbeansoymilk/ntl-v20-h11-tpul24 -p out/v20/H11/run`. 출력은 약 1.6 GB(추정: A 꼴 6 × 121 MB + 원 `.pt` 6 × 121 MB + npz·로그)입니다.
2. 실행 판정: 로그에서 6일 중 done 수와 "RECOMPILING" 멈춤 0을 봅니다.
3. `.venv/bin/python -I analysis_v20/H11_tpul24/judge_h11.py out/v20/H11/run/ntl_h11_tpu/qwen3_8b/oof.npz` → "판정 입력" 줄. 문턱은 design 4장 그대로입니다(Δ ≥ +0.010 이고 구간 아래 > 0 → A 칸 바꾸기 후보 / 0 < Δ < +0.010 묶음 / Δ ≤ 0 FAIL).
4. EXPERIMENTS.md "실험 20-H11". 판정 뒤 원 `.pt`·stage 1 가중치를 지우고 "삭제함" 줄을 씁니다. A 꼴 폴더는 PASS면 남깁니다.

## 삭제함
- `out/v20/H11/dl/ntl_open_pool.parquet`(122,298,391 B, 우리 데이터셋 `ntl-open-pool-v20` 사본, 다시 받을 수 있음). 남김: `out/v20/H11/ds/`(43 MB, 다시 낼 때 씀).
- CPU 시험 산출물은 세션 scratchpad에만 있었습니다(저장소 밖).

## 5. 결과 (12-12 02:2x, S1)
- 실행: COMPLETE 3.34h(12-11 23:0x 무렵 시작 추정 ~ 02:2x), 일 6/6 done, failed 0, RECOMPILING 멈춤 0, XLA 컴파일 18 ~ 28회. 세션 8.3h의 40%만 씀(R58 미달, 일 6개 · 칩 8개라 2칩 놂).
- 속도 · 메모리 실측(8B 24층, v5e 칩 하나): stage 1 **7.3 rows/s/칩**(8,647 step, 2.77 ~ 2.94h), stage 2 7.3 ~ 8.2 rows/s, 0.15 ~ 0.18h. peak **12.09 / 16.91 GB**.
- stage 1 held-out BA_zero(4점검): 0.27 ~ 0.35 → 0.44 ~ 0.47. stage 2 끝 0.52 ~ 0.56. stage 2 첫 step loss nan 5건(그 뒤 유한, skipped 처리 추정).
- **판정 입력 (v20-H11, q8v5_oof_B0 대비 단독 BA): ours 0.5397 vs 공개 0.6142, Δ −0.0745 [−0.0928, −0.0545], P(Δ>0) 0.000, 고침 245 / 망침 446, f 0.3894 → FAIL**(design 4장). fold별 Δ −0.050 ~ −0.095, 모두 음.
- 뜻: 베이스부터 Open Pool 판 20 + cl6 레시피로는 공개 q8v5(학습 데이터 · epoch 모름)에 0.075 못 미침. **TPU2(같은 베이스부터 q8v5, 관문 < 0.580) · TPU3(q14v5 베이스부터, 같은 관문) push 안 함.**
- 다음(S1): TPU에서 **베이스부터가 아니라 공개 어댑터 warm-start**(#4 · #5 · #13 레시피)로 칸 전부를 한 세션에(v20-H16 설계).

## 삭제함 (12-12 02:3x)
- `out/v20/H11/run/ntl_h11_weights/`(stage 2 원 `.pt` 6개 + A 꼴 어댑터 6개, FAIL이라 A 꼴도 지움). 남김: `out/v20/H11/run/ntl_h11_tpu/`(oof.npz · job_*.npz · 로그), 커널 로그, `out/v20/H11/judge/h11_oof_ntl.npz`.
