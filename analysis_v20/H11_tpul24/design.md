# v20-H11 design: #14 TPU-L24 q8v5 칸 — Qwen3-8B-Base 앞 24층 LoRA를 베이스부터 TPU v5e-8에서 B0 fold로 학습

작성: T1 "실험 v20-H11" (task_a945999bcf06, 자기 dispatch ctx_b12be83adbc4), 2026-12-11 04:3x KST. **결과 전 커밋**(빌드·push·실행 전).
상위: S1 "가설 제안"(ctx_e33261833b1a). 카드: budget_5w #14, `analysis_v20/H9_cards/result.md` 2장·3장 #14 줄. 규칙: spec_v20 R49·R52·R55·덧붙임 5.

## 1. 가설 한 줄
공개 q8v5 칸(Qwen3-8B-Base 앞 24층, PEFT LoRA r16 α32 7투영, 8깊이 평균 풀링 + LayerNorm + plain·centered 머리)과 **같은 구조·같은 출력 꼴**(R51)을 Open Pool 판 20의 안 본 행(stage 1) + B0 학습 fold 행(stage 2)으로 베이스부터 다시 학습하면, B0 5 fold OOF 단독 BA가 공개 q8v5 정직 OOF(0.6142)보다 높다.

## 2. 바꾸는 요소 하나
칸의 **학습 데이터·학습 과정**(공개 q8v5 → 우리 TPU 학습). 구조·출력 꼴·추론 코드(A `l24_predict` q8v5 줄)는 그대로.

## 3. 무엇을 돌리나 (H9 2장 ①~⑤, ②만 B0)
코드: 공개 cl6 TPU 노트북(`aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public`, apache-2.0, 12-08 판; 우리 사본 `analysis_v19/TPU/kernel_cl6b`)의 `cl6_load.py`·`ntl_tpu.py`·큐를 그대로 쓰고 손잡이만 바꿈.

| # | 바꿈 | 값 | 까닭 |
|---|---|---|---|
| ① | 모델 | Qwen3-8B-Base(Kaggle Model `qwen-lm/qwen-3/Transformers/8b-base/1` = A가 추론에 쓰는 같은 바이트, 로컬 디스크로 복사 뒤 적재 R30′; 없으면 HF `Qwen/Qwen3-8B-Base`), keep **24 / 36**, depths **[2,4,6,8,12,16,20,24]**, max **384** | A q8v5 줄(`keep 24, layers LAYERS, max_len 384`) |
| ①′ | **A 추론 꼴 맞춤**(H9에 없던 세부, 공개 q8v5 `adapter_config.json`을 받아 확인) | **n_train 0**: LoRA r16 α32 dropout 0.05를 24층 전부의 q,k,v,o,gate,up,down에(위층 전부 학습 없음). **final norm 켬**(A q8v5 줄에 `no_final_norm` 없음 → hs[24]는 norm 뒤). **EOS 안 붙임**(A q8v5 줄에 `eos_id` 없음). **첫 토큰 항상 뺌**(A `mask[:, 0] = 0`; Qwen3는 BOS가 없어 첫 내용 토큰). **글 정리 안 함**(A는 test 글을 그대로 토큰화) | A `l24_predict`는 LoRA 델타만 합치고 다른 학습 가중치를 읽지 않음. 공개 q8v5 어댑터 116,434,760 B = r16 fp32 × 7투영 × 24층과 정확히 같음 → 공개 칸도 LoRA만. **그래서 H9의 "R52 차이(위층 학습 못 해서 −0.005 ~ −0.01)"는 q8v5 기준으로는 없음** |
| ② | fold | **B0 분할**(`out/v20/H7/judge/fold_B0.csv`, 540/539/540/540/540) | 공개 q8v5 fold 어댑터의 분할 = B0(v20-H7) → `q8v5_oof_B0.npz`와 짝 비교, #4(v20-H10 warm-start)와도 같은 fold |
| ③ | 풀 | Open Pool 판 20(`blkbeansoymilk/ntl-open-pool-v20`, sha256 `135ab360…`) 중 **nlm_pool_v2·nlm_pool_v5·train·test와 글 키(NFKC·공백·casefold sha256)가 안 겹치는 행**, `flag_kb_proxy`·`flag_train_prompt_regen` 뺌(v20-H2 `rows_nq8.py` 규칙), 키 중복 뺌 → **82,435행**. 클래스마다 **closest-first**(`max_sim_train_prompt` 높은 순, R52) 앞 `POOL_PER_CLASS = 10,000` → **77,820행**(gemini-3.8-flash만 10k에서 잘림, qwen3.8-max 809행 최소). ystsuji 0행 | spec 기본값. 안 본 행 = #4 warm-start와 같은 데이터 → 짝 비교가 깨끗함 |
| ④ | 일 | **6일**: f0..f4(B0) + **full**(학습 2,699행 전부, held-out 없음) | A는 q8v5에 f0..f4 + full 6개를 씀(full은 gaussian 머리 학습용 train 특징에도 쓰임) |
| ⑤ | 출력 변환 | 일마다 A 꼴 폴더 `q8v5_fK/`·`q8v5/`: PEFT `adapter_config.json`(공개 것과 같은 키) + `adapter_model.safetensors`(`base_model.model.layers.{i}.{self_attn|mlp}.{proj}.lora_{A,B}.weight`, fp32) + `heads.pt`(`norms.{i}.{weight,bias}`, `plain.*`, `centered.*`) + `meta.json`(`labels`) | A 코드 한 줄도 안 바꾸고 dataset만 바꿔 끼움 |

학습 손잡이(공개 cl6 = LoRA24 레시피 그대로): BS 15(같은 프롬프트 3개씩 묶음), CE(plain) + CE(centred), 클래스 가중 N/(K·n_c) 상한 5, AdamW 0.9/0.95, wd LoRA 0·머리 0.01, clip 1.0, warm-up 10 % → cosine 10 %, lr LoRA 1e-4·머리 1e-3, stage 1 = 풀 1 epoch(중간 점검 4번), stage 2 = 학습 fold 행 2 epoch, lr × 0.5(끝에 점검 1번). 층마다 checkpointing, 길이 통 8개, 재컴파일 가드 800 ~ 1600 step(새 컴파일 ≥ 5면 그 일 멈춤).

R52 남는 차이(못 옮김): 공개 q8v5의 학습 데이터(nlm_pool_v5 추정)·epoch·lr는 모름. 우리는 공개 cl6 레시피(LoRA24)를 씀. 예상 손실/이득 부호 모름(추정 ±0.01).

## 4. 판정 (결과 전 고정, R55: 성능 문턱은 결과 뒤 안 고침)
주 입력: 우리 B0 5 fold OOF(stage 2 끝 plain log-prob, 2,699행) **단독 BA**(argmax, 가중 BA = ntl_eval `wba`) vs `out/v20/H7/judge/q8v5_oof_B0.npz`(0.6142, = bank `m_q8v5` 0.6146), `ntl_eval.Base.delta`(프롬프트 단위 paired bootstrap 95 %) — `judge_h11.py`(k3_paired.py 방식, 블렌드·bootstrap 새로 안 씀). 라벨 순서: 우리 출력은 A 순서(sorted) → ntl_eval 순서로 바꿔 넣음.
- **A 칸 바꾸기 후보**: Δ ≥ **+0.010**이고 95 % 구간 아래 > 0 → 다음 주 GPU 0.3h로 check_swap + R54 확신도 가드(문턱은 그때 결과 전에 적음).
- **묶음**: 0 < Δ < +0.010.
- **FAIL**: Δ ≤ 0.
- **실행 판정**(먼저 봄): 6일 중 **≥ 5 done**이고 재컴파일 가드 멈춤 **0**. f0..f4 중 하나라도 없으면 OOF 판정은 그 fold를 뺀 행에서만 재고 "부분"으로 적음(판정 문턱은 같음).
- 보조(판정 밖): ntl_eval `--readers` 표(NQ8 위 nested, H9 1장 방식), fold별 BA, stage 1 끝 BA, 고침·망침.
- 중간 점검: 일마다 stage 1 held-out BA_zero 4번 + stage 2 끝 1번(로그 `job_fK.npz`).

## 5. 데이터·예산·시간
- TPU: 04:25 `kaggle quota` TPU 4.19h 쓰임 / 15.81h 남음(cl6b2 RUNNING 중). 12-12 09:00 KST에 사라짐.
- 시간 셈(추정): 8 rows/s/칩(H9 2장) → stage 1 77,820행 = **2.7h**, stage 2 ~4.3k행 × 2 epoch(f) / 5.4k(full) = 0.15 ~ 0.2h, 점검 예측 0.1h, 모델 복사·토큰화·컷 저장·컴파일 0.5h → **약 3.5 ~ 4h**(세션 1개, 6칩 병렬, 2칩 놂). 속도가 반(4 rows/s)이면 6.5h. 안전 멈춤 `TIME_LIMIT_H = min(8.3, 남은 TPU − 0.3)`(stage 1이 stage 2 시간을 남기고 멈춤).
- 메모리(추정): 칩 16 GB 중 bf16 24층 + 임베딩 10.5 GB + LoRA fp32·AdamW 0.5 GB + checkpoint 입력 1.1 GB + 한 층 재계산 약 1 GB ≈ 13 GB.
- GPU 0, 제출 0. CPU: 빌드·시험 4 ~ 6h 안.
- 외부 자료: 코드 `aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public`(apache-2.0, 12-08 판; 안의 LoRA24 부분은 elevenp1gff/name-that-llm-research MIT), 베이스 Qwen3-8B-Base(Apache 2.0), 풀 Open Pool 판 20(`crtproduction` 원, 우리 사본 `blkbeansoymilk/ntl-open-pool-v20`, CC BY-SA 4.0, sha256 `135ab360…`), 안 본 행 거르개 `dhruvtibarewal/nlm-matched-clean` nlm_pool_v2·v5(MIT; 로컬에서 행 고르기에만 씀), 기준 amanatar bank(CC BY-SA 4.0, sha256 `b966a2f0…`)·`q8v5_oof_B0.npz`(우리 H7 출력, 공개 q8v5 어댑터 `dhruvtibarewal/nlm-l24-adapters-v5` MIT). 남이 학습한 가중치는 학습에 쓰지 않음(베이스부터).
- 새 비공개 데이터셋 `blkbeansoymilk/ntl-v20h11-data`: 고른 풀 77,820행 parquet + `fold_B0.csv`(id·prompt_id·fold; train 글 없음). train 글 키 겹침 0 점검 뒤 올림.

## 6. push 규칙
- 계정 TPU 세션 1칸: `ntl-v19-tpu-cl6b2`가 RUNNING/QUEUED가 아니게 된 뒤 곧바로 push(cl6b2 안 지움, 출력 받기는 S1 일). 기다림은 앞쪽 `until … sleep 60` 루프.
- push한 TPU 커널은 48시간 안 지움(R49), 분 단위 탐침 안 함. 이번 주 안 돌면 같은 바이트를 12-12 주 첫 TPU로, 두 주 안 돌면 닫음.
- push 전 점검: CPU 시험 길(`REQUIRE_XLA False`, `QUICK`, 작은 Qwen3 몸통)로 학습 → 변환기 ⑤ → A `l24_predict` 꼴 적재 결과가 학습 코드의 예측과 같은지(로그 확률 최대 차 < 1e-3). 가능하면 Kaggle CPU 커널(쿼터 0)로 torch_xla import·작은 컴파일.

## 7. 기대
E ≈ +0.0002(H9 2장: PASS 0.2 × 돌 확률 × 첫 실행 성공; 지금은 TPU가 돌았으므로 돌 확률 0.5 → 약 0.8, 추정). 성공하면 LB +0.002 ~ +0.004(몫 0.19 × 단독 +0.01 ~ +0.02, 추정).
