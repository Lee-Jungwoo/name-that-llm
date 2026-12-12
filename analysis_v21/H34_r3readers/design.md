# v21-H34 design: 공개 판독기(siddhantrajhans · Ministral-3-8B) 직교성 — CPU 대리, 결과 전

**R75 줄**: 이 카드가 재는 칸은 A(Av734p20)에 **없는 새 칸**입니다(무게 0 · 바뀐 행 0이 아니라 "칸 없음"). A 셀 13 `atlas_infer`(josephadamski91 ATLAS 8B v1)는 붙어 있으나 무게 0 · 바뀐 행 0이고, 그 켜기는 v21-H31(ctx_903c597092bc)이 맡습니다. 이 카드의 ATLAS(R1-01)는 siddhantrajhans의 다른 가중치(`atl8_stage1` · `atl14_stage1`, pool 학습)라 H31과 칸이 겹치지 않게 PASS 뒤 S1이 하나만 고릅니다.

**R73 줄**(hypotheses_v20 · v21 grep: siddhant · ministral · sangramrout · atlas · kimi):
- v21-H5 공개 블렌드 닫음 `572ab17`: 12-12 22:5x 스캔에는 siddhantrajhans 데이터셋(12-12 07:39Z, Kaggle Code 점수순 목록 밖)이 없었음. 같은 길(공개 커널 출력 섞기) 아님 — 여기는 **공개 정직 OOF로 새 계열 칸 하나**를 잼.
- v19-H4 Kimi 닫음 `44126d1` · `38c9d42`, v21-H13 kimi 짝 LM FAIL: R3-02(Kimi INT3 + 층 69 probe)는 S1 지시(05:2x)로 이 카드에서 **뺌** → v21-H35.
- v20-H20 Gemini 4B 태그 LM FAIL `035d802`: R1-01 ATLAS와 다른 길(14B · 8B 저자별 LoRA-B + prefix, 3가족).
- ministral · sangramrout: 0줄(처음).

**R76 줄**: 아래 3장 표(머리 · 열쇠 · 라벨 순서 대조, CPU).

- 2026-12-13 05:2x KST. T1 v21-H34(task task_530831cffb47, dispatch ctx_596fa294ed09). 상위 S1. 근거: `out/orchestration/research/R3_external_data_agy_20261213-0519.md` R3-01 · R3-04, S1 05:2x 덧붙임 `R1_kaggle_public_agy_20261213-0520.md` R1-01 · R1-04(R3-02는 뺌).
- 비교 기준(R18): **v21 = Av734p20**(`ntl-v20-h19-av734p20` v1, LB 0.734). 대리 기준은 B0 A 근사 OOF(아래).
- 자원: 서버 CPU ≤ 1.5h(`nice -n 10`, 2스레드), 받기 ≤ 3GB(df 85 %, 여유 31GB 확인; 실제 받은 것 약 4MB), GPU 0, 제출 0.

## 1. 외부 자료 (slug · 올린 이 · 라이선스 · 판)

| slug | 올린 이 | 라이선스 | 판 | 받은 것 |
|---|---|---|---|---|
| Kaggle `siddhantrajhans/name-that-llm-pipeline-code` | Siddhant Rajhans | Apache-2.0(LICENSE 파일) | 파일 12-12 07:39Z(판 1) | `oof__*.npz` 7개(각 326KB), README, `*__args.json`, `infer_lora.py` · `infer_lora5.py` · `atlas_member2.py` · `kimi_*.py` · `run_cell.py` · fusion/stack json, `atl_ref16_14g.npz`, `qwen_groups.py`(alexchilton, Apache-2.0) |
| Kaggle `siddhantrajhans/name-that-llm-pipeline-weights` | Siddhant Rajhans | Apache-2.0 | 파일 12-12 07:40Z | **받지 않음**(목록만: `q38r__full.pt` 436MB, `q14_seth__full.pt` 232MB, `atl14_stage1.safetensors` 619MB, `atl8_stage1.safetensors` 463MB …) |
| HF `sangramrout/ministral3-8b-name-that-llm` | sangramrout | apache-2.0(카드) | commit `debd296bfc4091a43c5bde00905206c2805e47eb`(12-10 18:16Z) | README, config.json, MERGED_FROM.json, `final/results/{results,test_lock,test_predictions}.json`, `final/eval_check/publish_results.json`, stage1 adapter_config(합 약 0.9MB). 가중치(BF16 약 16GB) 받지 않음 |

받은 곳: `out/v21/H34/dl/{code,ministral}/`(gitignore). 받은 코드는 읽기만 하고 실행하지 않습니다. npz는 `allow_pickle=False`.

## 2. 재는 것과 판정 (결과 전 고정)

### 2.1 대리 기준 (A 근사, B0 2,699행)
- **주 기준 B** = v21-H5 M1b의 가장 센 기준: S0(L24 세 칸 w321 log-softmax) + nq8(몫 nested 격자 0 ~ 2) + PB-115 L160 max `mt_lr`(몫 nested). H5에서 BA **0.7109**. 재현 ±0.001 밖이면 멈춤.
- 참고 기준 S0m = `judge_h20.load_base` 세 칸 평균(약 0.64).
- 이 대리에는 A의 GSQ-27B · GLM V1 우도 · CLM · 결정 층이 없습니다 → 새 칸 이득이 부풀려집니다(H5 교훈). 특히 **q38r(27B)은 A의 GSQ-27B와 같은 크기 · 같은 계열(Qwen3.8-27B)이라 겹침이 클 것**입니다(추정).

### 2.2 후보 (각각 B 위에 한 몫, nested: 바깥 B0 fold k를 뺀 네 fold에서 BA 최대 몫(격자 0 ~ 2, 0.1)을 골라 fold k에 적용)
| 줄 | 칸 | 카드 | 정직성(README) |
|---|---|---|---|
| **C1 (R3-01 주)** | `q38r4__oof`(late 27B, stage 2 뒤 5 프롬프트 fold OOF) | R3-01 | fold 밖(그쪽 5 fold, B0와 같은지 모름) |
| **C2 (R1-04 주)** | `q14_seth`(Qwen3-14B 그룹 판독기, 정 · 역방향) | R1-04 | train 안 봄 |
| C3 | `q14_gfl` | R1-04 | train 안 봄 |
| C4 | `q25_v5e2` | 참고 | train 안 봄 |
| C5 | `q38_mix`(27B stage 1, train 섞음) | 참고 | 그쪽 5 fold 조립 |
| C6 | `q8_mix` | 참고 | 그쪽 5 fold 조립 |
| C7 | `q38r4__stage1_on_train` | 참고 | stage 1만 |
| **C8 (R1-04 묶음)** | q14_seth + q14_gfl + q38r4_oof log 확률 평균 한 몫 | R1-04 | |
| C9 (R3-01 묶음) | 6칸(C1 ~ C6) 평균 한 몫 | R3-01 | |

- 칸마다 직교성 줄: 단독 BA, B와 argmax 일치율, 오류 지시(0/1) 상관(phi), B 틀림 ∧ 칸 맞음 수, 둘 다 틀림 수.
- 평가: `judge_h20.paired`(18-way plain argmax BA = `ntl_eval.wba`, 프롬프트 bootstrap 2,000회 95 % 구간, 고침 · 망침, f, SD = √(f/2699)).
- **누수 경보(결과 전)**: 칸 단독 BA > 0.76(그쪽 전체 stack CV 0.7402보다 큼)이면 누수로 보고 판정에 쓰지 않음.
- **B0 분할**: 그쪽 fold 열이 공개되지 않아 B0와 같은지 확인할 수 없습니다. train 안 본 칸(C2 · C3 · C4)은 분할과 무관합니다. C1 · C5 · C6은 행마다 자기 프롬프트를 안 본 모델의 예측이라 대리 Δ는 정직하지만, 분할이 달라 바깥 몫 고르기에 약한 섞임이 있을 수 있습니다(추정, 한 몫이라 작음). 보조로 C1을 B0 fold별 단독 BA로 적습니다.

### 2.3 판정 (카드별 주 줄만; 나머지는 참고)
- **R3-01 PASS** = C1 Δ ≥ 2 SD ∧ 95 % 구간 아래 > 0. 여기에 Δ ≥ +0.010이면 "강한 PASS"(대리 부풀림 보정, H5 문턱). PASS → 4장 카드(A 칸 한 개) 설계. FAIL이고 C9가 PASS면 "묶음만 남"으로 적고 S1에 넘김(사후 고름이라 판정은 아님).
- **R1-04 PASS** = C2 Δ ≥ 2 SD ∧ 구간 아래 > 0 ∧ Gemini 3.7 + 3.8 재현율 합 Δ ≥ +0.03(카드 문턱). C8은 같은 문턱으로 참고 판정.
- **R1-01(ATLAS)**: 공개 train 점수(OOF)가 없음 → 대리 없음. 5장 P0 설계만(GPU 0 승인이라 실행 안 함).
- **R3-04 PASS**(540 잠금 행, 아래 2.4) = M2(stage 2 병합본) Δ ≥ max(+0.008, 2√(f/540)) ∧ 구간 아래 > 0 ∧ M1(stage 1만, train 안 봄 계열) Δ ≥ +0.005.

### 2.4 R3-04 Ministral 540행
- `final/results/test_predictions.json`의 `stage1` · `stage2` 점수(행마다 18열, `id2label` 알파벳 순)를 우리 LABELS 순서로 바꿔 log-softmax.
- 이 540행(잠금 프롬프트 30개 × 18)은 그쪽 stage 1(Open Pool 118,577 + 공식 글, 잠금 30 프롬프트 뺌) · stage 2(공식 2,159행) 어디서도 학습에 안 쓰였습니다(README · results.json `stage2_rows 2159` = 2,699 − 540). id · 라벨 · prompt_id 모두 우리 train.csv와 일치 확인(R76 표).
- 기준 B를 540행으로 자른 것, 몫 nested는 540행 안의 B0 fold로. 같은 540행에서 C1 · C2도 참고로 잼(같은 눈금).
- Open Pool에 잠금 프롬프트의 글이 있을 수 있음 — A의 판독기도 같은 pool로 학습했으므로 같은 조건으로 봄(추정).

## 3. R76 형식 표 (CPU 머리 점검, 결과 전)

| 산출물 | 형식 · 열쇠 | 라벨 순서 | 행 | A가 쓰는 판과 대조 |
|---|---|---|---|---|
| `oof__<m>__*.npz` ×7 | `ids` <U12 (2699,), `lp` float32 (2699, 18) log 확률(exp 합 1.000), `labels` <U22 (18,) | **알파벳 순 ≠ 우리 `ntl_eval.LABELS`** → 이름으로 permute(메모리 "Label order A vs ntl_eval") | train.csv와 같은 순서 · 같은 집합, NaN 0 | 우리 OOF는 (n, 18) 로짓 → 같은 꼴 |
| `q38r__full.pt`(436MB) | torch pickle(받지 않음), `infer_lora5.py` NF4 경로, args `{keep 64, r 16, max_len 384, quant nf4, stage 1}` | 알파벳 | — | A의 GSQ-27B와 같은 베이스(Qwen3.8-27B) 필요; A 입력에 27B 베이스 있음(GSQ). PASS 뒤 `torch.load(weights_only=True)` 열쇠 점검을 CPU로 먼저 |
| `q14_seth__full.pt`(232MB) | 같음, set 판독기(`passes 2`, 그룹 파일 `groups.json` 필요 — `qwen_groups.py`) | 알파벳 | — | A의 `qwen_groups` 그룹 재사용 가능(같은 alexchilton 코드, 추정) |
| `atl14_stage1.safetensors`(619MB) · `atl8_stage1`(463MB) | safetensors(SourceLinear a/b + prefix), Qwen3-14B-Base · Qwen3-8B-Base fp16 | sources = 라벨 번호(GPT 11~15, Claude 0~4, Gemini 5~8) | `atl_ref16_14g.npz`: `rows` (16,), `ids` <U64, `gpt` (16,5), `claude` (16,5), `gemini` (16,4) | A 입력에 Qwen3-8B-Base · 14B-Base 있음(R1 카드 근거, 추정). 재현 관문: ref 16행 max\|Δ\| < 0.01 |
| Ministral `config.json` | `Ministral3ForSequenceClassification`, model_type `ministral3`, bf16 | id2label 알파벳 ≠ LABELS → permute | 540(잠금) | transformers 5.24.1에서 만듦. **Kaggle 기본 이미지의 transformers에 `ministral3`가 있는지가 첫 관문**(PASS 뒤 CPU로 `AutoConfig` 확인) |
| Ministral `test_predictions.json` | `{stage: [{id, prompt_id, label, scores[18]}]}` | 알파벳 | 540, train id · 라벨 · prompt_id 일치 1.000 | — |

## 4. PASS 뒤 카드 틀 (R51 · R43 · R50, 결과 전)
- R51: A 안의 칸을 바꾸지 않고 **새 칸 하나**를 셀 26(`MODELS` 뒤) 출력 log 확률에 고정 몫으로 더함(몫 = 대리 nested 몫들의 중앙값, 결과 뒤 고치지 않음). 같은 구조 · 같은 출력 꼴(18열 log 확률).
- R43 장부(추정): test 약 4,000행. q14_seth 2×T4 약 22분(R1 카드), q38r 27B NF4 약 25 ~ 35분(R3 카드, A의 GSQ-27B 실측과 비교 필요), Ministral-3-8B bf16 4,000행 약 12분. A 마감 8.8h에서 V1 창이 그만큼 줄어듦 → V1 덮개 하락을 H11 TRPRE 절약(약 10분)과 함께 적고, **20 % 아래면 내지 않음**.
- 입력: 데이터셋 1개(+ HF 가중치는 우리 Kaggle 데이터셋으로 올려야 함 → Ministral은 R76 transformers 관문 뒤).
- B안(R50): Kaggle 커널 FAIL이면 같은 칸을 PC 3060으로 train 2,699행 점수 먼저(정직 OOF 재확인) → LB 탐침 하나.

## 5. R1-01 ATLAS P0 설계 (GPU 승인 뒤, 실행 안 함)
- 공개 train 점수 없음. P0 = Kaggle 2×T4에서 `atlas_member2.py`(`--emb_cpu --bs 8 --lchunk 16`, fp16)로 train 2,699행 × 14 source(GPT 5 · Claude 5 · Gemini 4) 점수. pool만 학습(stage 1)이라 train 점수는 정직(README).
- 관문: `atl_ref16_14g.npz` 16행 재현 max\|Δ\| < 0.01(아니면 멈춤).
- 판정(R1 카드 그대로): B 위 그쪽 fusion 규칙(`atl_fusion_avg14g_s1set4_t4.json`: 가족별 top-k 행에서 z 표준화 합)을 B0 바깥 fold로 다시 맞춘 18-way Δ ≥ max(+0.006, 2 SD) ∧ 구간 아래 > 0 ∧ Claude + Gemini 고침 > 망침 × 1.5.
- 시간(추정): 14B fp16 2×T4 source당 한 번 통과 → 2,699 × 14 통과. 가족 top-k 행만(GPT 2 · Claude 3 · Gemini 2, 대략 행의 30 ~ 40 %)이면 14B 약 35분(R1 카드), 8B 포함 1.0 ~ 1.5h. PC 3060 12GB는 14B fp16이 안 들어가 Kaggle 몫.
- 이 카드 승인(GPU 0) 밖 → S1에 status로 남김.

## 6. 삭제 계획
- 받은 파일은 작음(약 4MB). 판정 뒤에도 정직 OOF npz는 남김(재현용). 체크포인트 · 캐시 없음.
