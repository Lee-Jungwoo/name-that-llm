# v21-H55 결과: 정직 OOF 없는 공개 fold 어댑터 → 카드 5장 · PC 1h 카드 둘 준비 · 공개 OOF 다섯 CPU 즉시 판정(cardia 대리 PASS, 재현 관문 FAIL)

- 2026-12-13 10:53 ~ 11:1x KST. T1 v21-H55 (task task_c6dda609c57e, dispatch ctx_35e0d7947b4f). design `b349c8e`(결과 전) + 덧붙임 `bd12de3`(K3 문턱, 결과 전).
- 비교 기준: v21 = Av734p20(LB 0.734). 대리 B 0.7109 · **Bq = B + q38r4_oof 0.7309**(재현 ±0.001 안) · A 겹침 가드 Bq + lora24 0.7335.
- 자원: 서버 CPU 약 8분(`nice -n 10`, 2스레드), 받기 약 1.3GB(어댑터 10개 1.1GB `out/v21/H55/pc_in/` · cardia 특징 133MB · OOF 몇 MB), GPU 0, 제출 0. 받은 코드는 실행 안 함(npz `allow_pickle=False`, torch `weights_only=True`).

## 판정 입력

판정 입력: K3(design 4장) Bq 위 — **fc_cardia_q8 PASS(문턱 그대로)** +0.0137 [+0.0041, +0.0233] ≥ 2SD 0.0096, 고침 103 / 망침 66, lora24 가드 +0.0052 [−0.0026, +0.0133] > 0 · ut_lora_v3_q8 FAIL −0.0018 [−0.0048, +0.0011] · ar_model1_q8i FAIL −0.0022 [−0.0048, 0.0000] · g4_qwen3_4b FAIL −0.0026 [−0.0059, +0.0007] · g9_qwen35_9b_f01(1,079행 참고) −0.0037 | **결과 뒤 R76 재현 관문(R55 참고): cardia 공개 머리 × 공개 OOF 특징으로 공개 oof_probs 재현 FAIL**(최선 = abs·rel 평균 + 참 prompt 묶음 중심화, argmax 일치 0.81; 묶음 중심화 없으면 0.63) → 그 OOF의 몫은 test에 없는 '참 prompt 묶음' 신호일 가능성(H44 s6 꼴) | K1 q8v7 · K2 glm9v3 GPU 0(스크립트 · R80 dry-run PASS, S1이 PC로 띄움)

## 1. K3 공개 정직 OOF 다섯 (`measure_pub_h55.py`, `logs/measure_pub_h55.log` · `measure_pub_h55.json`)

| 줄 | 행 | 단독 BA | Bq 일치 | 오류 φ | Bq 틀린 행 정확도 | B 위 Δ | **Bq 위 Δ [95 %] 고침/망침 (2SD)** | lora24 가드 위 | Bq 위 낮은 확신 25 % | Gemini 4종 Δ | 판정 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fc_cardia_q8 (Qwen3-8B 4bit QLoRA 5-fold, Apache-2.0) | 2,699 | 0.5293 | 0.526 | **0.290** | 0.291 | +0.0159 [+0.0059, +0.0256] | **+0.0137 [+0.0041, +0.0233] 103/66 (0.0096)** | +0.0052 [−0.0026, +0.0133] | +0.0048 | +0.0367 | **PASS** |
| ut_lora_v3_q8 (Qwen3-8B 두 단계 LoRA24, Apache-2.0) | 2,699 | 0.5594 | 0.640 | 0.460 | 0.183 | −0.0004 | −0.0018 [−0.0048, +0.0011] 6/11 (0.0031) | 0.0000 | 0.0000 | −0.0033 | FAIL |
| ar_model1_q8i (Qwen3-8B instruct 36층 8깊이, Apache-2.0) | 2,699 | 0.5405 | 0.615 | 0.452 | 0.169 | +0.0007 | −0.0022 [−0.0048, 0.0000] 3/9 (0.0026) | 0.0000 | 0.0000 | −0.0017 | FAIL |
| g4_qwen3_4b (gougou1 5-fold, CC0) | 2,699 | 0.4368 | 0.470 | 0.261 | 0.223 | −0.0007 | −0.0026 [−0.0059, +0.0007] 7/14 (0.0034) | 0.0000 | −0.0033 | −0.0033 | FAIL |
| g9_qwen35_9b_f01 (gougou1 fold 0 + 1, CC0) | 1,079 | 0.4089 | 0.457 | 0.263 | 0.192 | 0.0000 | −0.0037 [−0.0084, 0.0000] 0/4 | −0.0083 | −0.0019 | −0.0083 | 참고(부분) |

- 정렬 관문: cardia targets = train 라벨 2,699/2,699, 나머지 단독 정확도 0.41 ~ 0.56(≥ 0.35) → 모두 통과. 누수 경보(단독 > 0.76) 없음.
- 같은 백본 · 같은 L24 레시피(ut · ar)는 Bq 위에서 0 아래 — H44(halley · WeMM)와 같은 꼴. **9B 나머지 fold(K4) GPU 카드는 안 냄**(부분 행에서도 −0.0037, 가드 위 −0.0083).

### 1.1 cardia 결과 뒤 점검 (R55: 판정 안 바꿈, `supp_cardia.py` · `gate_cardia.py` · `supp_cardia_split.py`, `logs/`)
- 안정성: B0 fold별 Δ +0.0167 · +0.0091 · +0.0130 · +0.0074 · +0.0222(모두 +), 행 섞은 대조 5회 −0.0037 ~ 0.0000, 고정 w 0.5 / 1.0 / 2.0 = +0.0052 / +0.0085 / +0.0137, 격자 0 ~ 4로 넓히면 w 2.4 ~ 3.0 · +0.0174 [+0.0067, +0.0278]. 무게가 격자 끝(2.0)에 붙음.
- **R76 재현 관문 FAIL**: 머리 꼴 = 깊이 18 · 27 · 36 평균 특징 12,288차 → LayerNorm + 선형 'abs' 머리와 'rel' 머리(설명 없음). 5 머리 × 특징으로 공개 oof_probs를 다시 내 봄(가장 맞는 머리 고름):
  - abs만 일치 0.63(max|Δp| 중앙 0.278) · rel(묶음 중심화 없음) 오차 중앙 0.288 · **rel(참 prompt 묶음 18행 평균 뺌) 0.75 · abs·rel 평균(참 묶음) 0.81(중앙 0.076)** — 어떤 식도 1e-3 안 재현 0행. topic_antibodies 16방향 빼기는 더 나빠짐(0.71).
  - README의 StratifiedGroupKFold(shuffle 없음 · 씨앗 0 ~ 49 등 56가지)로 분할을 되찾아도 최선 일치 0.77 < 0.95 → 분할 · 정확한 식 모름.
  - 읽기(추정): 공개 OOF는 '참 prompt 묶음으로 중심화한 rel 머리'를 섞은 값일 가능성이 큼. train prompt 하나 = 18행 = 라벨마다 한 행이라, 참 묶음 평균을 빼는 것은 test에 없는 구조 정보(test엔 prompt_id 없음, A는 qwen_groups로 되찾은 묶음만; H14 −0.020이 '묶음 안 라벨 구조' 가정이 test에서 틀림을 보임). H44 V1 · V2 s6(참 묶음 6행, Bq 위 +0.013 ~ +0.014)과 같은 크기 · 같은 꼴(낮은 φ, Gemini 몫 큼). → **대리 PASS를 A 이득으로 읽지 않음.**

## 2. 카드 (E × p는 추정; LB 환산 = 대리의 1/4 ~ 1/3, H34 · H5 경험)

### 카드 1 — K5 cardia 'abs만' 정직 OOF로 다시 재기 (PC 3060 1h, 다음 카드 1순위)
- 가설: cardia의 Bq 위 +0.0137 중 test로 옮겨지는 몫(묶음 정보 없는 abs 머리 몫)이 2SD를 넘는다.
- 바꾸는 요소 하나: 공개 oof_probs 대신 **우리가 fold 어댑터로 다시 낸 abs 머리 OOF**(묶음 중심화 없음). 분할은 v20-H7 judge(5 어댑터 × 전 행)로 되찾음.
- 자원: PC 3060, Qwen3-8B-Base(있음) 4bit 또는 fp16 + 임베딩 CPU, 36층 전부(깊이 36까지 읽음) × 5 어댑터(각 175MB) × 2,699행 ≈ 13.5k 통과 × 0.25 s ≈ 56분 → **쿼터 2개(1,350행)로 1h 안**(judge MIN_Q 2). Colab T4 fp16(16.4GB) 안 들어감 → 4bit(그쪽이 4bit QLoRA라 오히려 같은 꼴).
- P0 문턱(결과 전에 다시 커밋): G1 재현 = 우리 특징 vs 공개 oof_features 같은 행 코사인 중앙 ≥ 0.99(그쪽 특징이 어느 fold 모델에서 나왔는지 judge 분할로 맞춤) ∧ abs OOF 단독 BA 0.45 ~ 0.60 → PASS = abs OOF Bq 위 Δ ≥ 2SD ∧ 구간 아래 > 0 ∧ lora24 가드 > 0. 참고 줄: rel을 **A식 되찾은 묶음**(qwen_groups 흉내)으로 중심화한 판.
- E × p: abs 몫이 남으면 대리 +0.004 ~ +0.008 → LB +0.0015 ~ +0.002, p ≈ 0.2(재현 · 묶음 몫 · 시간 장부 셋) → **+0.0004**. 이 T1의 카드 중 가장 큼.
- R43(PASS 뒤): 8B 36층 4bit 5 어댑터 × 낮은 확신 1,000행 2×T4 ≈ 0.12 ~ 0.2h → q38r 칸(0.28 ~ 0.34h)과 함께면 A 여유 0.44h를 넘음 → **어댑터 1 ~ 2개 또는 q38r 칸과 행 나누기** 판만. 아직 짓지 않음.
- R73: H44(e858704) s6 참 묶음 스택 '참고 줄'이 같은 걱정으로 판정에서 빠졌음 — 같은 함정을 피하려고 abs만 잼. R75: cardia 이름 A 코드 0회(새 칸). R80: 커널 아님(PC), 재현 관문이 그 몫.
- 코드: 그쪽 학습 · 추론 코드는 공개 안 됨(공개 노트북은 감사용 1셀). 머리 꼴 · 깊이는 `gate_cardia.py`에서 읽힘(깊이 18 · 27 · 36, LayerNorm + 선형). 풀링(평균 · 마스크 · BOS)은 추정 → G1 코사인 관문이 잡음. **스크립트는 이 T1에서 안 지음**(S1이 고르면 다음 T1).

### 카드 2 — K1 mathleteutd q8v7 fold 어댑터 정직 OOF (PC 1h, **띄울 준비 끝**)
- 가설: A L24 꼴과 같은 구조(Qwen3-8B 24층 LoRA24, 저자 OOF 0.621 > A q8v5 0.614)지만 다른 stage-1 자료(`mathleteutd/ntl-public-pool-v2`)라 Bq 위 몫이 남는다.
- 실행물 `run_pc55.sh q8v7` + `probe_l24.py`(v20-H7 = A l24_predict 사본) + `measure_h55.py`, R80 dry-run PASS, measure selftest(q8v5 넣으면 FAIL) OK. 문턱 design 2.2 · 2.3.
- 띄우기: 서버 `tools/workflow/wsl_sync.sh push out/v21/H55/pc_in/q8v7_f0 … q8v7_f4 out/v21/H55/pc_in/SHA256SUMS_q8v7` → `ssh linux@6p-wsl 'cd /home/linux/jw/name-that-llm && git pull -q --ff-only --rebase=false && nohup bash analysis_v21/H55_foldoof/run_pc55.sh q8v7 > /dev/null 2>&1 &'`. 끝 표시 `out/v21/H55/pc/run_q8v7.log` '== H55 PC DONE q8v7' / '== H55 PC FAIL q8v7'. 산출 `out/v21/H55/pc/q8v7_lp.npz` → 서버 `analysis_v20/H7_v5fold/judge.py out/v21/H55/pc/q8v7_lp.npz out/v21/H55/judge_q8v7` → `measure_h55.py q8v7`.
- E × p: K3에서 같은 레시피 ut(−0.0018) · ar(−0.0022)가 FAIL → p ≈ 0.07, **+0.0001**. 정보 값 위주(L24 공개 fold 어댑터 갈래 닫기).

### 카드 3 — K2 mathleteutd glm9v3 fold 어댑터 정직 OOF (PC 1h, 준비 끝, 베이스 받기 10GB)
- 가설: A에 LoRA로 학습한 GLM-4 판독기가 없으니(A glm9b = 얼린 인코더 특징뿐) 백본이 다른 몫이 남는다.
- `run_pc55.sh glm9v3`: HF `zai-org/GLM-4-9B-0414` rev `645b8482`(MIT) shard 1 · 2만(embed + 0 ~ 19층, keep 20; lucasboesen trunc25의 원본), 인덱스 잘라 씀, PC df < 72 % 필요. pc_in `glm9v3_f0..f4` + `SHA256SUMS_glm9v3`.
- E × p: H44 halley glm9b_p4(같은 GLM-4-9B LoRA, 0.587) Bq 위 −0.0037 → p ≈ 0.06, **+0.0001**. Colab T4는 fp16 keep 20 ≈ 10GB라 들어감(받기 10GB가 Colab 1h 안에서 큼 — PC가 나음).

### 카드 4 — prvsiyan Qwen3-8B L24 ctr fold 어댑터 둘 (안 냄)
- `ntl-own-expert-l24-filtered-20261123`(저자 OOF 0.5746, sealed 270행 0.563, CC BY-SA 4.0) · `ntl-qwen8b-comp-only-v4-folds-1122`(0.4577). 자체 형식(safetensors 하나에 LoRA + 머리, `concat8` 풀링, ctr 삼중항)이라 probe 새로 짜야 함. 단독이 H44 R3b-02 단독 문턱 0.61 아래 · 같은 L24 레시피가 K3에서 FAIL → **E × p ≈ 0, 안 냄**(K1이 PASS면 다시 봄).

### 카드 5 — cedricyux Qwen3-14B D04 5-fold (보류)
- `ntl-v33-m6-d04-adapters-public`(베이스 `ky8ori/qwen3-14b` rev 40c06982, 24블록, attention LoRA만, 머리 5개). 라이선스 칸 unknown(설명에 "Apache-2.0"), 저자 OOF 숫자 없음. 14B 24층 fp16 ≈ 17GB → T4 · 3060 모두 4bit 필요. 같은 계열 q14v5 · q14_seth가 이미 B · H34에 있음. **E × p 미정(≈ +0.0001), 보류.**

## 3. 순서 제안 (R53: 기대 × 확률 큰 것부터)
1. 카드 1(cardia abs 재측정) 스크립트 짓기 → PC 1h. 2. 카드 2(q8v7) — 바로 띄울 수 있으니 PC가 비면 먼저 돌려도 됨(1h, 정보 값). 3. 카드 3은 카드 2가 묶음 이상일 때만.

## 4. 외부 자료
- Kaggle `mathleteutd/ntl-two-stage-lora24-members-q8-glm9`(other; 설명: 어댑터는 베이스 라이선스 상속 — Qwen3-8B-Base Apache-2.0, GLM-4-9B MIT), 파일 12-08 06:26Z — `q8v7_f*` · `glm9v3_f*` 1.1GB(`out/v21/H55/pc_in/`, sha256 목록).
- `fcscardia/cardia-qwen3-lora-v1`(Apache-2.0, 12-05) — oof_probs · targets · labels · oof_features(133MB) · head_fold0..4 · topic_antibodies · lora_fold0 adapter_config.
- `utkarshkviim/ntl-lora-v3-qwen3-artifacts`(Apache-2.0) lora_oof_logits · folds · cfg · blend. `arumpuri/ntl-model1-v1`(Apache-2.0, 12-11) oof logits · fold id · meta. `gougou1/ntllm-4b-soft` · `ntllm-9b-soft`(CC0).
- HF `zai-org/GLM-4-9B-0414` rev `645b8482`(MIT) config · index만(서버), `Qwen/Qwen3-8B-Base` index만(dry-run). Kaggle 커널 `lucasboesen/name-that-llm-glm4-9b-trunc25` 출력 json 셋 + 로그(trunc_info: 원본 zai-org/GLM-4-9B-0414).

## 삭제함
- `out/v21/H55/judge_selftestq8v5/`(selftest 입력 사본 0.2MB) — 지움. `out/v21/H55/cardia_recon/`(분할 못 되찾은 재구성 OOF 3개, 참고 전용) — 지움. 체크포인트 · 캐시 없음.
- 남김: `out/v21/H55/pc_in/`(1.1GB, 카드 2 · 3 입력 — 판정 뒤 PASS 아니면 지움), cardia `oof_features.npy` 133MB(카드 1 G1 관문 입력).

## 덧붙임 (v21-H57, 12-13 12:1x): 카드 2 K1 q8v7 결과 — 재현 PASS, Bq 위 FAIL
- 11:33 PC FAIL(meta tensor)은 v21-H57이 고침(`e889713`: 적재를 feats_q8 꼴 cuda:0 한 장치로). 11:49 다시 띄움 → 20/20 · 17분.
- judge: GK 분할 일대일 · 차이 ≥ 0.117 · 순도 1.000 → "fold 다름 PASS(GK)". G1: 단독 0.6209(저자 0.621) 통과.
- 판정 입력(design 2.3 문턱 그대로): Bq 위 **+0.0000**(nested 몫 다섯 fold 모두 0) → **FAIL**. 참고 B 위 −0.0033 [−0.0067, −0.0004] 2 / 11, lora24 가드 0.
- 자세한 것: [../H57_q8v7fix/result.md](../H57_q8v7fix/result.md). 삭제: pc_in q8v7 어댑터 580 MB(서버 · PC).
