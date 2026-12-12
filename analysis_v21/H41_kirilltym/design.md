# v21-H41 design: kirilltym 06:18 새 판(V27) 통째 사본 `Avkir` 준비 (결과 전, 12-13 07:2x)

- **R75 첫 줄(실행 중 판의 무게 · 스위치 · 바꾼 행)**: 사본 카드라 A의 칸 하나를 바꾸는 것이 아니라 판 전체를 바꿉니다. V27 스위치 `USE_STREAMED_GLM` · `USE_KIMI` · `USE_ATLAS` = True, `MIX_FROM 10`, `GLM_ALPHA 0.55`, `CLM_W 0.60`(셀 2). test에서 각 단계가 바꾼 행 수는 볼 수 없습니다(채점 런 로그 비공개, 공개 버전 출력은 FAST_COMMIT 3행뿐). 그래서 9h 장부(4장)로 "이 노드에서 그 단계가 돌기나 하는지"를 대신 적습니다.
- 가설 한 줄: IceFire Ember 위에 GLM INT4 스트림 · Kimi INT3 · ATLAS 4B 결투 · 2^18 DP를 꿴 kirilltym V27을 그대로 내면 LB가 Av734p20(0.734)보다 높다.
- 바꾸는 요소: 판 전체(공개 판 통째 사본, R64). 우리 고침은 메타뿐(셀 92개 바이트 그대로).
- 기준(R18 · spec_v21): **v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734)**.
- 근거: `out/orchestration/research/R1_kaggle_public_20261213-0650.md` 카드 1 · 2장 1번.

## 1. 받은 판

| 항목 | 값 |
|---|---|
| 노트북 | `kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets`, **V27** "GLM, Kimi and ATLAS on close calls", run 381952214, 12-12 21:18 UTC(= 12-13 06:18 KST), COMPLETE(커밋 178 s = FAST_COMMIT) |
| 받기 | `kaggle kernels pull -m` 12-13 06:52 KST → `src/`, ipynb sha256 `3394f032…de960`, 92셀 |
| 라이선스 | Apache 2.0(마지막 마크다운 셀), 입력마다 제 라이선스(아래 표) |
| 앞 판 | V25 381866758(IQ3 + DP + GPT class LM), V26 381895088(INT4만, 12-12 18:17 UTC) |
| 공개 LB | 커널 `bestPublicScore` **0.706**(내부 ListKernels, 07:0x) — 옛 판 점수로 봄. V25 ~ V27 판별 점수는 API에 없음 → **V27 공개 LB 미확인**. Code 점수순 100위 안에 없음 |

## 2. 외부 가중치 · 입력 35개 (R76 대상, 판 = V27 커밋 dataSources)

| 칸 | 입력 | 판 | 라이선스 |
|---|---|---|---|
| 대회 | name-that-llm | databundle 21882184 | 대회 규칙 |
| 데이터셋 | lightningv08/ntl-olmo2-native24-final-inference-assets | v34(12-12 01:39 UTC, 최신) | Other |
| | sanpier/ntl-classlm-gpt4 | v1 | Apache 2.0 |
| | nuridudak/ntl-q14-lora-v4 | v1 | Other |
| | lumibee/ntl-prefixb-full-115 | v1 | CC0 |
| | nishantdahal/ntl-handwriting-blend | v1 | CC BY-SA 4.0 |
| | dhruvtibarewal/nlm-l24-adapters-v5 | v1 | MIT |
| | jinghengwu/ntl-flash-iq3xxs-segs · ntl-glm53-iq3xxs-segs-a · -b | 각 v1 | Unknown(GLM-5.3 가중치 파생) |
| | teddybrown414/glm53-user-prefix-likelihood-ntl-train | v1 | CC BY 4.0(CPU 점검만) |
| | siddhantrajhans/name-that-llm-pipeline-code · -weights | 각 v1 | Apache 2.0 |
| | harshitakumari256/ntl-atlas-bundle | v1(10-24) | CC BY-SA 4.0 |
| 노트북 | estopadilla/ntl-glm-prefix-ab | v2 run 369866875(최신 = V27 고정) | 노트북 출력 |
| 모델 | qwen-lm/qwen-3 8b-base · 14b-base · 4b-base, qwen-3-embedding 8b, qwen2.5 14b | 각 v1 | Apache 2.0 |
| | alexchilton/llama-3-1-8b-base | v1 | Other(Llama 3.1) |
| | rameshln/ntl-glm53-int4-store int4-g64-p1..p6 | 각 v1 | Other(GLM-5.3 license) |
| | andy2709/kimi-k3-int3-t4 int3-t4-p0..p6 v1, **p7 v2** | 메타에 판 고정 | Other(Kimi K3 License) |

- 데이터셋 13개 중 12개는 판이 하나뿐이고, lightningv08은 v34가 V27 실행 전부터 최신입니다. 우리 API push(슬러그만, 판 고정 불가)도 같은 바이트를 붙입니다. 모델 20개는 메타에 판이 들어 있습니다.
- R76 대조(`r76_kir.py`, 가중치 본문 0바이트): Kimi는 v21-H35 머리 기록, INT4는 v21-H36 머리 기록을 다시 씀. 새로 받는 것: ATLAS 어댑터 safetensors 머리, `kprobe_d9_69_c01.npz`(1.2 MB), ATLAS `atlas_config.json` · `oof_all.parquet` · `atlas_core.py`(합 0.6 MB), Qwen3-4B-Base `tokenizer.json`(HF, 7 MB). 문턱: kirilltym 자체 검사 함수(`kimi_plan.verify_inputs` · `paired_reader.assets` · `atlas_duel.read_config/attach` · `duel_apply`)가 요구하는 해시 · 조각 · 열쇠가 지금 저장소와 모두 맞음.

## 3. Av734p20과 단계 대조 (R75, 코드 diff · `logs/diff_infer_norm.txt`)

| 단계 | A = Av734p20(V46 사본) | Avkir(V27) | 판정 메모 |
|---|---|---|---|
| 입력 수 | 48(데이터셋 28 · 노트북 10 · 모델 9 · 대회) | **35**(13 · 1 · 20 · 1) | A 쪽 31개 빠짐(죽은 입력), 새 14 = INT4 6 · Kimi 8 + 데이터셋 7 |
| Open Pool | 우리 판 20 고정(assert) — 블렌드에 안 닿음(v21-H3) | **없음**(입력 · 읽기 0) | 고정할 칸 없음 |
| S10 판독기 6개 · 무게 | q14v5 3 · q8v5 2 · ll8v5 1 · n14b 2.5 · q25_14 1 · deb 1 | 같음 | 같은 어댑터 · 같은 설정 |
| prefit 표 3개 | svc4 12 · tfidf 0.25 · distort 0.10 | 같음(`ntl660_readout.py` AST 같음) | |
| native 0.40 · GSQ 27B 3.25 % · group sim 0.70 · sinkhorn 0.30/0.35 · adapt 1.0/0.15 | 있음 | 같음 | |
| S10 마감 | 없음 | **native ≤ 7.0h, GSQ 시작 ≤ 4.5h, GSQ 5,400 s** | 느린 노드에서 V1 창 보호(새) |
| prompt Gauss 머리 | n ≤ 5 정확(injective 표) + EM | **2^18 집합 DP 정확(n ≤ 5) + n ≥ 10에서 DP 0.5 + EM 0.5(MIX_FROM 10)** | v21-H29 K2: DP · MIX − E2 +0.0004 · +0.0007(잡음, 닫음 제안) |
| V1 GLM 우도 | IQ3 GLM + IQ3 Flash, 160토큰 캡, α 0.50(꼬리 +0.10), 덮개 상한 0.40(실효 0.243) | **INT4 GLM 한 패스 스트림 + Flash IQ3, 같은 토큰 파일 512캡, α 0.55(→ 0.65), TOKEN_LIMIT 184k, 앞 20 % 고정 + 뒤 0.60 완화 순서, 실패 시 앞 파일 유지** | v21-H36 대리 +0.0071(2SD 경계, 묶음 + 시간 카드) |
| APEX(형제 잔차 · 활자 · Fable 되돌림 · 형제 odds 0.55) | 있음 | 같음(상수 같음) | |
| **Kimi-K3 INT3** | 없음 | **층 69 probe × 0.10 + Kimi − GLM offset, 104,000 position, 후보 = kimi top-3 · 차 < 2 · 1위 GLM 아님, 가드(읽은 행 25 % · test 8 %)** | v21-H35 P0 진행 중 |
| GPT class LM | CLM_W 0.5, 288토큰 머리 + **전체 글 머리**, **GPT 문체 n-gram LM(`gpt_writing_style.py`)**, **같은 prompt 결정** | CLM_W **0.60**, 288토큰 머리만, 문체 LM · 같은 prompt 결정 **없음** | R1 카드 1 ③: Ember에 V46 GPT 문체 LM · 전체 글 class LM이 없음 → **확인됨**(빠진 단계 있음) |
| **ATLAS 4B 결투** | 8B `atlas_infer` 꺼짐(v21-H31 닫음) | **차 < 1.75 쌍만, 0.40 × 보정 대비(±8), ≤ 500k position, 780 ~ 1,800 s, 가드** | train 재현 +15행(아래 문턱) |
| 죽은 코드 | comp_stack(comp_w 0), in-notebook tfidf/svc/distort(무게 0), atlas_infer(off) | 지움 | 결과 무관 |

- R1 카드 1 ③ 규칙대로 **"사본 + 그 단계(문체 LM · 전체 글 머리)" 판은 짓지 않고 사본만** 준비합니다.

## 4. 9h 장부 (`ledger_h41.py`, (추정), GPU 0)

저자 상수: S10 마감 7.0h, V1 마감 8.8h, V1 = INT4 1,450 s + 맞춤 145 s + Flash 1.25 × (638.4 + 0.01172 × Σ(n + 29)), Kimi 문은 `9h − 30분 − 지금 ≥ 3,000 s`(probe) / `≥ 4,000 s`(전체), CLM 마감 9h − 15분 · 최소 20분, ATLAS 문 `9h − 10분 − 지금 ≥ 780 s`. 우리 S10 = **6.7h**(v21-H11, A 실효 덮개 0.243에서 거꾸로 셈, 빠른 노드). 결과는 result.md에.

## 5. 판정 틀 (결과 전 고정)

- **CPU 재현 문턱(R1 카드 1 P0)**: ① `check_duels.py --keep-kimi`: 471쌍 · 47 바뀜 · 25 고침 · 10 망침 · BA 0.66906 → 0.67461 정확히 같음. ② `check_glm.py`: INT4 3-way log loss 0.1808 ± 0.01, IQ3 0.2096 ± 0.01. ③ `check_kimi_plan.py`: 177 중 104 → 177, 297/300. ④ `check_prompt_dp.py`: 예시 확률(0.25 · 0.5625 · 0.1875 / 0.6667 · 0.1458 · 0.1875)과 집합 수(988 · 12,616 · 106,762 · 262,144). ⑤ R76: 35개 입력 모두 살아 있고 저자 검사 해시와 같음.
- **사본 준비 PASS** = ① ~ ⑤ + `check_avkir.py` 전부 PASS(셀 바이트 같음 · 메타 차이만 · FAST_COMMIT 흉내 · expq.validate 0).
- **장부 경고(결과 전)**: 우리 S10 6.7h에서 Kimi 문(≥ 3,000 s)이 안 열리면 "이 노드에서 Avkir ≈ V26(INT4) + DP + ATLAS(일부) − 문체 LM"으로 적고 기대 LB를 V26 쪽으로 낮춥니다.
- **LB 문턱(R1 카드 1, 결과 전)**: S1이 R64(공개 V27 LB ≥ 0.736 확인) 또는 R67 탐침으로 낼 때 — ≥ 0.738 채택 · v22, 0.735 ~ 0.737 재제출 1회로 확인, ≤ 0.733 닫고 H35 · H36 직접 짓기로 돌아감.
- 이 T1은 push · 커밋(Kaggle) · 제출을 하지 않습니다. 요청서 `req/avkir.json`은 쓰기만 하고 expq에 넣지 않습니다.

## 6. R73 grep (같은 칸 · 같은 길 닫힘 여부, hypotheses_v21 1a8b0f4)

- v21-H31(ATLAS 8B 켜기): **닫음** — 8B는 무게 0 · KeyError. 4B 결투는 B + q38r4 위 +0.0011 [−0.0011, +0.0037] 묶음 → 이 카드는 저자 구현 그대로라 같은 길 아님.
- v21-H29 K2(DP로 E2 바꾸기): 닫음 제안(잡음). Avkir는 DP를 바꾸지 않고 저자 판 그대로 씀.
- v21-H36(INT4): 묶음 + 시간 카드. v21-H35(Kimi): P0 진행 중. 사본 카드 자체(R64 통째 사본)는 닫힌 줄 없음.

## 7. 예산

서버 CPU ≤ 1h(`nice -n 10`, 실제는 공유 서버 load 10 ~ 15라 벽시계가 늘어남), 받기 ≈ 9 MB(가중치 본문 0), GPU 0, 제출 0. LightGBM · tokenizers는 scratch `pylib`에 따로 깔고 PYTHONPATH로만 읽음(공유 .venv 안 건드림).
