# v21-H29 결과: 공개 최신판 부품 차이 (12-13 05:08 ~ 06:1x KST)

- T1 task_5b5453bd4e0d, dispatch ctx_da48c1c80f1f. design `befcf61`, 덧붙임 `0d97283`(K1) · `11e727f`(K4) · `718f692`(K5) · `d8d8767`(K2). 모두 결과 전 커밋.
- 기준: v21 = Av734p20(V46 사본, LB 0.734). 대리 틀: B0 A 근사 OOF(mean3, BA 0.6402, `judge_h20.load_base`).
- 자원: 서버 CPU 약 1.2h(nice 10, 대부분 1 ~ 2 프로세스; 05:52 ~ 06:00에 K2가 K5와 함께 돌아 약 8분 동안 2 프로세스), GPU 0, 제출 0. 받은 것 약 61MB(노트북 13개 · 메타 약 4MB, siddhantrajhans 코드 47MB, teddybrown 흔적 14MB), df 84 %.
- 외부 자료(읽기만, 노트북 실행 안 함):
  - kirilltym `lora-glm-exact-prompt-matching-in-2-18-sets`: Apache 2.0, 12-12 17:01Z 판. ops_pub_seen의 v25 주장은 0.735이고, 지금 판은 V25 뒤 INT4 판이며 점수는 확인하지 못했습니다.
  - siddhantrajhans `name-that-llm-pipeline-code` v1(Apache 2.0, 12-12).
  - teddybrown414 `glm53-user-prefix-likelihood-ntl-train` v1(CC BY 4.0, 11-23).
  - areebbb `0-735-the-model-lineup` v69, sanpier `0-734-glm-ramp…` v5, mzishran v19, dennis6886, potterhan, alexchilton, leeyang1, zhengguangxi, mizeroluckygall, banany338, zhurunda: 모두 Apache 2.0 계보입니다.
  - 남의 학습 가중치는 쓰지 않았습니다. kirilltym 모듈 일부(`predict_pb115` · `compute_hybrid_delta` · `paired_matrix` · `distinct_marginals`)는 CPU에서 train 행에만 불렀습니다.

## 1. diff 요약 (`logs/diff_pub.log` · `diff_pub2.log`, 판별 diff는 `logs/diff_*.diff`)

| 판 | V46 대비 | 부품 판정 |
|---|---|---|
| areebbb 0.735(V66) · 0.734, IceFire, sanpier v5, dennis6886(α 0.525), potterhan 0733, mzishran, mizeroluckygall, banany338, zhurunda k30 | 모듈 15 ~ 17개가 바이트 같습니다. GLM 몫 0.50 → 0.55, CLM_W 0.5 → 0.6만 다르고 GPT 문체 모듈(`gpt_writing_style.py`)은 뺐습니다. n_exact 5 · CLM은 V46에 이미 있습니다 | **무게만 → R69 카드 없음**. areebbb 본문에 따르면 같은 코드가 0.735와 0.733으로 나왔습니다(잡음) |
| alexchilton · zhengguangxi | 19 모듈이 같습니다. zhengguangxi는 `--sinkhorn 0.30 → 0.00` 하나만 다릅니다 | 무게만(R69), Sinkhorn 다시 맞추기는 H7 K1에서 닫힘(R73) |
| leeyang1(sakurahg) | V51 계보에 Gemini Flash 셋 · Claude 가족 crowding(4σ 띠 · 여유 0.60 · 상한 4 %)을 더했습니다 | **R75 0행**: A 근사 OOF 2,699행에서 기대 수와 목표의 차가 띠(40 · 44)를 넘는 칸이 0입니다(`logs/r75_famcrowd.json`). V51 crowding(Av734b LB −0.002), H7 K2 무리 안 균형 −0.0004와 같은 길(R73) → 카드 없음 |
| mzishran V7 | GPT 넷 단어 꼴(word-shape) char TF-IDF 동점 깨기(차 ≤ 0.20 ∧ 머리 2위 확률 ≥ 0.55) | **R75 0행**(K4 대리, 아래 2.4) → 카드 없음 |
| **kirilltym** | 모듈 0개가 같습니다. 새 모듈은 GLM-5.3 INT4 층 흘려 읽기(rameshln 405GB 저장소 + siddhantrajhans `glm_reader.py`), Flash와 같은 토큰 파일 · 512 캡, `prompt_dp.py` 2^18 집합 정확 DP + MIX_FROM 10, capped_agglo 캐시(같은 묶음 698/698, 속도만), 7h 계획 · 184k 위치 큐입니다 | INT4 교체 = **v21-H36이 맡음**(중복이라 안 냄), 캡 몫만 → **K5**, DP → **K2** |
| siddhantrajhans 코드 v1 | Kimi-K3 INT3 층 흘려 읽기(1.19 TB, andy2709 `kimi-k3-int3-t4`) + 층 69 탐침, 늦은 27B 판독기 | **v21-H35 · H34가 맡음**(중복이라 안 냄) |

## 2. 대리 결과

### 2.1 K5 GLM 우도 읽기 캡 160 → 384(같은 토큰 예산) — `proxy_k5_cap.py`, `logs/proxy_k5_cap.json`
| 팔 | 덮개 | GLM-5.3 / Flash 재현율 | base(mean3) 대비 |
|---|---|---|---|
| 160(A 지금) | 0.400 | [0.78, 0.8] | +0.0430 [+0.0348, +0.0511] |
| 256 같은 예산 | 0.3549 | [0.7867, 0.8133] | +0.0463 |
| 384 같은 예산 | 0.349 | [0.8, 0.82] | +0.0496 [0.0422, 0.057] |

- **주: 384(같은 예산) − 160 = +0.0067 [+0.0030, +0.0104], 고침 26 / 망침 8, f 0.0126, 2 SD 0.0043 → PASS**(design 문턱 셋 모두 충족).
- 섞은 대조(384 특징 행 섞음): base 대비 −0.0052 [−0.0119, +0.0015] ≤ 0이라 **대리 유효**합니다.
- 256 − 160: +0.0033 [−0.0007, +0.0074](묶음). 384를 덮개 0.40으로 읽은 판(예산 무시)은 +0.0063입니다. 따라서 이득은 덮개가 아니라 **긴 읽기**에서 옵니다. 덮개 0.35 → 0.40으로 늘려도 더 오르지 않습니다.
- 참고: V1 흉내 자체가 mean3에 +0.043을 더합니다(GLM 재현율 0.31 / 0.38 → 0.78 / 0.80). 이 숫자는 카드 K8의 근거입니다.
- 한계(추정):
  - teddybrown 특징은 prefix "Reasoning Effort: Low" + 사용자 턴(단어 수 템플릿)입니다. A의 PB-115(lumibee) prefix와 같은지는 확인하지 못했습니다(R52).
  - 54열 + 차 24열 = 72열 머리라서 A의 115열이 아닙니다.
  - 덮개 예산은 prefix 30토큰을 가정했습니다.

### 2.2 K2 정확 DP 주변확률 vs E2 Hungarian — `proxy_k2_dp.py`, `logs/proxy_k2_dp.json`(H9 e2_real 틀, 5 rep)

| 비교 | m 3 | m 6 | **m 3 + m 6 모음(주)** |
|---|---|---|---|
| E2 Hungarian − argmax | +0.0050 [−0.0008, +0.0109] | +0.0301 [+0.0233, +0.0372] | — |
| DP − argmax | +0.0066 [+0.0001, +0.0132] | +0.0300 [+0.0231, +0.0374] | +0.0222 [+0.0167, +0.0283] |
| **DP − E2** | +0.0016 [−0.0015, +0.0049](9 / 5) | −0.0001 [−0.0039, +0.0036](36 / 37) | **+0.0004 [−0.0027, +0.0034]**(45 / 42, 2 SD 0.0028) |
| **MIX(≥ 10) − E2** | +0.0016 | +0.0004 [−0.0036, +0.0042] | **+0.0007 [−0.0023, +0.0038]**(49 / 44, 2 SD 0.0029) |

- **판정 입력: 묶음**(0 < Δ < 2 SD, 고침 ≈ 망침). 정확 DP는 E2(H14)와 같은 정보를 다른 방식으로 쓸 뿐이고, E2 위로 얹을 몫이 없습니다. m 18 참고 팔은 2^18 DP가 한 rep에 수 분이 걸려 500초 상한에 걸렸고, 그래서 뺐습니다(주 비교 밖).

### 2.3 K1 INT4 대리 — 끊김, 다시 안 돌림
- `proxy_k1_int4.py`(결과 전 `0d97283`)는 1,500초 상한에 걸려 끊겼고 출력이 없습니다(grep 버퍼). 같은 시각 S1이 **v21-H36**(ctx_996a4aab6921)으로 같은 CPU P0를 띄웠으므로 R73 중복이라 다시 돌리지 않았습니다. 코드는 H36이 교차 확인용으로 쓸 수 있습니다(IQ3 160 읽기 흉내 · 섞은 대조 포함).

### 2.4 K4 mzishran 단어 꼴 GPT 동점 깨기 — `proxy_k4_shape.py`, `diag_k4.py`
- 바뀐 행 0(Δ 0, 섞은 대조도 0). A 근사 OOF GPT 행 613 중 차 ≤ 0.20인 행은 50, 그중 머리 argmax가 2위와 같은 행은 20이었습니다. 그러나 2위 확률 ≥ 0.55인 행은 2이고 셋 다 맞는 행은 **0**이었습니다(머리 최대 확률의 중앙값 0.343, 99 % 지점 0.648). **R75: 공개 문턱 그대로면 꺼진 부품**입니다. 문턱은 결과 뒤에 고치지 않으므로(R55) 카드는 없습니다.

## 3. 카드 (E × p 순)

| # | 카드(바꾸는 요소 하나) | 기대 LB(조건부) | p | E × p | 자원 | 첫 단계 P0(문턱, 결과 전 design에 박을 것) | 실패 기준 | R73 | R75 |
|---|---|---|---|---|---|---|---|---|---|
| **K5** | **A V1 GLM 우도 읽기 캡 `--max-text-tokens` 160 → 384**(같은 IQ3 조각 · 같은 바이너리 · 같은 PB-115 머리 꼴, R51). train 특징은 teddybrown 흔적(CC BY 4.0 v1)으로 384 캡 115열을 다시 만듦. 출처: kirilltym "160 vs 512 캡" 표(INT4와 섞여 있던 몫) | 대리 +0.0067 → LB +0.002(A의 다른 칸과 겹쳐 줄어듦, 추정). 384 판 V1 덮개 ≥ 0.30일 때 | 0.35 | **+0.0007** | CPU 20분(P0a) → Kaggle T4×2 commit 시간 측정 약 0.5h(P0b) → R67 LB 1회 | P0a(CPU): ① teddy 160 특징과 lumibee 160 특징의 열별 상관 ≥ 0.98(R52 · R76 prefix 일치), ② 115열(54 + paired 61, teddy 흔적 384 캡 `paired_matrix`) 머리로 이 대리를 다시 돌려 384 − 160 Δ ≥ 2√(f/2699) ∧ 아래 > 0 ∧ 고침 > 망침 × 1.3. P0b(Kaggle): 같은 노드 test 꼴 400글, 글당 V1 시간 ≤ 1.25배 ∧ 예정 덮개 ≥ 0.30(R43 ≥ 20 %) | ① 상관 < 0.98(prefix 다름 → lumibee 꼴 384 특징을 직접 만들어야 함, GPU 2h 카드로 바뀜) 또는 ② Δ ≤ 0 또는 덮개 < 0.30 | H2(조각 정밀도) · H8(prefetch) · H11(train 패스)과 다른 칸. H36(INT4 + 512)은 가중치를 바꾸는 카드라 별개이고, K5는 H36이 R76 · R43에서 막힐 때의 B안 | A V1 `--max-text-tokens 160`이 켜져 있음(V46 셀 · ll_model.json). 대리에서 바뀐 행 34 / 2,699(1.26 %) |
| K6 | sanpier v5 **CLM 채점 경로 리허설 + head sha256 고정 + CLM_MIN_LEFT_S 20분**(V46에는 없음, IceFire에도 있음) | 0 ~ +0.001(느린 노드에서 CLM이 조용히 빠지는 런을 막음) | 0.1 | +0.0001 | Kaggle commit 1회(GPU 약 10분) | commit에서 리허설 assert 통과 ∧ train 24행 CLM 출력이 V46 CLM 출력과 바이트 같음 | 리허설 실패(우리 CLM 경로 고장 = 그것 자체가 발견) | H4 카드 ④ CLM 9h 가드 ≈ 0과 이웃. 같은 칸 닫힘은 없음 | 채점 런 로그가 안 보여 CLM이 실제로 적용됐는지 모름. 가드는 실패 때만 작동 |
| K8 | **대리 틀 v3 = mean3 + V1 흉내**(PB-115 IQ3 160, α 0.55, ramp, 덮개 0.40; 이 결과의 160 팔 그대로). GLM 행을 건드리는 대리(H19 K1 GLM 13.7 % 바뀜, H25, H33 R2-02)를 이 틀로 다시 잼 | LB 직접 0. 판정 품질: mean3에서는 V1이 이미 고치는 GLM 행을 다른 카드가 두 번 셈 | — | (판정 품질) | CPU 15분 | 결과 전 문턱: H19 셀 대리를 v3 틀에서 다시 재어 Δ ≥ 2 SD면 그대로, < 2 SD면 09:02 제출 전 S1에 알림 | — | 대리 틀 개선 카드는 H1 (b) 근사 OOF v2(w321, 안 지음)뿐. V1 흉내는 처음 | V1 흉내가 mean3 위에서 바꾼 행: 고침 159 / 망침 43 |
| K2 | kirilltym **2^18 집합 정확 DP(+ MIX_FROM 10)로 E2 Hungarian 바꾸기** | 대리 +0.0004 ~ +0.0007(잡음) | 0.05 | ≈ 0 | — | 이미 잼: DP − E2 +0.0004 [−0.0027, +0.0034](2 SD 0.0028), MIX − E2 +0.0007 | **묶음 → 닫음 제안**(H14 LB가 좋아도 DP로 바꿀 몫 없음) | H9 E2 · H14 · H27과 같은 칸 | m 3 · 6에서 E2와 다른 행 87 · 93 / 약 9,700 |
| (H36) | GLM-5.3 INT4 층 흘려 읽기 V1 교체 | — | — | — | — | S1이 v21-H36으로 띄움. 이 T1은 중복이라 안 잼(2.3) | — | 중복 | — |
| (H35) | Kimi-K3 INT3 우도 단계(siddhantrajhans) | — | — | — | — | v21-H35가 맡음. 참고: A 근사 OOF에서 kimi 재현율 0.493, kimi가 top 3에 든 행 20.2 %, 그 안 kimi 재현 0.747 | — | 중복 | — |

- **카드 없음(이유)**:
  - 무게만 바꾼 판 9개(R69).
  - zhengguangxi Sinkhorn 0: 무게만 바꾼 판이고(R69), H7 K1에서 닫혔습니다.
  - leeyang1 가족 crowding: R75 0행, V51 · H7 K2 길입니다.
  - mzishran 단어 꼴: R75 0행입니다.
  - kirilltym capped_agglo 캐시: 묶음이 698/698로 같아 속도만 바뀝니다(R75 0행).
  - kirilltym 7h 계획 · 184k 큐: INT4 판의 시간 장부라 H36에 넣었습니다.
- **추천 첫 카드: K5 P0a**(CPU 20분, GPU 0). PASS면 P0b(Kaggle 0.5h)로 갑니다. H36이 R76 · R43에서 막힐 때의 B안이기도 합니다.

## 4. 삭제함
- 없음. 캐시 `logs/k5_ll_{160,256,384}.npy`(각 380KB)는 K5 다음 단계에서 다시 쓰므로 남겼습니다. 받은 노트북 · 자료는 `out/v21/H29/`(약 61MB, git 밖)에 있습니다.
