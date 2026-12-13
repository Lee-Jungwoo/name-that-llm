# v21-H64 design: 묶음 재고 합친 판 하나(R74) — Bn · Cq 두 바탕

- T1 task_9cc8d7f1226f (dispatch ctx_29982c97784c), S1 12-13 14:3x. 근거: S8 30회 3.2 ②(`out/orchestration/reflection_20261213-1020.md`) · R74 · R78.
- **이 파일은 합친 Δ를 하나도 재기 전에 커밋한다.** 코드 `bundle_h64.py`도 같은 커밋(결과 로그 없음).

## 0. 가설 한 줄 · 바꾸는 요소
- 가설: 단독으로는 잡음 아래(묶음)인 카드 11개를 A 순서대로 함께 걸면, 바탕(Bn 또는 Cq) 위 합친 Δ가 가장 큰 단독 + 2 SD를 넘는다.
- 바꾸는 요소 하나: "묶음 재고 전부를 한 판으로" (새 신호 · 새 학습 없음, 각 카드의 산출 · 규칙을 그대로 다시 건다).
- R73 grep 줄: H25(10fca96, E2 넣은 합친 대리 FAIL)와 다른 점 — E2 · 묶음 안 할당 없음(R79), 바탕이 눈금 맞춘 Bn · Cq(R78), 재고가 v21 H31 ~ H63 묶음.

## 1. 바탕 · 비교 기준 (R18 · R78)
- 판정 시점 기준 구성: v21 = Av734p20(LB 0.734). q38(H37 Av734q38 59782111) LB 채점 중.
- 대리 바탕 둘(`analysis_v21/H54_cqerr/cq_base.py` 그대로):
  - **Bn** = log_softmax(B/3) (BA 0.7109) — q38 칸 없는 A 근사.
  - **Cq** = Bn + 1.2 · q38r4 · [Bn 1·2위 차 낮은 25 %] (BA 0.7302) — q38 칸 있는 A 근사.
- 두 바탕은 따로 판정한다(같은 문턱 규칙, 각 바탕 안에서 단독 · 합친 모두 다시 잼).

## 2. 후보 고르기 규칙 (결과 전 고정, 사후 선택 금지)
규칙: **S1 브리프 목록의 카드 가운데 (a) 그 카드 자신의 판정 바탕에서 단독 Δ > 0으로 '묶음/BUNDLE' 판정을 받았고, (b) train 2,699행 정직 OOF · head 확률 · 특징이 디스크에 있거나 CPU로 다시 만들 수 있어 GPU 없이 Bn · Cq에 다시 걸 수 있는 것 전부. 같은 A 칸을 둘 이상이 바꾸면 카드 Δ가 큰 하나.** 이 규칙에 쓰는 숫자는 모두 이미 커밋된 카드 결과(아래 '카드 Δ')다. 이번에 새로 잰 단독 값으로는 고르지도 빼지도 않는다.

| # | 단계(A 순서) | 카드 · 줄 | 카드 Δ(카드 바탕) | 걸기(그 카드 코드) | 넣음 |
|---|---|---|---|---|---|
| 1 | 판독기 더하기(전 행) | H63 `sd_q14_seth` | Cq +0.0063 | H62 `nested`(격자 0 ~ 3 / 0.05, fold 밖 BA로 w) | ○ |
| 2 | 〃 | H63 `am_d_mt_lgb` | Cq +0.0019 | 〃 | ○ |
| 3 | 〃 | H62 `jj_qwen3_1_7b_l24` | Cq +0.0019 | 〃 | ○ |
| 4 | 〃 | H62 `rs_exp020_linear` | Cq +0.0015 | 〃 | ○ |
| 5 | ATLAS 8B 늦은 칸(GPT · Claude 열) | H49 A안 | Cq nested +0.0008 | `weight_h49.nested`(GPT 다음 Claude, 고른 행 = 그 바탕 top-k) | ○ |
| 6 | ATLAS 14B 늦은 칸(Gemini 열) | H61 P0 | Cq +0.0022 | `judge_h61.fuse`(행 = 그 바탕 top-2에 Gemini ∩ 점수 있는 608행) | ○ |
| 7 | V1 단계(셀 30 · 31) 머리 열 | H53 Glo(H40 30열) | 115열 틀 +0.0045 | V1 hybrid delta를 lum 대신 lum + Glo로: 더하기 = d(Glo) − d(lum), 덮개 0.247(GLM 질량 순, 그 바탕) | ○ |
| 8 | P_final 뒤 결정: 무리 밖 짝 | H43 E1 | H19 위 +0.0011 | `measure_h43.pair_step`(W 0.5, MAXCH 0.25) | ○ |
| 9 | P_final 뒤 결정: 무리 안 셀 | H19 rcc(H17 K1) | B0 A 근사 +0.0115 | `h19core.decide`(W 0.25, rt + adk, fold 밖 rt) | ○ |
| 10 | 〃 같은 셀에 한 항 | H33 R2-02 MKN LM | H19 위 +0.0044 | `decide_h19lm`의 `+ W · log p_lm`(head_lm_oof.npz) | ○ (9와 같은 셀의 다른 항이라 '같은 칸 둘'이 아님) |
| 11 | 맨 끝: 쌍 결투 | H31 4B 결투 | B + q38r4 +0.0011 | `duel_h31` 규칙(무게 0.40, gap < 1.75, ±8, GLM · GPT · Kimi 뺌, can_write, 쌍 보정 B0 fold 밖) | ○ |

빼는 것(규칙 그대로):
- H62 BUNDLE 나머지(wc exp70c · exp60d · exp69 · wcF exp74b) — S1 목록에 없음(라이선스 표기 없음, R77). H63 `ms_lik_qwen3_8b` — 진단 줄 · 라이선스 unknown.
- H62 pt_e14v2 — PASS였으나 재현 FAIL로 "안 씀" 닫힘(묶음 아님).
- H36 INT4 V1 · H50 V1 — S1 목록에 없음(H50은 LB 채점 중, H36은 GPU 순전파 필요).
- H49 B안(Bn 위 −0.0018) — 같은 칸(5)의 A안을 씀. Bn 바탕에서도 5는 A안 코드로 그 바탕에 다시 건다.

## 3. 합친 판 순서 · 걸기 (결과 전 고정)
바탕 X(Bn 또는 Cq)에서 Z = X로 시작해 차례로:
1. 1 → 2 → 3 → 4: `Z = nested(Z, lp_c, rows_c)` (H62 함수 그대로, w는 fold k 밖 행 BA로).
2. 5: `Z = weight_h49.nested(Z)[0]` (H49 FEAT 그대로; 고른 행 중 특징 없는 행은 그대로).
3. 6: `Z = judge_h61.fuse({..., Cq: Z}, Xn, sel(Z), y)[0]`; sel(Z) = Z top-2에 Gemini 열 ∧ 점수 있는 행. 점수 없는 행 수는 적어 둠(Bn에서 생길 수 있음, 그 행은 그대로).
4. 7: 덮개 행 = Z의 GLM 두 열 질량 큰 순 0.247 × N. `Z[rows] += D(Z, ll_Glo) − D(Z, ll_lum)`, D = H38 `p0a.update`의 delta 부분(compute_hybrid_delta + 0.10 · ramp 항) 그대로. ll_lum = H38 `ll_lum160.npy`(H53이 lum과 최대 차 0.0 확인), ll_Glo = H53 `arm Glo`(씨앗 1)를 이 폴더 산출로 다시 만듦(feats = H40 `p0.feats`, OUT만 out/v21/H64).
5. 라벨 L = argmax Z.
6. 8: `L = pair_step(Z, L, fold, routing(Z), H_E1, W 0.5)`.
7. 9 + 10: fold k마다 rt head를 fold 밖 행으로 맞추고 `decide_h19lm(Z, cur = L, …, lm_p = head_lm)` (H33 L2 틀 그대로, 셀 W 0.25).
8. 11: 아직 L == argmax Z인 행에서만(앞 결정 단계가 바꾼 행은 건드리지 않음) Z top-1 · top-2로 결투 규칙.
- 단독 값: 각 단계 하나만 X에 건 것(9 = rt + adk만, 10 = LM 항만 같은 셀 W 0.25, 11 = 결투만 X 위).
- 평가는 `judge_h20.paired`(H62 · H63와 같은 함수: 프롬프트 묶음 paired bootstrap 95 %, 고침 · 망침, 2 SD = 2√(f/N)). 18-way 가중 BA.
- 이번 카드는 ntl_eval.py 대신 R78 대리 틀(H62 · H63 · H49 · H61와 같은 `J.paired`)을 쓴다 — 단계가 결정 층(8 ~ 11)을 포함해 OOF 로짓 하나로 넣을 수 없기 때문.

## 4. 판정 (결과 전 숫자, R74)
- 바탕마다: **PASS = 합친 Δ ≥ max(단독 11개 Δ) + 2 SD(합친 판의 2 SD) ∧ 합친 95 % 구간 아래 > 0.**
- FAIL = 합친 Δ < max 단독 + 2 SD → 그 바탕에서 묶음 재고를 "합친 몫 < 잡음"으로 한꺼번에 닫음(3.2 실패 기준).
- 두 바탕 판정이 다르면 둘 다 적고, 2단계(A 사본 설계)는 q38 LB 결과에 맞는 바탕의 판정을 따른다: q38 LB ≥ 0.736(q38 채택) → Cq, 그 밖 → Bn.
- 참고(판정 밖, 결과 전 정함): (r1) 누적 경로(단계마다 X 대비 Δ), (r2) Kaggle CPU 부분집합 K = {7, 8, 9, 10}만 합친 Δ, (r3) 합친 − H19 단독(9) Δ, (r4) 행 뒤섞음 대조는 하지 않음(각 카드에서 이미 함).

## 5. Kaggle에 넣을 수 있나 (결과 전 표시, 추정)
A 사본은 입력 49 / 한도 약 50(H49 design) → 새 입력은 **한 데이터셋으로 묶어야** 함. GPU 장부: 늘어나는 GPU 시간은 V1 덮개를 깎음(H49: ATLAS 8B가 V1 0.276 → 0.21, −0.0022).

| # | 넣기 | 시간(test 약 4,000행, 추정) | 새 입력 | 표시 |
|---|---|---|---|---|
| 1 sd_q14_seth | 14B 세트 판독기 GPU 순전파(가중치 232MB + Qwen 14B base) | 25 % 행 2×T4 6 ~ 8분(R1 추정), 전 행이면 ×4 | 가중치 데이터셋 | GPU — 장부 필요 |
| 2 am_d_mt_lgb | PB-115 특징 LGBM — 공개는 OOF뿐, 우리가 train으로 다시 맞춤 | CPU 1분 안 | 없음(A V1 특징) | CPU(재맞춤 검증 필요) |
| 3 jj qwen3-1.7b L24 | Qwen3-1.7B 판독기 GPU 순전파 | 전 행 T4 약 10 ~ 15분 | 가중치 | GPU — 장부 필요 |
| 4 rs exp020 linear | 'offsets blend' 선형 — 공개 OOF뿐, 구성 확인 안 됨 | ? | ? | 미확인(넣기 어려움) |
| 5 ATLAS 8B GC | Av734q38at 빌드 있음(H49 PASS) | V1 덮개 −0.0022 | q38r-ds 바꿔 끼움 | GPU — 빌드 있음 |
| 6 ATLAS 14B Gemini | H61 커널 꼴, Gemini 행 0.23 s/행 | 약 15 ~ 20분 + 적재 | Qwen 14B base(모델) | GPU — 장부 필요 |
| 7 H53 Glo | V1 흔적에서 Glo 30열 + PB-115 머리 다시 맞춤 | CPU 약 15초 + 머리 | 없음 | **CPU** |
| 8 H43 짝 head | adisak + strict TF-IDF SGD | CPU 약 2 ~ 4분 | 1 데이터셋(H19 ds에 합침) | **CPU** |
| 9 H19 셀 | Av734rcc 빌드 있음 | bg 약 90초 | H19 ds | **CPU** — 빌드 있음 |
| 10 H33 LM | MKN 4-gram npz 점수 | CPU 수 분(추정) | lm_mkn4.npz(H19 ds에 합침) | **CPU** |
| 11 4B 결투 | ATLAS 4B LL test 순전파 | T4 13 ~ 30분(저자) | 가중치 | GPU — 장부 필요 |

## 6. 예산 · 자원
- 서버 CPU: H53 Glo 특징 12초 + 팔 1개 약 4.5분, 합친 · 단독 계산 두 바탕 약 10 ~ 20분(H19 rt 맞춤 fold 5 × 단계 수). 합 1h 안(승인 2h). `nice -n 10`, OMP 2.
- GPU 0, 제출 0, 받기 0.
- 외부 가중치: 없음(남이 학습한 가중치 순전파 없음). 쓰는 공개 산출(OOF · 자료)은 각 카드의 sources 그대로: siddhantrajhans q14_seth OOF(Apache-2.0) · amanatar pb115 OOF(CC-BY-SA-4.0) · jingjiehuang88 wave7 OOF(Apache-2.0) · ruifspinto exp020 OOF(CC0) · harshitakumari256 ATLAS 4B OOF · adisak 생성 글(CC BY 4.0) · teddy V1 흔적 · lumibee PB-115 특징.

## 7. 2단계(PASS일 때만, 결과 뒤 result.md에)
- q38 LB에 맞는 바탕의 A 사본 빌드 설계: 넣을 단계(5장 CPU 표시 우선), 데이터셋 하나로 묶기, R43 장부, R54 가드, check 목록. 커널 push는 하지 않음(q38 LB 뒤 S1).
