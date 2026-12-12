# v21-H17 design: 남은 무리 안 오류를 가를 안 쓴 신호 — CPU 대리 4개 (결과 전 커밋)

T1 아이디어 카드(S1 12-13 02:0x, task_7d71c3b35881 / ctx_96c8541e2557). 기준 v21 = Av734p20(LB 0.734).
대리 = B0 A 근사 OOF(`analysis_v20/H20_sibclm/judge_h20.py` `load_base`, L24 세 칸 평균, BA 0.6402, 2,699행) 위 **무리 안 결정(H20 decide 꼴)**.

## 1. 가설 한 줄
A 근사 OOF의 무리 안 오류(GPT · Claude · Gemini · GLM)는 A가 쓰지 않은 신호 — 표면 문체(유니코드 · 마크다운 · 구두점 · 숫자 꼴 · 문장 길이 분포), 같은 prompt 안 상대 문체, 외부 adisak 글로만 학습한 n-gram head, 토크나이저 효율 — 로 일부 갈린다.

## 2. 바꾸는 요소 하나 (카드마다 특징 묶음 하나만 바꿈, 결정 길은 같음)
| 대리 | 특징 X | head 학습 행 |
|---|---|---|
| M1 `sty` | 문체 27(analysis_intra_org/features.py) + 새 21(마크다운 · 유니코드 · 숫자 꼴 · 문장 길이 분위 · 문단) = 48 | train, 그 fold 밖 · 정답이 그 무리인 행 |
| M2 `rel` | M1 + M1을 같은 prompt_id 안에서 z-점수로 바꾼 48 (= 96) | 같음 (test엔 prompt_id 없음 → A가 되찾은 묶음을 쓸 것, 대리는 train 묶음이라 **위쪽 끝**) |
| M3 `adk` | 없음 — head = adisak(CC BY 4.0, 109,060행, train 글 정확 일치 0) 무리 행으로만 맞춘 TF-IDF(char_wb 3–5 + word 1–2, sublinear, 각 20만) + SGD log-loss(alpha 2e-6, class_weight balanced, 15 epoch) | adisak만(train 0행 → fold 교차 없음, 정직) |
| M4 `tok` | v12-H10 토크나이저 효율 42열 캐시(`out/v12/H10/tok_feats.npz`, GLM · Qwen · Gemma · Kimi · o200k · cl100k) | M1과 같음 |

결정(모두 같음): 무리 F ∈ {GPT 5, Claude 5, Gemini 4, GLM 2}. A argmax가 F인 행만 `argmax_{c∈F} logA[c] + W·log p_head[c]`, **W = 0.5 고정**(조율 없음), 무리 · fold마다 바뀐 비율 > 0.25면 그 칸 건너뜀(H20 MAXCH). head(M1 · M2 · M4) = StandardScaler + 다항 LR, C ∈ {0.01, 0.03, 0.1, 0.3, 1}을 맞춤 행 안 prompt 묶음 5-fold logloss로(judge_h20 `fit_head` 그대로). 5 fold 교차 맞춤(B0 분할) → 2,699행 전체 18-way 예측.

## 3. 판정 (결과 전 숫자)
- 비교 기준: A 근사 OOF argmax(대리 BA 0.6402). 짝 차이 = `paired`(judge_h20, prompt 묶음 bootstrap 2,000), 2 SD = 2√(f/2699), f = (고침 + 망침)/2699.
- **PASS(R47 예외 → LB 길 카드)**: Δ ≥ 2 SD ∧ 95% 구간 아래 끝 > 0 ∧ 고침 > 1.3 × 망침 ∧ Δ − Δ(뒤섞은 대조) ≥ 2 SD.
- **묶음**: 0 < Δ < 2 SD (다시 돌리지 않음). **FAIL**: Δ ≤ 0 또는 위 조건 밖.
- 자기 대조(결과와 같은 실행): (a) W = 0 → Δ ≡ 0 (코드 점검, 아니면 중단), (b) 특징 행을 무리 안에서 뒤섞은 X(M1 · M2 · M4) / adisak 라벨을 뒤섞은 head(M3) → Δ_shuf.
- 참고(판정 아님): W ∈ {0.25, 1.0}, 무리별 Δ · 고침 · 망침, head 단독 무리 안 BA vs A 무리 안 BA.

## 4. 같은 예산 비교 · 닫힌 길과 다른 점 (R73)
- v21-H9 E3: 길이 · 형식 52특징을 **18-way 머리**로 A log p와 섞음(−0.0007, FAIL). 여기는 무리 안 head + A 무리 열에만 더하는 결정(행 밖으로 무리를 못 바꿈).
- v12-H3 문체 GBDT 메타(SK +0.0007 보류), v12-H7 문체 3-way 게이트(기각), v12-H10 토크나이저 효율(기각, 6 토크나이저, 블렌드 · 게이트 · Sinkhorn 뒤 −0.0022) — 모두 v11 블렌드 위. 여기는 A 근사 OOF(L24 판독기) 위 무리 안 결정.
- v21-H6 CPU 전이 대리(adisak n-gram, head 단독 GPT BA +0.047)는 head 단독 BA만 쟀음. 여기 M3는 같은 꼴 head를 A 위 결정으로 잼(LB 길 판정 입력).
- v20-H20 Gemini class LM(FAIL)은 GPU LM head; M3는 CPU n-gram head, 무리 넷.

## 5. 자원
CPU만, 서버 `nice -n 10`, 스레드 2(OMP/MKL 2). 추정: M1 · M2 · M4 각 3 ~ 6분, M3 adisak TF-IDF 무리 넷 15 ~ 25분. 합 < 45분. GPU 0, 제출 0, 받기 0(adisak · 토크나이저 캐시는 이미 서버에 있음). 산출: `out/v21/H17/`(npz · json), 로그 `analysis_v21/H17_resid/logs/`.

## 6. LB 길 (PASS일 때만)
PASS 카드는 Av734p20 사본 끝(마지막 확률 뒤)에 CPU 무리 안 head 한 칸(train 맞춤 또는 adisak 맞춤, < 10분)을 더하는 판 → R43 장부 영향 CPU 10분 안, GPU 0. 제출 1회(T2/S1). FAIL이면 그 카드 닫음.

## 7. 덧붙임(02:02, M1 · M2 · M4 결과 본 뒤, M3 · M5 결과 전) — M5 `rt`
- M1 · M2 · M4가 모두 묶음(Δ < 2 SD)이라 **묶음끼리 합친 판 하나**를 더 잽니다: X = M2(96) + M4(42) = 138열, 같은 결정 · 같은 판정(3장 그대로, 문턱 안 바꿈).
- 결과를 본 뒤 고른 조합이므로(forking path) PASS여도 "사후 조합"으로 적고, LB 길은 fold 시드를 바꾼 재측정(B1 분할 대신 prompt 순서 시드 1)에서도 Δ ≥ 2 SD일 때만 냅니다.

## 8. 덧붙임(02:10, M3 결과 본 뒤, M6 결과 전) — M6 `adk_rt`
- M3 adk Δ +0.0052(2 SD 0.0090, 묶음). Gemini는 adisak gemini-3.8-flash 130행뿐이라 5 fold 중 4칸이 MAXCH로 건너뜀(구조 결함).
- M6 = 결정 `logA[F] + 0.5·log p_adk + 0.5·log p_rt`(두 head 더함), **Gemini 무리는 adk head 끔(rt만)**, 나머지 그대로. 판정 3장 그대로(뒤섞음 대조 = 두 head 모두 뒤섞음).
- 사후 조합 · 사후 무리 끄기이므로 PASS여도 LB 길은 R67 탐침(빈 제출 칸)으로만 제안합니다.
