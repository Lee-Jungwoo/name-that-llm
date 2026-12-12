# v21-H29 design: 공개 최신판 부품 차이 (아이디어 T1, 결과 전 커밋)

- T1 task_5b5453bd4e0d, dispatch ctx_da48c1c80f1f, 12-13 05:1x KST. 스펙 `out/orchestration/spec_T1_v21_H29.md`.
- 기준(R18): v21 = Av734p20(V46 사본, LB 0.734). 비교 원본 = `analysis_v20/H19_av734/src/0-734-qwen3-8-27b-glm-gpt-style-pairs.ipynb`(V46, 12-12 01:23Z 받음).
- 가설 한 줄: 12-12 ~ 12-13에 갱신된 공개 ≥ 0.733 노트북에는 V46에 없는 부품(새 모듈 · 새 셀 · 새 입력)이 있고, 그중 실행 중 결정을 바꾸는 것(R75)을 하나씩 우리 사본에 옮기면 LB가 오를 수 있다.
- 바꾸는 요소: 카드마다 하나(부품 하나). 무게만 바꾼 판(R69)은 카드로 안 냄.

## 방법
1. 후보 목록: `ops_pub_seen.json` watch_runs · pulled 중 12-12 뒤 실행 · 주장 ≥ 0.733, 그리고 `kernels list --competition name-that-llm --sort-by scoreDescending` 앞 40개 중 12-12 뒤 실행된 것. 받기 ≤ 2GB(노트북 · 메타만, 출력은 필요한 작은 파일만).
2. 판마다 V46과 diff(H1 `diff_icefire.py` 꼴): `%%writefile` 모듈 바이트 비교, 그 밖 코드 셀 줄 수, 입력(dataset · kernel · model sources), 손잡이(프리셋 · env).
3. 겹침 제거(R73): hypotheses_v20 · v21 H1 ~ H25 에서 같은 칸 · 같은 길 grep, 카드마다 한 줄.
4. R75: 그 부품이 실행 중에 켜지는지(무게 · 스위치 값), 노트북 로그 · 출력에 바뀐 행 수가 있으면 적음. 무게 0 · 바뀐 행 0이면 카드 안 지음.
5. 카드 4장 이상: 가설 · 요소 하나 · 기대 LB(조건부) · p · E × p · 자원 · P0(문턱 숫자) · 실패 기준 · R73 · R75 · 외부 가중치 칸.

## CPU 대리 P0 공통 문턱 (결과 전 고정)
- 틀: B0 A 근사 OOF 2,699행(`analysis_v20/H20_sibclm/judge_h20.py` load_base, mean3, BA 0.6402), 무리 안 결정은 H17 꼴.
- 대리 PASS: Δ ≥ 2√(f/2699) ∧ 프롬프트 묶음 bootstrap 95 % 구간 아래 > 0 ∧ 고침 > 망침 × 1.3. 섞은 라벨 대조(같은 코드, 라벨 섞음)는 Δ ≤ 0 이어야 함(아니면 대리 무효).
- 묶음: 0 < Δ < 2SD. 닫음: Δ ≤ 0.
- 사후 선택(W · 문턱을 결과 보고 고름)은 하지 않음: 공개 노트북에 적힌 값 그대로 씀.
- LB 길(R64): 공개 판 best LB가 0.736 이상으로 확인될 때만 사본, 새 부품 하나 옮긴 판은 대리 PASS 뒤 R67 탐침 1회(문턱 ≥ 0.736 채택 · > 0.734 v22 · ≤ 0.732 닫음, 제출은 S1).

## 자원
- 서버 CPU ≤ 1.5h(`nice -n 10`, 2코어 이하), GPU 0, 제출 0, 받기 ≤ 2GB(df 84 % 확인).

## 덧붙임 1 (05:2x, 대리 결과 전): 카드별 CPU P0
diff 결과(`logs/diff_pub.log`): areebbb 0.735 · 0.734, IceFire, sanpier v5, dennis6886, potterhan 0733, mzishran, alexchilton은 모두 V46 모듈과 같고 손잡이(GLM 몫 0.55 · CLM_W 0.6)만 다르거나 GPT 문체 모듈을 뺀 판이다 → R69로 카드 없음. 새 부품은 kirilltym `lora-glm-exact-prompt-matching-in-2-18-sets`(GLM-5.3 INT4 층 흘려 읽기 + Flash 같은 토큰 파일 · 512 캡, 2^18 집합 정확 DP, MIX_FROM 10)와 그 출처 siddhantrajhans `name-that-llm-pipeline-code` v1(Kimi-K3 INT3 우도 + 층 69 탐침), mzishran 단어 꼴 GPT 문체 동점 깨기.

### K1 대리(GLM INT4 판독기 교체) — `proxy_k1_int4.py`
- 같은 B0 5 fold로 PB-115 머리(kirilltym `predict_pb115` 그대로: LR C 0.025 55 % + LGBM 셋 45 %)를 두 특징으로 맞춤: (a) IQ3 = lumibee 115열(맞춤) + teddybrown 160 토큰 흔적(읽기, A의 test 읽기 흉내), (b) INT4 = siddhantrajhans `pb_train_int4_d9.parquet`(맞춤 = 읽기).
- 갱신: A 근사 OOF(mean3) 위에 v1_stage `compute_hybrid_delta`(W 1.5, entropy_ref 0.5692, marg_w 1.2, marg_href 0.90, α 0.55, 30 ~ 40 % 구간 ramp +0.10) 를 GLM 질량 상위 40 % 행에만.
- 주 비교: (b) − (a) 18-way BA. PASS = Δ ≥ 2√(f/2699)(f = (a) · (b) 예측이 다른 행 비율 기준 고침+망침) ∧ 묶음 bootstrap 아래 > 0 ∧ 고침 > 망침 × 1.3. 참고: 3-way log loss(kirilltym 0.20955 → 0.18079 재현 여부, ±0.005 안이면 재현).
- LGBM은 서버에 없어 scratch에 lightgbm만 따로 깜(공유 .venv 안 건드림).

### K4 대리(mzishran V7 단어 꼴 GPT 동점 깨기) — `proxy_k4_shape.py` (05:3x, 결과 전)
- A 근사 OOF argmax가 GPT 넷(gpt-5.5 · luna · sol · terra)인 행만. 머리 = mzishran `style_reader(True)`(word_shape char 3–5 TF-IDF 22k + LR C 3 balanced) 그대로, B0 fold 밖 공식 GPT 넷 train 행으로 맞춤. 규칙 `nominate_gpt_siblings`(A 넷 안 log p 1·2위 차 ≤ 0.20 ∧ 머리 argmax = 2위 ∧ 2위 확률 ≥ 0.55 → 2위) 그대로.
- PASS = 공통 문턱(Δ ≥ 2√(f/2699) ∧ 아래 > 0 ∧ 고침 > 망침 × 1.3, 섞은 라벨 대조 Δ ≤ 0). H19(진행 중)와 같은 행을 건드리므로 PASS여도 H19 LB 뒤에만 다음 단계(R48).

### K5 대리(GLM 우도 읽기 길이 160 → 256 · 384, 같은 토큰 예산) — `proxy_k5_cap.py` (05:3x, 결과 전)
- kirilltym 표의 "160 캡 vs 512 캡" 중 INT4가 아닌 몫(H36과 다른 요소: 같은 IQ3 · 같은 구조, 캡만). A는 `--max-text-tokens 160`(V46 셀 · ll_model.json).
- 특징: teddybrown414 `glm53-user-prefix-likelihood-ntl-train` v1 `features_{160,256,384}.csv`(IQ3, 48열 = flash · glm53 각 24) + spec diff 열. 머리 = kirilltym `predict_pb115`(LR + LGBM), 맞춤 = 읽기 같은 캡, B0 5 fold.
- 갱신은 K1과 같음(α 0.55, ramp). 덮개: 160 팔 = GLM 질량 순 0.40. 256 · 384 팔 = 같은 순서로 (min(길이, 캡) + 30 prefix 토큰) 누적이 160 팔 예산에 닿을 때까지(같은 토큰 예산). 참고 팔: 384 덮개 0.40(예산 무시, 위 한계).
- 주 비교: 예산 맞춘 384 − 160(그리고 256 − 160). PASS = 공통 문턱. 섞은 대조: 384 특징 행 섞음 → Δ(vs base) ≤ 0.

### K2 대리(kirilltym 2^18 집합 정확 DP 주변확률 vs E2 Hungarian) — `proxy_k2_dp.py` (05:4x, 결과 전)
- 틀: v21-H9 `e2_real.py` 그대로(프롬프트마다 m개 뽑은 가짜 test, TF-IDF capped_agglo(18, 0.15)로 묶음 되찾기, 5 rep, A 근사 OOF log p). m ∈ {3, 6, 18}.
- 팔: (a) argmax, (b) E2 묶음 안 Hungarian(H14 = LB 탐침 중), (c) DP: `prompt_dp.distinct_marginals(log p[rows])` argmax(묶음 크기 2 ~ 18 모두 정확), (d) MIX: 크기 ≥ 10에서 0.5 · DP 주변 + 0.5 · 독립 softmax(kirilltym MIX_FROM 10 꼴, 크기 < 10은 DP).
- 주 비교: m 3과 m 6 모은 (c) − (b)와 (d) − (b). PASS = 공통 문턱(Δ ≥ 2SD ∧ 아래 > 0 ∧ 고침 > 망침 × 1.3). 묶음 = 0 < Δ < 2SD. m 18은 참고(test 묶음이 18까지 차는 경우).
- LB 길: H14(E2) LB가 > 0.734일 때만 E2를 DP로 바꾼 판(R48). H14가 ≤ 0.732면 닫음.
