# v21-H30 design: V1 GLM 우도를 되찾은 prompt로 조건화 (P0, Flash 300글 × 세 팔)

- 2026-12-13 05:3x KST. T1 v21-H30 (task task_de75cd3626e8, dispatch ctx_d55beb514819). 근거: R2 papers 카드 K2(`out/orchestration/research/R2_papers_20261213-0517.md`, arXiv 2403.20127).
- 비교 기준 줄: **v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734)**. A의 V1 칸 = V46 셀 29 ~ 31(`prefix_variant_stage.py` + payload `run_pipeline.py`, payload sha `8e955eb2ef80`, ntl-segrun `a9e071e1529b`).

## 첫머리 (R73 · R75 · R76)

- **R73 닫힌 길 grep**(`user_template|user turn|user 턴|prompt 조건|프롬프트 조건|prefix A|prefix B|prefix-ab|조건화`, hypotheses_v20 · v21 · EXPERIMENTS, HEAD `adc191a`): **0줄**(H30 카드 줄 자신만). v21-H2는 같은 V1의 양자화(형식 막힘), v21-H8은 prefetch(시간)였습니다. user 턴 내용을 바꾼 카드는 없었습니다.
- **R75 실행 중 무게 · 바뀐 행 수**: V1은 켜져 있습니다. `--hybrid-alpha 0.50`, ll_model W 1.5, PB-115 head(LR 0.55 + LGBM 0.45), 실효 덮개 **0.243**(v21-H8 빠른 노드, 계획 0.247). 채점 런에서 V1이 바꾼 test 행 수는 볼 수 없습니다(commit 로그 4 KB, test는 숨은 재실행). 대신 `ll_model.json`의 `train_changed_in_sample` **0.156**(train 2,699행 중 V1 54특징 머리가 argmax를 바꾼 몫)과 공개 OOF 분석(ghazarosbarseghyan91 `ntl-0730-queue-ramp`: GLM 우도 단계 +0.0496 BA)을 적습니다. 무게 0 · 바뀐 행 0이 아니므로 카드를 짓습니다.
  - **카드 사실 고침(R75로 찾음)**: R2 F2는 "V1은 빈 user 턴으로 잰다"고 적었지만, 그것은 `prefix_variant_stage.py`의 기본 `PREFIX` 상수입니다. 실제로는 `prefix = model.get('prefix', PREFIX)`이고, payload `ll_model.json`이 `prefix = '[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>'`, `user_template = 'Write a single paragraph of about {n_words} words, with no title or headings.'`를 줍니다. 곧 **A의 user 턴은 비어 있지 않고, 주제 없는 길이 지시문(글마다 n_words만 다름)**입니다. 이 지시문은 대회 주최 측 prompt의 꼬리말과 같습니다(Open Pool `prompt_text`가 "<주제 지시>. Write a single paragraph of about N words, with no title or headings." 꼴). 그래서 이 P0의 대조 팔 ①은 "빈 턴"이 아니라 **A가 실제로 쓰는 호출**로 둡니다(S1 브리프의 '빈 턴' 대신; 빈 턴은 A가 배포하지 않는 조건이라 비교 의미가 없음).
- **R76 외부 산출물 CPU 형식 대조**: 새 외부 자료는 prompt 표 하나뿐이고 GGUF · 가중치는 A와 같은 것(`tbn12321/glm53-flash-iq3xxs-segs-mirror2`, A 입력에 이미 있음)입니다.

| 항목 | 값(서버 CPU로 확인) |
|---|---|
| 자료 | `pjmathematician/ntl-train-prompts-reconstructed`(Kaggle 데이터셋, 제목 "Name That LLM - Reconstructed Train Prompts", 라이선스 **CC-BY-SA-4.0**, 파일 `train_prompts_reconstructed.csv` 126,042 B, 2026-10-15) → `out/v21/H30/pub_prompts/` |
| 만든 법 | `infer_prompts.py`: train prompt_id마다 18글(모델 이름 가림)을 Claude Sonnet 5(Bedrock)에 주고 "같은 숨은 prompt"를 되찾게 함. prompt_id 단위라 18 라벨 모두에 같은 문장 → 라벨 중립 |
| 열 | `prompt_id, inferred_prompt, topic, domain, task_type, …, confidence, n_passages, words_min/median/max` |
| 덮음 | 150 / 150 train prompt_id. test에는 prompt_id가 없음(아래 "배포 틈") |
| user 턴에 넣는 길 | run_pipeline `user_prefix_tokens`는 users를 `user_template.format(n_words)`로만 만듭니다. 그래서 **우리 커널 안에서 그 한 줄만** "환경 변수로 준 JSON 목록이 있으면 그것을 users로 씀"으로 바꿉니다(토큰 조립 · 첫 3글 전체 토큰 대조 검사는 그대로). 바이너리 · 조각 · 특징 · 160토큰은 A 그대로 |
| 글자 · 위험 문자 | inferred_prompt 85 ~ 323자(평균 215.5), `{` `}` 0, 줄바꿈 0, `<|` 0 → format · 특수 토큰 충돌 없음 |
| 토큰 비용(추정) | prompt 평균 약 45토큰 더함(글자 × 0.21). 커널에서 `n_prefix`로 실측 |

## 가설 · 바꾸는 요소

- 가설 한 줄: GLM-5.3-Flash 우도를 "그 글을 낳은 prompt(되찾은 것) + A 꼬리말"로 조건화하면, GLM 글(작가 자신)의 토큰 우도가 다른 회사 글보다 더 뚜렷하게 높아져 GLM 이진 판별이 오른다.
- 바꾸는 요소 하나: **V1 user 턴 내용**(A 꼬리말만 → 되찾은 prompt + A 꼬리말). 같은 Flash iq3 조각 · 같은 ntl-segrun · 같은 prefix · 같은 160토큰 · 같은 특징.

## 팔 (같은 커널 · 같은 노드 · 한 번의 run_pipeline 호출)

| 팔 | user 턴 |
|---|---|
| ① A(대조) | `Write a single paragraph of about {n_words} words, with no title or headings.` (A `user_template` 그대로) |
| ② 되찾은 prompt | `{inferred_prompt(그 글의 prompt_id)} ` + ① 문장 |
| ③ 섞은 prompt(대조) | `{inferred_prompt(다른 prompt_id)} ` + ① 문장. prompt_id 순열은 seed 0의 derangement(자기 것 0개) |

- 글: v21-H2 `p0/rows_900.json`(v11 SK 사전에서 GLM 질량 위, 우선순위 순)의 **앞 300글** = V1이 실제로 먼저 읽는 자리. GLM 참 192(glm-5.3 87 · flash 105), 비GLM 108, prompt 134개.
- 순서: 글마다 ① ② ③을 붙여 900줄(글1①, 글1②, 글1③, 글2① …). shrink가 나도 앞 글의 세 팔이 함께 남습니다.
- 한 호출이라 세 팔이 같은 조각 적재 · 같은 노드를 씁니다(고정 시간 한 번).

## 판정 (결과 전 고정, R55: 결과 뒤 고치지 않음)

- 판정 행: 세 팔이 모두 점수를 받은 글. **150글 미만이면 미결(예산 부족)**.
- 판정 값: Flash 24특징(`features.py` 열 그대로)만으로 StandardScaler + LR(C 0.05, class_weight balanced) **GLM 이진**(glm-5.3 ∪ glm-5.3-flash 대 나머지), GroupKFold(prompt_id, 5) OOF → BA(임계 0.5). 팔마다 따로 맞춤.
- Δ21 = BA② − BA①, Δ23 = BA② − BA③. prompt 단위 paired bootstrap 1,000회(seed 0)로 95% 구간.
- **P0 PASS**: Δ21 ≥ **+0.010** ∧ Δ21 구간 아래 끝 > 0 ∧ Δ23 > 0.
- **기각**: Δ21 ≤ 0, 또는 Δ23 ≤ 0(이득이 '맞는 prompt'가 아니라 길이 · 형식에서 옴 → 카드 가설 아님).
- **묶음**: 그 밖(다시 돌리지 않음).
- 고침 · 망침: ① 대비 ②의 GLM 이진 판정이 고쳐진 · 망가진 글 수.

**보고만(판정 밖)**
- 3-way BA(비GLM · glm-5.3 · flash, 다항 LR), GLM 쌍 정답률(GLM 참 글 안 glm-5.3 대 flash), **18-way 대리**(18클래스 LR BA, 300글이라 잡음 큼).
- 학습 없는 대리(논문 꼴): Flash `lp_mean`의 AUC — GLM 대 나머지, flash 대 나머지.
- 54특징 판: GLM-5.3 특징은 v21-H2 iq33 팔(A 호출, 같은 글 689개 안)을 세 팔 공통으로 붙이고 Flash만 팔마다 바꿈 → GLM 이진 BA Δ.
- 시간 · 토큰: 팔마다 평균 `n_prefix`, 조각 시간, 전체 시간.

## R43 장부 (9h 상한, V1 덮개)

- A 장부: S10 6.7h, V1 창 2.10h, 실효 덮개 0.243(H8), 덮인 글 하나 159.7행(A 985글에서 거꾸로 셈, v21-H2 ledger).
- prompt를 두 모델(Flash · GLM-5.3) 모두에 넣으면 글마다 Δp행이 늘어 덮개 ≈ 0.243 × 159.7 / (159.7 + Δp). Δp 25 → 0.210, 35 → 0.199, 45 → 0.190(추정).
- **R43 관문(결과 전)**: 커널에서 잰 Δp = mean n_prefix② − mean n_prefix①로 이 식을 계산합니다. **덮개 < 0.20이면 PASS여도 그 꼴로는 내지 않습니다** → "PASS(짧은 prompt 필요)"로 적고 다음 단계는 topic 열만 쓴 짧은 판(약 10토큰, 덮개 ≈ 0.228 추정)입니다.

## 배포 틈 (PASS여도 바로 본판이 아님)

- 이 P0의 ②는 **train prompt를 18글 전체로 되찾은 것**(천장)입니다. test에는 prompt_id가 없습니다. A는 test 묶음(2 ~ 18행)을 되찾지만 prompt 글은 없습니다. 본판은 (a) 채점 런 안에서 묶음마다 prompt를 다시 만드는 단계(작은 instruct 모델, R43 시간 더 듦)와 (b) PB-115 · ll_model을 새 prefix의 train 특징(2,699행 × 두 모델, 추정 Kaggle 6 ~ 10h)으로 다시 맞추는 일이 듭니다(R51: 같은 구조 · 같은 출력 꼴).
- 그래서 P0 FAIL(천장도 안 오름)이면 바로 닫고, PASS면 S1이 (a) · (b) 비용과 견줘 정합니다.

## 자원 · 예산

- Kaggle T4×2 1커널(우리 슬러그 `blkbeansoymilk/ntl-v21-h30-p0`), 입력: `tbn12321/glm53-flash-iq3xxs-segs-mirror2`(A와 같음), 커널 소스 `estopadilla/ntl-glm-prefix-ab`(A와 같음, ntl-segrun · lib), 대회 데이터. 인터넷 없음. ipynb `metadata.kaggle`은 trimmed 꼴(accelerator nvidiaTeslaT4 · isInternetEnabled false · language · sourceType · isGpuEnabled true만).
- 시간 추정: 행 = ① 300 × 약 148 + ②③ 600 × 약 193 ≈ 160k행. H8 빠른 노드(Flash 고정 365 s, 0.0131 s/행) → 약 2,470 s(0.69h). 느린 노드(고정 1,285 s, 0.0117 s/행) → 약 3,160 s(0.88h). 가드 `GUARD_H` 1.05h(run_pipeline `--budget-s`, `--shrink-min 450` = 150글 × 3). **승인 Kaggle GPU ≤ 1.2h** 안. expq timeout 1.6h(Kaggle 대기 포함).
- 서버 CPU: 빌드 · 판정 각 1분 안(`nice -n 10`). 제출 0.
- 외부 가중치: 없음(A와 같은 공개 Flash iq3 조각 · ntl-segrun). 외부 자료: 위 prompt 표(CC-BY-SA-4.0).

## 산출

- `analysis_v21/H30_v1prompt/`: `design.md`, `make_h30.py`(입력 · 노트북 · 요청서 빌드 + 점검), `nb_h30.py`(셀), `judge_h30.py`(판정, `--selftest`), `result.md`.
- `out/v21/H30/`: prompt 표, 커널 출력(`flash_features.csv` · `flash_scores.npz` · `summary.json`), 판정 JSON.
