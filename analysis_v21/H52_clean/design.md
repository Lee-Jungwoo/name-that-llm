# v21-H52 design: 라이선스 깨끗한 판 Av734clean 준비(R77 최종 2판 후보) — 결과 전 커밋

- 2026-12-13 10:xx KST. T1 v21-H52 (task task_12f5aa099ef6, dispatch ctx_a85802670a96). 상위 S1. 근거: `out/orchestration/research/R1_kaggle_public_20261213-1035.md` R1c-09, 오케스트레이터 09:5x(사용은 12-09 사용자 허용, R77 최종 2판 중 하나는 라이선스 깨끗한 판 후보로 대리 점수와 함께 준비).
- 비교 기준(R18): **v21 = Av734p20**(`blkbeansoymilk/ntl-v20-h19-av734p20` v1, LB 0.734). 빌드 바탕도 Av734p20(노트북 sha `ce234b4f…`).
- 외부 가중치: 새로 더하는 것 없음. **빼기만** 함(아래 표).
- 자원: 서버 CPU ≤ 1h(`nice -n 10`, 2스레드), GPU 0, 제출 0, push 0. 받기: 메타 조회 + bitsandbytes wheel 두 벌(각 43MB, sha 비교 뒤 지움).

## 0. R75 줄 (실행 중 판, 노트북 바이트에서 읽음)
- 표기 없는 입력 6개 중 **예측에 닿는 것은 `nuridudak/ntl-q14-lora-v4` 하나**: 셀 27 MODELS `n14b_clean` = `adapters [OQ4, N14B]`, `adapter_weights [0.72, 0.28]`, member `w 2.5`, twin 0.35(셀 24 `l24_predict`: `P_acc = Σ aw_i · lsm(head_i)`). A 리더 plain 무게 합 10.5 중 2.5 × 0.72 = 1.8.
- 바뀐 행 수: 채점 런 로그를 못 봄(test 미리보기 3행) → **test에서 잴 수 없음**. 대신 2장 대리에서 base 대 clean argmax 바뀐 행을 셈. 토론 763824(HALX2158)는 같은 6개를 뺀 0.716 ~ 0.730 판 17개에서 LB −0.006 ~ −0.017을 적음 → 무게 ≠ 0 · 결정 바뀜 ≠ 0으로 봄(R75 통과).
- 나머지 5개는 무게 0 · 바뀐 행 0(1장 표 근거). 단 `nlm-offline-wheels`는 셀 9가 `**/bitsandbytes-*.whl` 전부를 pip install(`capture_output`) → 같은 이름 wheel이 lightningv08 assets(`name-that-llm-artifacts/qwen38-offline-linux/`, 43,139,553 B)에도 있음. 빼면 그 한 벌만 설치됨(3장 W 점검).

## 1. 할 일 1: A 입력 전수 라이선스 표
- 조회: `survey_lic.py`(Kaggle API 메타만, 12-13 지금) → `logs/survey_lic.json`. A kernel-metadata 47개(데이터셋 28 · 커널 출력 10 · 모델 9).
- 분류: **표기 있음**(Apache · MIT · CC BY · CC BY-SA · CC0 · Llama 3.1 Community · 'other'지만 설명에 구성품별 라이선스를 적은 것) / **표기 없음**('unknown', 또는 'other'인데 설명 비고 LICENSE 파일도 없음) / **비상업**(PriorLabs 등). 커널 출력은 Kaggle 공개 노트북 기본 Apache 2.0(추정, API에 칸 없음).
- result.md에 전수 표 + "표기 없음 · 비상업만" 표(칸 · 셀 · A 무게 · 바뀐 행).
- 비상업: lightningv08 assets 묶음의 PriorLabs(TabICL) 구성품은 A 노트북이 읽지 않음(셀 grep 0)을 확인해 적음(묶음 데이터셋 자체는 뺄 수 없음 — native · GSQ · prefit · wheel이 들어 있음).

## 2. 할 일 2: 대리 (결과 전 고정)
### 2.1 빌드 규칙(사후 선택 금지)
- **clean 주판 = n14b_clean을 `adapters [N14B]`, `adapter_weights [1.0]`, member w 2.5 그대로**(뺀 0.72 몫을 같은 칸의 남은 어댑터로 다시 맞춤 = 무게 합 보존). HALX2158 763820 · 763824의 clean과 같은 규칙. 다른 칸 무게 · 스위치 그대로.
- 민감도(빌드 안 함): (D) n14b_clean 칸 통째로 뺌(w 0).

### 2.2 대리 틀
- **한계(먼저 적음)**: OQ4 · N14B는 train 전체로 학습한 어댑터 하나씩이라 **OOF가 없습니다**(v20-H3 result 표, H18-H6 design 10.1). 그래서 같은 꼴의 우리 정직 OOF로 **대역**을 세웁니다. 크기는 진짜와 다를 수 있습니다(추정).
  - **OQ4 대역 = v15-H11 OOF**(`out/v15/H11/oof.npz`, Qwen3-14B-Base 앞 27층 L24꼴 LoRA, 단독 0.6376 — OQ4 meta.json 글 "OOF plain BA 0.6361"과 가장 가까움).
  - **N14B 대역 = v15-H3m s42 OOF**(`out/v15/H3/oof.npz`, Qwen3-8B, 단독 0.6164 — N14B 설명 "Alone 0.611"에 가장 가까운 우리 Qwen 계열 OOF). 민감도: H3m s1042(`out/v15/H3/s1042/oof.npz`).
  - 두 대역은 공식 fold OOF(B0와 다름)지만 행마다 그 행을 안 본 모델의 예측이라 정직합니다. 대역은 고정 무게로만 들어가 fold 고르기에 쓰이지 않습니다.
  - 대역 둘은 백본이 다릅니다(14B vs 8B). 진짜 OQ4 · N14B는 같은 백본 · 같은 층이라 서로 더 닮았을 것 → 대리는 '섞음 이득'을 크게 보고, 그래서 **빼는 손실을 크게 볼 쪽**(추정).
- **틀 = H34 · H44 B 틀(B0 A 근사, H5 M1b)**에 n14b 칸을 더함:
  - spine_base = lsm((3·q14v5 + 2·q8v5 + 1·ll8v5 + 2.5·(0.72·lsm(OQ4대역) + 0.28·lsm(N14B대역))) / 8.5)
  - spine_clean = lsm((3·q14v5 + 2·q8v5 + 1·ll8v5 + 2.5·lsm(N14B대역)) / 8.5)
  - spine_D = lsm((3·q14v5 + 2·q8v5 + 1·ll8v5) / 6) (= H34 spine)
  - 각 spine에 H34와 같은 nested(바깥 B0 fold k를 뺀 네 fold에서 몫 격자 0 ~ 2 고름): + nq8 → + PB-115 mt_lr. → B_base · B_clean · B_D. (재현 관문: B_D BA = 0.7109 ± 0.001, 아니면 멈춤.)
  - q25_14 · deb(w 1 · 1)는 OOF가 없어 틀에 없음. A의 GSQ · GLM V1 · CLM · 결정 층도 없음 → n14b 칸의 몫이 A보다 큼 → 대리 |Δ|는 부풀려짐(추정).
- 평가: `judge_h20.paired`(18-way argmax BA = `ntl_eval.wba`, 프롬프트 bootstrap 2,000, 고침 · 망침, f, SD = √(f/2699)). 주 줄 = **B_clean − B_base**. 참고 줄: spine만(nested 전), D − base, s1042 대역.

### 2.3 판정 입력 (결과 전 숫자)
- 이 카드는 보호용이라 채택 · 기각이 아니라 **R77 (ii)안 후보 자격**만 적습니다.
- **대리 띠**: 주 Δ를 R1c-09 · 763824 LB 띠(−0.006 ~ −0.017)와 견줌.
  - Δ ≥ −0.006(대리 손실이 띠의 가벼운 끝보다 작음) → "대리는 띠보다 가벼움"
  - −0.017 ≤ Δ < −0.006 → "대리는 띠 안"
  - Δ < −0.017 → "대리는 띠보다 무거움"
- **LB 기대(결과 전, 763824 근거)**: Av734clean ≈ 0.734 − (0.006 ~ 0.017) = **0.717 ~ 0.728**, 중심 0.725(HALX가 둘 다 낸 판의 손실 0.006 ~ 0.010 중앙 −0.008, 기준이 높을수록 손실이 컸으므로 −0.009로 봄). 763824는 clean 판이 기준과 상관없이 0.713 ~ 0.718에 모였다고 적음 → 아래 끝 0.717도 그럴듯함(추정).
- R77 쪽 제안(S1 · 사용자 몫): clean LB가 기준 − 0.002(0.732) 이상이면 (ii)안으로 그대로 둘 만함. 그 아래면 '실격 위험 대비 비용'으로 사용자 결정(기본값 = 넣지 않음, 주최 답 대기). B안(R1c-09 원 제안): OQ4 자리에 우리 v19 14B 2 epoch 어댑터(V17H1) — 같은 구조 · 같은 출력 꼴이 아니라 R51 밖이고 GPU가 들므로 이번엔 적기만.

## 3. 할 일 3: Av734clean 빌드 · CPU 점검 (push 안 함)
- 슬러그 `blkbeansoymilk/ntl-v21-h52-av734clean`(비공개, T4, 인터넷 끔, docker_image 없음). `make_av734clean.py` → `kernel_Av734clean/`.
- 바꾸는 것(이것뿐):
  1. kernel-metadata `dataset_sources`에서 6개 뺌: `nuridudak/ntl-q14-lora`, `nuridudak/ntl-q14-lora-v4`, `kirilltym/ntl-spectral-style-heads-paired-4404`, `bbucxi/qwen35-9b-safetensors`, `dhruvtibarewal/nlm-enc-v5`, `dhruvtibarewal/nlm-offline-wheels`. id · title · code_file 바꿈.
  2. 장착 점검 셀 3 · 6 · 7의 `_SLUGS`에서 같은 6개 이름 뺌.
  3. 셀 9: `OQ1 = first(…ntl-q14-lora…)` → `OQ1 = None`, `OQ4 = first(…ntl-q14-lora-v4…)` → `OQ4 = None`(OQ1은 원래 안 씀; 그냥 두면 assert로 멈춤).
  4. 셀 27: n14b_clean `"adapters": [OQ4, N14B], "adapter_weights": [0.72, 0.28]` → `"adapters": [N14B], "adapter_weights": [1.0]`.
  5. ipynb `metadata.kaggle`을 손 노트북 꼴로 줄임: `{accelerator: nvidiaTeslaT4, isInternetEnabled: false, language: python, sourceType: notebook, isGpuEnabled: true}`(spec_v21 덧붙임 2).
- `comp_stack.py`(셀 25, qwen3_5 tokattn이 qwen35-9b를 찾는 곳)는 셀 26 `COMP_SEC = 0.0` · `--comp_w 0.0`이라 실행되지 않음 → 바이트 그대로 둠.
- **CPU 점검 `check_av734clean.py`(PASS 아니면 끝내지 않음)**:
  - N: 셀 수 같음, 바뀐 셀 = {3, 6, 7, 9, 27}뿐, 각 셀의 줄 차이가 위 지정 줄뿐, 마크다운 · 다른 셀 같음, pool 판 20 assert 셀(245,586) 그대로, 바탕 sha `ce234b4f…`.
  - M: 메타 차이 = id · title · code_file · dataset_sources(정확히 6개 빠짐, 나머지 순서 그대로), 비공개 · 인터넷 끔 · T4 · docker 없음, `metadata.kaggle` 꼴 정확히 위 5키.
  - L: 빌드 노트북 전체(모든 셀 · kernel-metadata)에 뺀 6개 슬러그 · 마운트 이름이 남은 곳 = 셀 24 정렬 키 dict · 셀 25 comp_stack(실행 안 함) · 마크다운 감사 글뿐인지 목록으로 적음; 실행되는 코드 경로(셀 3 · 6 · 7 · 9 · 27)에는 0.
  - C: 모든 코드 셀(매직 줄 뺌) compile, `%%writefile` 셀도 compile.
  - W: 두 wheel sha256 같음(nlm-offline-wheels 판 vs lightningv08 assets 판), 빌드 뒤 지움.
  - S: 셀 9를 가짜 `/kaggle/input` 트리(6개 없음, 나머지 파일 이름만)로 돌리진 않음(큰 셀) — 대신 셀 9 · 27의 바뀐 줄을 ast로 읽어 `OQ4` 참조 0, MODELS n14b 칸 adapters 길이 1 · weights [1.0] 확인.
- 요청서 `req/av734clean.json`(expq kaggle_kernel, T4×2, timeout 1.0h, done_marker 'rows: [245586] (v20 = 245,586)') — **짓고 validate만, 넣지 않음**. 제출 요청서 없음.
- R43 시간 장부: n14b_clean이 어댑터 2개 → 1개라 그 칸 GPU 시간 약 절반(A 장부 0.78 / 0.43h → 약 −0.2 ~ −0.4h, 추정). V1 덮개는 같거나 조금 늘어남(추정). 9h 상한 위험 없음.

## 4. R73 grep
- 라이선스 · clean 카드: hypotheses_v19 · v20 · v21 · EXPERIMENTS 0건(R1c-09 '라이선스 위험 카드는 v19 ~ v21에 없음'과 같음). n14b 칸을 바꾼 카드: 0건(v20-H3 result는 OQ4 · N14B를 'OOF 없음'으로 닫음 — 같은 칸 재학습 길, 이 카드와 다름).

## 5. 삭제
- 받은 wheel 두 벌(약 86MB)은 sha 비교 뒤 지움. 체크포인트 · 캐시 없음.

## 6. 덧붙임 (대리 뒤 · 빌드 전, 코드 일치 탐침 = R55 K0류, 성능 문턱 아님)
- W 탐침(`logs/wheel_sha.log`): 두 wheel sha256 같음(`55348a9a…`, 43,139,553 B). pip 26.3 시험(같은 바이트 가짜 wheel 두 경로): **두 경로 → `ResolutionImpossible`(아무것도 설치 안 함)**, 한 경로 → 설치. 곧 A의 셀 9 `pip install`(capture_output)은 아마 bitsandbytes를 설치하지 않았고, wheel 데이터셋만 빼면 **설치되는 쪽으로 바뀜**(Kaggle 이미지 pip도 새 resolver라 같다고 봄, 추정). 주 프로세스에 bnb 사용처는 없지만(GSQ는 자기 `--target`에 따로 설치) A와 같은 입력을 지키려고 빌드 변경을 하나 더함:
  6. 셀 9: wheel glob 결과가 한 벌이면 같은 파일을 `/kaggle/temp/h52-whl/`에 복사해 경로 두 개로 pip에 넘김(A와 같은 "같은 바이트 두 경로" 입력 → pip 버전과 무관하게 A와 같은 결과).
- 점검 N의 '바뀐 셀' 목록은 그대로 {3, 6, 7, 9, 27}(셀 9 안 줄만 늘어남).
