# v20-H17 설계: 위쪽 무리 조사 — Open Pool 밖 공개 데이터 크기 표 (CPU, 읽기만)

작성: T1 "실험 v20-H17" (task_6a5ed5585e50, dispatch ctx_8a066907b571), 2026-12-12 04:3x KST. 근거: S8 반성 25회 `out/orchestration/reflection_20261212-0420.md` 3.4(1.3 · 1.4와 함께), S1 지시. **결과 전 커밋.**

## 0. 한 줄
- **가설**: 0.76 위 무리와 우리 사이 차이의 일부는 학습 데이터 양입니다. Open Pool 판 22 정리판(321,365행) 밖에 라벨 맞는 공개 데이터가 ≥ 50,000행 있으면, v20-H16 warm-start 코드에 추가 행만 바꿔 넣은 "새 데이터 warm-start 판"을 열 수 있습니다.
- **바꾸는 요소**: 없음(조사). 학습 · GPU · TPU 0.
- **외부 가중치**: 없음(받는 것은 데이터와 메타데이터뿐).

## 1. 할 일
- (a) Kaggle · HF 공개 데이터셋 중 대회 라벨 18개(전부 또는 일부)를 가진 것 전부를 표로 적습니다(`survey.md`). 열: slug, 올린 이, 판 · 갱신 시각, 라이선스, 행 수, 라벨별 행(대회 라벨 이름으로 맞춤), 이름 맞추기 규칙, 판 22에 이미 든 출처인지(`source_dataset` 또는 `also_in`), 판 22와 글 키 겹침 행 수.
  - 판 22에 든 출처(직접 `source_dataset` 76개 + `also_in` 포함 합 약 90개)는 "들어감"으로만 적고, 판 22 반영 뒤 새 판이 올라왔는지(갱신 시각 > 판 22 12-08)만 봅니다.
  - 찾기: `kaggle datasets list -s <검색어> --sort-by updated`(대회 이름, ntl, name-that-llm, llm generations, 라벨 모델 이름 18개 등), 대회 노트북 입력 목록(`kaggle kernels list --competition name-that-llm` → `kernels pull -m`), HF 공개 데이터셋(무료 다운로드만).
  - 받기: 파일 목록 · 크기로 먼저 거름. 판 22 밖 후보만 받음. 5GB 넘으면 `df -h .` 먼저. `out/v20/H17/` 아래, 끝나면 지움.
- (b) 대회 토론(`kaggle competitions topics` 류, 읽기만) 중 0.76 위 팀원 글, "how we got 0.8" 류, 데이터 출처를 말한 글 — 주장 그대로 따옴 + 링크.
- (c) `dhruvtibarewal/nlm-l24-adapters-v5` 설명 · 저자 노트북의 학습 행 수 · epoch · 데이터 출처 → tpul24(77,820행, 1 epoch + 대회 행 2 epoch) 대비 행 수 비 · epoch 비 한 줄.

## 2. "새 데이터" 셈 규칙 (결과 전 고정)
후보 데이터셋 행을 모아 차례로 뺍니다.
1. 대회 라벨 18개로 이름을 맞출 수 있는 행만(맞추기 규칙은 표에 적음; 모호한 이름 — 예: "gemini-flash", "claude" — 은 뺌).
2. 빈 글 · 글 키(NFKC · 공백 · casefold sha256, `analysis_v20/H2_cellretrain/pool_overlap.key`) 중복 뺌.
3. 판 22 원본(348,023행) · train · test와 글 키 겹침 뺌.
4. 정리 규칙 ③: TF-IDF(word, stop_words english, sublinear_tf, train+후보 fit) train 최대 cos ≥ 0.3 뺌(`analysis_v20/H13_tpu3/pool22_count.py`와 같은 방법).
5. 남은 행 = "새 데이터 행". 라벨별 행, 출처별 행을 적습니다.

## 3. 판정 (결과 전, S1 지시 그대로)
- Open Pool 판 22 정리판(321,365행) 밖에서 **라벨 맞는 새 데이터 ≥ 50,000행**(판 22 · train · test와 글 키 겹침 뺀 뒤, 정리 규칙 ③ TF-IDF train 최대 cos < 0.3 적용 뒤)을 찾으면 **PASS** → result.md 끝에 "새 데이터 warm-start 판"(v20-H16 코드 재사용, 추가 행만 바꿈) 한 줄 설계안(행 수, 라벨 분포, 예상 TPU 시간)을 적습니다. design T1은 S1이 띄웁니다.
- 못 찾으면 **FAIL** → "이 길을 닫음"을 적습니다.
- 보조 기록(판정과 무관): 판 22 정리판과 새 데이터 합이 tpul24 77,820행 대비 몇 배인지, 공개 v5 학습 행 수 대비 몇 배인지.

## 4. 지킬 것
- 비용 0: 유료 API 금지, Kaggle GPU · TPU 0(조회 · 로컬 CPU만). train.csv 글을 검색어 · 요청에 넣지 않음. 키 출력 · 커밋 금지.
- 서버 CPU는 v20-H16 T1과 나눠 씀: 무거운 셈은 `nice -n 10`.
- 받은 데이터는 `out/v20/H17/`(git 밖), 끝나면 지우고 result.md "삭제함"에 적음.

## 5. 시간
- CPU 2 ~ 3h(추정). 3.5h(약 08:00 KST)를 넘으면 그때까지의 표로 끝냅니다.

## 6. 덧붙임 (05:1x KST, 행 수 셈 전 — 후보 목록만 본 뒤)
- 검색에서 대회와 무관한 범용 증류 말뭉치가 많이 나왔습니다(HF `*Fable-5-traces`, `*-claude-code`, `GPT-5.5-…-Distillation-Dataset`, `qwen3.8-max-glm5.2-kimi-k3-distillation` 등 — 에이전트 · 코드 · CoT 궤적, 라벨은 이름만 1 ~ 3개).
- **판정 셈(2장)의 "라벨 맞는 새 데이터"는 꼴이 대회 글과 같은 행만 셉니다**: 한 프롬프트에 대한 한 번의 산문 답(대회용으로 만든 생성 데이터 또는 같은 꼴의 단발 Q&A). 도구 호출 · 에이전트 궤적 · 코드 diff · 다중 턴 대화는 "꼴 다름"으로 표에 따로 적고 행 수를 따로 세되(받기 비용이 크면 메타데이터 행 수만), PASS 셈에는 넣지 않습니다.
- 까닭: v18-H7 #7(같은 꼴 새 생성 데이터도 공개 스택 위 이득 없음, 토론 763835 · 765712), warm-start 판은 대회 꼴 글을 전제로 함. 문턱 50,000행은 그대로입니다.
