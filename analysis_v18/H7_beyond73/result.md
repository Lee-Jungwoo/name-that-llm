# v18-H7 결과: "0.73 → 0.76" 조사 + C′ 커널 틀 + GLM 커버리지 셈 (12-08, CPU만, GPU 0분, push·실행·제출 0)

- 설계: `design.md` **b6ce83a**(결과 전). 그 뒤 판정 기준은 바꾸지 않았습니다.
- 외부 가중치·남의 OOF 파일은 받지 않았습니다. 받은 것: 대회 토론 글(166주제·682글), 공개 노트북 코드·메타데이터 7판(v18-H6 18판에 더함), 모델 목록 메타데이터.

## 1. 판정 입력 (design 4장)

| 항목 | 값 | 파일 |
|---|---|---|
| (가) 채택 가능 요소(할 수 있음 + GPU ≤ 10h + 근거 있는 기대 ≥ +0.005) | **0개** (15줄 중) | `survey.md` 1장 |
| (가) 기준 밖 가장 큰 근거 | #1 Qwen3.8-27B dense 판독기: 토론 fold 0 단독 0.711(약 250k 글) vs 우리 H11 fold 0 0.6352; GPU 추정 A100 13 ~ 18h → 10h 넘음 | `survey.md` 1·5장 |
| (가) 묶음 후보 | #2 segrun `--seq-batch 8` 버그 고침(54특징 머리 OOF +0.010 ~ +0.012, PB-115 +0.000), #4 320토큰(근거 엇갈림), #9 후처리 | `survey.md` 1장 |
| (가) 0.731 ~ 0.735 공개 판 | 모두 V22와 같은 판독기·입력, 마지막 결정 층 상수만 다름. 검증 LB 최고 0.730 | `survey.md` 2장, `logs/nb_diff.log` |
| (나) C′ 틀 | `kernel_Cp/` = A − q25_14 − DeBERTa + H11 **fold 1**(w 2.0). `check_kernel_cp.py` **PASS**(바뀐 원본 셀 2개 = infer.py ext 9줄·MODELS 4줄, 판독기 가중 합 10.5 그대로, 지금 가드로 push 막힘), CPU smoke **14/14** | `logs/check_kernel_cp.log`, `logs/smoke_cp.log` |
| (나) 시간 규칙 k | 네 경우(N 4,000·6,000 × 속도 a·b) 모두 fold 1만 통과: Stage 1 끝 −0.04 ~ +0.22h(≤ +0.25h), fold 2는 +0.33 ~ +0.76h → **CP_FOLDS = 1** | `logs/stack_time.log` |
| (나) C′ 띠(결과 전, 그대로) | C′ − A ≥ +0.012 확실한 개선 / ≤ −0.012 바꾸기 계열 닫음(먼저 V1 커버리지·GSQ·native 실행 비교) / 그 사이 차이 없음 | `design.md` 4.2 |
| (나) C′ 기대(설계 −0.004 ~ +0.010 → 조사 뒤) | **−0.010 ~ +0.002**(추정): q25_14를 더 강한 판으로 바꿈 0.651 → 0.647, 자체 판독기 넣기·바꾸기 22번 모두 바탕 아래 | `survey.md` #5 |
| (다) 커버리지 | 우리 v18 OOF에서 GLM 질량 상위 40% 안 진짜 GLM 행 **R(0.40) = 1.0000**(30% 0.9900, 25% 0.9667) → 40% 위 추가 이득 **+0.0000** < +0.005 → **커버리지 축 닫음(상한 부족)** | `coverage.md`, `logs/coverage.log` |
| (다) V1 시간 | 글당 4.80초(V22 식) / 4.28초(실측), N 4,000·40% = 2.95h(V22 식) / 1.90h(실측 비율). 상한 0.30으로 내리면 약 0.47 ~ 0.59h가 남음(H11 fold 1개분, 참고) | `coverage.md` 2·3장 |

판정 입력: **(가) 채택 가능 요소 0개 → design 4.1 실패 기준(12-10 뒤 첫 주 = A·B·C′, 이 카드 닫음) / (나) C′ 틀 PASS, k = 1, 기대 −0.010 ~ +0.002 / (다) 커버리지 축 닫음(R(0.40) = 1.0000, 추가 이득 +0.0000)**.
판정은 S1이 합니다. 기준 밖 큰 카드 초안(#1 27B 판독기)은 `survey.md` 5장.

## 2. 숫자 원문 (로그에서 옮김)

- `logs/coverage.log`: "v18 판독기(H9 0.4 + H11 0.6): 1순위 BA(평균 재현율) 0.6532, GLM 두 라벨 재현율 0.3500, 틀린 진짜 GLM 행 195", c 0.40 행 "1.0000 0.9967 1.0000 +0.0000", "글당 rows 평균 153.9 (중앙 166, 160 상한에 걸린 글 40.61%), 글당 4.80 s, 고정 1964 s".
- `logs/stack_time.log`(추정 모형): N 4,000 속도 a "setup+판독기 합 5.17 h → GSQ 시작 마감 4.5h 넘음", 속도 b "2.90 h → 안"; "C′ H11 fold 1: 0.49 h − 뺀 q25_14·deb 0.52 h = Stage 1 끝 -0.03 h → 통과", "fold 2 … +0.33 h → 넘음". H39 채점 ≤ 7시간 31분과 맞는 쪽은 속도 b(추정).
- `logs/check_kernel_cp.log`: "판정: PASS (Cp, blkbeansoymilk/ntl-v18-h7-cp, 셀 36 -> 40)", "G1 … 남의 출처 41개".
- `logs/smoke_cp.log`: "### smoke_cp: 14/14 PASS".
- `logs/req_validate.log`: `req/commit_Cp.json` 지금 가드로는 출처 오류 1건(12-10 00:00 전 정상). requester_dispatch는 이 T1(ctx_5734dc246424)이라, S1이 낼 때 자기 id로 바꾸면 알림을 받습니다.

## 3. C′를 낼 때 (12-10 뒤, S1용 순서)

1. A의 LB ≥ 0.700 확인(design 3장: 아니면 C′ 안 띄움). 제출 순서 권고: A → B → C′(C′ 기대가 B보다 낮음, `survey.md` 4장).
2. `.venv/bin/python -I analysis_v18/H7_beyond73/make_kernel_cp.py` → `check_kernel_cp.py`(G1만 FAIL이면 정상: 해제 패치 뒤에는 G1이 FAIL로 바뀜 — 남의 출처가 허용되므로. 그 줄 말고 모두 PASS여야 함).
3. `expq.py submit --file analysis_v18/H7_beyond73/req/commit_Cp.json` → 커밋 실행 로그에 `== H7 CP H11 READY ==`(fold 0 검증 일치 ≥ 0.98)와 `== H6 KERNEL DONE ==` 확인.
4. 채점 뒤 로그를 받을 수 없으므로, 커밋 실행이 READY인 판만 제출합니다. 채점 실행에서 H11이 실패하면 infer.py가 h11 칸을 빼고(= A − q25_14 − deb) 그대로 냅니다 → LB가 낮으면 띠 해석 전에 이 가능성을 먼저 적습니다.
5. **덧붙임 (12-08 17시, 결과 전 — S8 반성 11회 4.1 'B·C′ 판', v18-H6b가 씀. C′ 판정 띠는 바꾸지 않음)**: C″ 틀을 더합니다. 자세한 설계 `analysis_v18/H6b_v17reader/design.md` 4.3(커밋 089fe4a).
   - **C″ = A − q14v5 + 우리 V17H1 fold 3(w 3.0)**: 공개에서 가장 무거운 판독기 칸 q14v5(같은 Qwen3-14B 앞 27층, w 3.0, twin 0.35, gauss 0.70)를 통째로 빼고 V17H1 plain 한 칸을 넣음. q14v5 출력이 가는 곳을 V22 코드에서 확인함: LP 세 칸 → 합 → Sinkhorn → `final-logits.npz` → V1 GLM(사전 분포)·후처리. q14v5 OOF로 학습한 뒤쪽 머리는 없음(PB-115는 자기 train 특징으로 커널 안에서 맞춤) → 머리 재학습 없이 바꿀 수 있음. 시간 규칙(V17H1 fold k ≤ 뺀 q14v5 + 0.25h, 네 경우) → k = 3, 커널 안 마감 노트북 시작 + 2.17h. 틀 `analysis_v18/H6b_v17reader/kernel_Cpp/`, 요청서 `req/commit_Cpp.json`, READY 표시 `== H6b CPP V17 READY ==`.
   - 대체 틀 **C″w** = C′에서 H11만 V17H1로(`kernel_Cppw/`). C″ 커밋 실행이 q14v5를 빼서 생긴 구조 문제로 깨질 때만 씁니다.
   - **판정 띠는 C′와 같음**(±0.012, design 4.2). C 자리는 C′와 C″ 중 하나만: v18-H6 design 10.4의 B0 두 판에서 Δ_V17 > Δ_H11(그리고 > 0)이면 C″, Δ_V17 ≤ Δ_H11이고 Δ_H11 > 0이면 C′ 그대로, 둘 다 ≤ 0이면 C″를 C′보다 먼저(B0는 C 자리에 참고로만).

## 4. 파일

- 문서: `design.md`, `survey.md`, `coverage.md`, 이 파일.
- 도구: `fetch_disc.sh`(토론 받기·점수 언급 찾기, 12-09 22:00 전 S1이 다시 돌려 새 근거 확인 가능), `nb_diff.py`, `coverage.py`, `stack_time.py`, `make_kernel_cp.py`, `check_kernel_cp.py`, `smoke_cp.py`, `h7_ext.py`(커널 안 ext 판독기 칸).
- 커널 틀: `kernel_Cp/`(push 안 함), 요청서 `req/commit_Cp.json`.
- 원자료(커밋 안 함): `out/v18/H7/disc/`(토론), `out/v18/H7/pull/`(노트북 7판), `out/v18/H7/kernels_*.csv`, `out/v18/H7/md_goodpjw_kaushik.txt`.
- 삭제함: `out/v18/H7/h7cp_*`(smoke 산출물, 각 1MB 아래, 3회분), `out/v18/H7/tmp*`(expq 검증 임시 상태 폴더). 체크포인트·캐시는 만들지 않았습니다.
