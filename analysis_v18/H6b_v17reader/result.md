# v18-H6b 결과: 12-10 B·B0·C′의 우리 판독기를 H11 → V17H1로 (12-08, CPU만, GPU 0분, push·실행·제출 0)

- 설계: `design.md` **089fe4a**(결과 전). 그 뒤 판정 기준은 바꾸지 않았습니다.
- 결과 전 덧붙임: `analysis_v18/H6_public/design.md` 10.4(B′·B0 두 판·"V17H1 Δ > H11 Δ이면 B 대신 B′ 먼저"), `analysis_v18/H7_beyond73/result.md` 3장 5번(C″ 틀·띠·C 자리 고르기).
- 외부 가중치·남의 OOF 파일은 받지 않았습니다. `b0_two.sh real`은 지금 거절(종료 3)을 확인했습니다.

## 1. 판정 입력 (준비 끝 여부, design 8장)

| 항목 | 결과 | 근거 |
|---|---|---|
| V17H1 판독기 스크립트 | `h6b_v17.py` = H6 `h6_h11.py`에서 머리말 + CFG h14 한 줄(어댑터 `ntl_lora_v17h1_fold{k}_s42.pt`·OOF `ntl_lora_v17h1_oof.npz`)만 다름(md5 eb91d202…) | `make_v17_reader.py`, smoke V0 |
| B′ 틀 `kernel_Bp/` (`blkbeansoymilk/ntl-v18-h6b-bp`) | `check_kernels.py Bp` **PASS**: 원본 셀 바뀜 0, H6 kernel_B와 다른 셀 = 판독기·실행·끝 셀 셋, 실행 셀 = B 셀에서 스크립트·npz 이름만(w 0.10·fold 3·7.3h 그대로), 출처 = 원본 + 우리 데이터셋 둘, 지금 가드로 push 막힘(남의 출처 41) | `logs/check_kernels.log` |
| C″ 틀 `kernel_Cpp/` (`ntl-v18-h6b-cpp`) | **PASS**: 바뀐 원본 셀 = infer.py(H7 C′와 같은 ext 칸)·MODELS 둘. MODELS = q14v5 빠짐 + v17h1 ext w 3.0, 나머지 5칸 원문 그대로, plain 가중 합 10.5 그대로. CPP_FOLDS 3, CPP_STOP_H 2.17 | 같음 |
| C″w 대체 틀 `kernel_Cppw/` | **PASS**: q25_14·deb 빠짐 + v17h1 w 2.0(fold 1, 1.5h = H7 C′ 상수) | 같음 |
| C″ 시간 규칙 | 네 경우(N 4,000·6,000 × 속도 a·b) 모두 fold 3 통과, 가장 빠듯한 N 6,000·속도 b에서 Stage 1 끝 −0.00h(뺀 q14v5 1.77h = V17H1 fold 3 1.77h) | `logs/cpp_time.log` |
| CPU smoke (우리 V17H1 칸 코드 경로) | **19/19 PASS** (5분 29초, 1코어, 최대 0.73GB) | `logs/smoke_v17.log` |
| B0 변환 smoke | **8/8 PASS** (9초, 0.13GB) | `logs/smoke_b0.log` |
| B0 계산 경로(대역 PUB) | `b0_two.sh standin` 끝까지 돎(ntl_eval 5회 6 ~ 23초, 최대 0.49GB, 합 약 1분) → `b0_decide.py` 판정 입력 줄이 나옴. **대역 PUB는 우리 H9·4B OOF로 만든 가짜라 숫자는 판정에 쓰지 않음** | `logs/b0_two_standin.log` |
| expq 요청서 | `req/commit_{Bp,Cpp,Cppw}.json`: 지금 출처 오류 1건(12-10 전 정상), 해제 시각 뒤(시험 사본) 오류 0. `req/b0_two.json`(cpu): 오류 0 — 단 스크립트가 00:00 전에는 거절 | `logs/req_validate.log` |

판정 입력: **준비 끝 — B′·C″·C″w 틀 PASS, smoke 19/19·8/8, B0 두 판 명령 준비(시각 잠금), 결과 전 덧붙임 H6 design 10.4·H7 result 3장 5번.** 결과(B0 Δ 두 개, LB)는 12-10 뒤 S1이 design 4장 규칙으로 판정합니다.

## 2. smoke 항목 (원문 줄 요약)

- V0 스크립트 차이 6줄(머리말 -1 +3, CFG -1 +1), V0b 설정 이름, **V1 정상 경로**: fold [0,1,2], 검증 일치 1.0, 기록 oof_md5 = 가짜 V17H1 OOF(가짜 H11 OOF와 다름) → H11 파일을 읽지 않음. V4 토크나이저 = H11 데이터셋 파일(source dataset). V2 fold 평균 = V17H1 어댑터로 따로 계산한 값(최대 차 0.00e+00), H11 어댑터 값과는 다름. **V3 V17H1 데이터셋이 없으면 skip**("ntl_lora_v17h1_oof.npz 없음"), H11로 조용히 바뀌지 않음.
- B0 ~ B3 B′ 실행 셀: 채점 경로 V17H1 fold 3 → w 0.10 섞기 값 = 공식(최대 차 < 1e-10), 커밋 경로 기록만, 섞기 실패 → `== H6 B SKIPPED (A kept) ==`.
- C4 ~ C6 C″: 바뀐 infer.py RUNNERS = l24·enc·ext, MODELS = [v17h1, q8v5, ll8v5, n14b_clean, q25_14, deb], 실행 셀 ok → `== H6b CPP V17 READY ==`, skip·프로세스 죽음 → DEGENERATE(커밋 max-folds 1, 채점 3, 마감 NB_T0 + 2.17h), 진짜 `h6b_v17.py` + 실행 셀(작은 모델, cpu) → fold [0,1,2] → ext 40행 유한 → READY.
- B0 변환: 한 배열·확률·공개 순서·섞은 행 / 판독기별 배열(V22 가중 3·2·1) / parquet → 우리 순서 log 확률 재현, labels 없음·행 빠짐·이름 모르는 배열 둘·라벨 집합 다름 → 멈춤.

## 3. 알게 된 것

- q14v5 출력은 infer.py의 LP 세 칸(plain w 3.0, twin = 같은 묶음 행 3.0 × 0.35, gauss 0.70)으로만 들어가 합 → Sinkhorn → `final-logits.npz` → V1 GLM(사전 분포)·후처리로 갑니다. **q14v5 OOF로 학습한 뒤쪽 머리는 없습니다**(PB-115 LR+LGB는 자기 train 특징으로 커널 안에서 맞춤). 그래서 C″는 머리 재학습 없이 됩니다. 대신 twin·gauss 두 머리를 잃습니다(우리 판독기에는 centered 머리·gauss용 train 특징 경로가 없음) — C″의 음수 쪽 위험으로 design 4.3에 적었습니다.
- V17H1 커널 칸에는 우리 데이터셋이 둘 필요합니다: `ntl-v17-h1-weights`(어댑터·OOF)와 `ntl-v15-h11-weights`(V17H1이 학습 때 쓴 H11 토크나이저 파일 두 개, Kaggle 14B tokenizer_config md5가 다름).
- C″는 q14v5(어댑터 6 + gauss용 train 패스)를 빼므로 V17H1 fold 3을 넣어도 Stage 1이 늦어지지 않습니다(가장 빠듯한 경우 −0.00h). C′(H11 fold 1)보다 fold를 세 배 쓸 수 있습니다.
- 대역 PUB로 돌린 B0 경로에서, 0.1 격자 nested는 PUB 몫을 0.1 ~ 0.3으로 고릅니다(대역이 약해서, 숫자는 판정에 쓰지 않음). 진짜 공개 OOF에서는 PUB가 강하므로 고른 몫이 크게 다를 것입니다(추정).

## 4. 12-10 00:00 뒤 순서 (S1용, H6 design 10.3에 끼움)

1. (H6 10.3의 1 ~ 4번 그대로: 해제 확인 → `at_open_check.py` → A push → A 제출)
2. **B0 두 판**: `.venv/bin/python tools/exp_queue/expq.py submit --file analysis_v18/H6b_v17reader/req/b0_two.json`(requester_dispatch는 S1 id로 바꾸면 알림을 받음). 형식을 못 읽으면 로그의 "npz 내용"을 보고 `B0_SRC=… B0_CONVERT_ARGS="--key … --labels-sorted"`로 다시(요청서 cmd 앞에 붙임). 판정 입력 줄 `== 판정 입력 (B0 두 판, design 4.1): Δ_H11 … | Δ_V17 … | 규칙 n …`.
3. 규칙 1(또는 B0 2시간 실패 기본값) → `expq.py submit --file analysis_v18/H6b_v17reader/req/commit_Bp.json` → 커밋 로그에 V17H1 검증(status ok, 일치 ≥ 0.98)과 `== H6 B DONE ==`, `== H6 KERNEL DONE ==` → 제출(B 대신). 규칙 2 → H6 `commit_B.json` 그대로.
4. C 자리(A LB ≥ 0.700 뒤): 규칙 1·3 → `req/commit_Cpp.json`, 커밋 로그 `== H6b CPP V17 READY ==` 확인 뒤 제출. C″ 커밋 실행이 q14v5를 뺀 탓의 Traceback이면 `req/commit_Cppw.json`. 규칙 2 → H7 `commit_Cp.json`.
5. 틀을 다시 만들 때(원본이 12-10에 바뀌었으면): `make_v17_reader.py` → `make_kernel_bp.py`·`make_kernel_cpp.py Cpp|Cppw [새 원본 폴더]` → `check_kernels.py`(해제 뒤에는 G1만 FAIL이 정상).

## 5. 파일

- 문서: `design.md`, 이 파일. 도구: `make_v17_reader.py`, `make_kernel_bp.py`, `make_kernel_cpp.py`, `check_kernels.py`, `cpp_time.py`, `b0_two.sh`, `b0_convert.py`, `b0_decide.py`, smoke `smoke_v17.py`·`smoke_b0.py`.
- 커널 틀(push 안 함): `kernel_Bp/`, `kernel_Cpp/`, `kernel_Cppw/`(각 `make_record.json`). 판독기 `h6b_v17.py`. 요청서 `req/`.
- 삭제함: `out/v18/H6b/smoke_v17` 42M(smoke 산출물: 작은 모델·가짜 어댑터·npz), `out/v18/H6b/smoke_b0` 7.7M(가짜 공개 OOF 형식), `out/v18/H6b/b0_standin` 1.6M(대역 PUB·sk npz). 체크포인트·캐시는 만들지 않았습니다.
