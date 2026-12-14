# v22-H8 banany4: banany338 V4(= kirilltym V27 + MIX_FROM 6, 공개 실측 0.738) 바이트 사본 → R85′ 순위용 1칸 (설계, 결과 전)

- 가설 한 줄: 같은 V27 바이트에 `MIX_FROM 10 → 6` 한 줄만 바꾼 판(banany338 V4, 실측 0.738)이 우리 기준 Avkir(LB 0.737)보다 순위용으로 한 칸 위.
- 바꾸는 요소 하나: Avkir(ipynb af2b6d0a) 셀 1개 첫 줄 `MIX_FROM = 10` → V4의 그 줄 바이트(`MIX_FROM = 6  # [ours, V3] …`). 나머지 셀 · 입력 35 · metadata.kaggle 5키 그대로.
- 외부 가중치: Avkir와 같음(입력 35, 각자 라이선스). 노트북 상류 kirilltym V27 = Apache-2.0. 출처 banany338/name-that-llm-0-738-explained-readers-glm-kimi V4(run 382538994, 제출 59844542 0.738), ipynb sha256 09bc1202…(`kaggle kernels pull …/4`).
- 근거(make_h8.py, diff_h8.py 로그): V4 vs Avkir = %%writefile 모듈 39/39 같음, 코드 diff = MIX_FROM 한 줄(채점) + 읽기 전용 요약 셀(채점 아님). Avkir + 1줄이 더 작은 diff라 그쪽으로 지음. 주의: 기본 pull(판 번호 없음)은 V9 초안(V4 + n_exact 7, 취소됨)을 주므로 쓰지 않음.
- R80: 바이트 사본 · 상수만 바꾼 판(R88 예외) — CPU 점검 = ipynb 줄 diff 1, 입력 == V4, 파이썬 셀 51개 파싱 OK, sha c76ff864….
- 예산: Kaggle GPU ≤ 0.1h(FAST_COMMIT 약 3분, hard 0.5h), 제출 1(R85′), 서버 CPU 수 분.
- 실행: 노트북 T4×2 FAST_COMMIT. QUEUED 10분이면 R45″(같은 바이트 스크립트 커널).
- LB 문턱(결과 전): ≥ 0.739 → R64 두 번 읽기 후보 · 0.738 → 순위용 그대로(v22 기준 안 바꿈) · ≤ 0.737 → 무승부(타이밍 흔들림, 다시 안 냄).
