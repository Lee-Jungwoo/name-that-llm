# v20-H20 result (빌드 단계; P0 결과 전)

- design: 2bc2b97(결과 전) · 8bab31e(빌드 때 행 규칙 덧붙임, 결과 전). 판정 틀 · 문턱 그대로.

## 빌드 (12-12 11:3x)

| 무엇 | 자리 | 상태 |
|---|---|---|
| 행 고르기 | `rows_gem.py` → `out/v20/H20/ds/rows_gem.parquet`(sha256 `0c16b5e2…`, 16,350행 = 학습 15,950 + dev 400), 수 `logs/rows_gem.json` | 됨 |
| 데이터셋 | `blkbeansoymilk/ntl-v20h20-data`(비공개, CC BY-SA 4.0, 7.9 MB, 대회 train 글 없음) | 12-12 11:2x 올림 |
| 학습 | `sibtrain.py`(Qwen3-4B-Base fp16 고정 + LoRA r16 scale 2.0 × 252 투영, 후보 안 판별 CE, torchrun DDP 기울기 all_reduce, 중간 점검 5번) | smoke PASS |
| 읽기 | `sibscore.py`(clm_member 읽기 꼴, 어댑터 fp16 병합, 4태그 → 54 특징) | smoke PASS |
| 커널 | `kernel_gemp0/` 슬러그 `blkbeansoymilk/ntl-v20-h20-gemp0`(`make_kernel.py`, 비공개 · 인터넷 끔 · T4×2 · docker 핀 없음, 입력 = 대회 + 우리 데이터셋 + `qwen-lm/qwen-3/Transformers/4b-base/1`, stop 6.0h / hard 7.0h) | 빌드 PASS, push 안 함 |
| 판정 | `judge_h20.py` (결과 전) | 자기 대조 PASS |
| 요청서 | `req/p0.json` (kaggle_kernel, timeout_h 7.5, 요청자 ctx_cceab9661d5f) | expq에 **안 넣음**(아래 push 조건) |

### smoke (로컬 CPU, `out/venv_torch/venv`, 베이스 대신 Qwen2.5-Coder-0.5B-Instruct — 같은 투영 이름)
- 학습 torchrun 2 프로세스(gloo): 16글 · 64토큰 · 3 step → 어댑터 168 투영(24층 × 7) 저장, 중간 점검 dev 3번 기록, 0.053h.
- 병합 읽기 대조: 학습 LoRA 래퍼로 잰 태그별 log-prob 합 vs `sibscore.py` 병합 읽기 6글 × 4태그, 최대 차 **0.00032**(fp32) → 이름 · scale · 병합 일치.
- 노트북 실행 셀 흉내(셀 1 · 2를 파일로, 셀 3를 가짜 `/kaggle` 뿌리에서; 환경 변수 `SIB_KROOT` · `SIB_DEVICE` · `SIB_SMOKE_*`로만 작게): 학습 2 step → train 54행(클래스당 3) 읽기 → `train_feats.npz` 합침 · 순서 assert → `== H20 P0 DONE ==`(`logs/smoke_sim_cell.log`). 처음 흉내에서 CPU fp16 읽기가 매우 느린 것을 보고 sibscore를 CPU면 fp32로 고침(GPU 길은 그대로).
- 판정 자기 대조(`judge_h20.py --selftest`): A 근사 OOF BA **0.6402**, fold 0 **0.6426** 재현; w 0 → Δ 0 · 고침 0 · 망침 0; 균등 head → Δ 0 · 바뀜 0; 정답 누설 head → fold 0 Δ +0.0537(고침 29, 망침 0, 바뀜 24.2% 적용) — 판정 길이 실제로 행을 바꿈(`logs/selftest_leak_verdict.txt`).

## push 조건 (브리프 4)
- H19 Av734 제출 59727891은 12-12 11:03 KST PENDING(registry · hypotheses_v20 H19 줄, 11:3x 확인). LB가 나오기 전이므로 `req/p0.json`을 expq에 넣지 않았습니다. Av734 LB ≥ 0.731이 나오면 `.venv/bin/python tools/exp_queue/expq.py submit --file analysis_v20/H20_sibclm/req/p0.json`.

## 삭제함
- smoke 산출물 `out/v20/H20/smoke/`(75 MB: 작은 모델 어댑터 2개 · 가짜 kroot · 점수) 지움. 남김: `out/v20/H20/ds/`(7.9 MB, 데이터셋 원본), `out/v20/H20/selftest/`(40 KB).

## P0 결과 (12-12 21:2x, `ntl-v20-h20-gemp0c`, 2h36m)

- 커널: gemp0 → gemp0b 누적 2.4h QUEUED → S7 33회 GPU probe 바로 RUNNING → 같은 바이트 새 슬러그 gemp0c, 18:54 ~ 21:27 KST. 학습 996 step 다 함(15,950글 × 1 epoch, 2.37h), stop 없음.
- 판정(`judge_h20.py`, 결과 전 고정, 출력 `judge_p0c/`): **P0 FAIL — fold 0 Δ −0.0037 [−0.0111, +0.0037](2 SD 0.0091), 고침 2 / 망침 4, 읽은 행 120 중 바뀜 7(5.8 %); 참고 5 fold Δ +0.0011 [−0.0030, +0.0056] 고침 18 / 망침 15; head 단독 4-way BA 0.555 < A 무리 안 0.69; dev BA4 곡선 0.235 → 0.36 → 0.48 → 0.49 → 0.4975(포화)**.
- **판정: FAIL.** Δ가 문턱(2 SD)에 못 미치고 음수이며, 고침 > 망침 × 1.5도 거짓입니다. 4B 판별 LM이 Gemini 넷 안에서 A(무리 안 BA 0.69)보다 약해(0.555), 섞어도 행을 거의 못 고칩니다.
- 다음: fold 1 ~ 4 · 다른 무리(Claude · GLM) 판은 띄우지 않습니다. 같은 꼴(우리 학습 4B class LM)은 닫습니다(추정 원인: 공식 글 없이 pool 글만으로 학습, dev BA4 0.50에서 포화).

## 삭제함 (P0 뒤)
- `out/v20/H20/gemp0c_out/sib/adapter.safetensors`(132 MB, 판정 뒤). 남김: `train_feats.npz`(1.5 MB) · meta · curve · score 로그.
