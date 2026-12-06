# 실험 v16-H6 결과: 준비만 — Mistral-7B-v0.3 base 앞 24층 bf16 판독기, GPU는 조건 뒤

**상태: 준비 끝, GPU 안 씀.** 백본을 고르고, 공식본·라이선스를 확인하고, 코드·CPU smoke·S4 요청서(`req/`에 커밋만)까지 했습니다. S1 답(msg_390add789b31): 기본값대로 Mistral로 진행합니다. S4에는 S1 지시 뒤(H11 50% 점 결과에 따라)에 보냅니다. GPU 0시간, 판정 입력 없음, 제출 없음.

## 1. 고른 백본 (design.md 2장)

| 기준 | Gemma-2-9B (보류) | **Mistral-7B-v0.3 (고름)** |
|---|---|---|
| Kaggle Models 공식본 | 있음(`google/gemma-2/transformers/gemma-2-9b/2`), 우리 계정 파일 목록 **403** | v0.3 없음(공식은 v0.1만) → **우리 계정 비공개 데이터셋**에 HF 공식 safetensors 3개(14.5GB) + 라이선스, 커널이 sha256 확인 |
| 라이선스 동의 | 안 됨(Kaggle 403, HF gated manual, 서버 HF 토큰 없음) → S1에 "사용자 행동 필요" 보냄(msg_1f80471b0236) | 필요 없음(HF gated False, Apache-2.0) |
| A100 bf16 학습(추정) | 약 5 ~ 6시간 | **약 6.3 ~ 7.6시간**, VM 2 ~ 3개, 상한 10시간 |

외부 가중치: `mistralai/Mistral-7B-v0.3` base 공식 원본만(revision `caa1feb0e54d415e2df31207e5f4e273e33509b1`, safetensors sha256 3개는 design.md 2.1).

## 2. 한 것

| 항목 | 경로 | 커밋 |
|---|---|---|
| 설계(판정 기준·멈춤·R9 결과 전 고정) | `design.md` | **76cbd1c** |
| 토큰 길이 실측 (Mistral 대 Qwen) | `tok_stats.py`, `logs/tok_stats.log` | 76cbd1c |
| 실행 사본 만들기 (v16-H3 사본 → Mistral, 학습 EMA 발산 조건, R1′ 곡선 출구, 예산 10h) | `make_v16h6_run.py` (md5 a98a8c14…) → `train_v16h6_run.py` md5 275e2cc8… | c27aa62 |
| CPU smoke | `smoke_cpu.py`, `run_smoke.sh`, `req/smoke_cpu.json`, 로그 `logs/smoke_cpu.log` | c27aa62, 이 커밋 |
| Colab 도구 (v16-H3 것 복사, 베이스 Mistral `vm_get_base.py`, CURVE STOP, A100만, GPU 합 10h) | `colab/` (README 포함) | 이 커밋 |
| **S4 요청서 (보내지 않음)** | **`req/s4_request.md`** | 이 커밋 |
| 평가 스크립트·expq 요청 (학습 뒤에만) | `run_eval.sh`, `req/eval.json` | 이 커밋 |

## 3. 토큰 길이 (`logs/tok_stats.log`, 서버 transformers 5.24.1)

| 토크나이저 | train 평균 토큰 | train 383 넘음 | 풀 평균 | 풀 383 넘음 | echo 입력 평균 (풀) |
|---|---|---|---|---|---|
| Mistral-7B-v0.3 (어휘 32,768) | 167.1 | 9행 (0.33%, 최대 441) | 164.4 | 942행 (0.41%) | 332.6 |
| Qwen3-8B-Base (어휘 151,669) | 146.8 | 0행 | 145.7 | 39행 (0.02%) | 293.4 |

- Mistral이 같은 글을 1.134배 길게 자릅니다. 계산량은 H9(8B 18층) 대비 약 1.71배입니다(층 24/18 × 층당 1.131 × 토큰 1.134).
- train 9행이 잘려서 T5 조건을 "잘림 0"에서 "≤ 1%(기록)"로 바꿨습니다(design.md 3장, 결과 전).
- "\n\n" = [29473, 781, 781], BOS 1 `<s>`, EOS 2 `</s>`, pad 없음(→ 2로 채움).

## 4. CPU smoke (expq `v16_h6_smoke_cpu`, 22:37:38 시작, 39분 36초, 최대 RSS 2.14GB, done)

작은 무작위 Mistral 32층(hidden 32, seed 0으로 새로 만듦)에서 24층을 남겼습니다. `작은 모델: MistralModel 남긴 층 24 / LoRA 96 / 학습 파라미터 91,154 / 남는 키 72`. **27개 점검 모두 PASS(FAIL 0), `### V16H6 SMOKE 통과 | 39.6분`, Traceback 0.**

| 칸 | 결과 (로그 그대로) |
|---|---|
| A 처음 실행 (5.5분) | V16H6 설정 줄 True(예산 10h·mistral·BOS 1·패딩 2), T2 mistral·Linear4bit 0·LoRA 96, T5b 토크나이저 id True, T5 train 잘림 9개(≤ 1%) True, echo 구분 [29473, 781, 781], T3 230,950행, 탐침 P3·P5 → P5, lr 갱신 1 = 5.0000e-05 / 머리 2.5000e-04, 스텝 9 STOP(종료 코드 3), 곡선 파일 train_ema_mean 칸 |
| B 이어 하기 → 끝 (24.5분) | 9/20에서 이어 하기·배치 해시 같음, 곡선 8점 모두 '계속'(점 4 한 번 오름), 점 4~8 학습 EMA 실제 값 유한, T4 20/20, choice end, Stage 2 fold 0~4, OOF 키·모양 = H3m oof.npz, T9 fp16 경로(일치 1.0), `== V16H6 TRAIN DONE ==` |
| D1 | 두 점 연속 오름 + 학습 EMA 오름 → 점 5 `== V16H6 DIVERGE STOP ==`, 종료 코드 6 |
| D1′ | 두 점 연속 오름 + 학습 EMA 내려감 → "기록만 하고 계속", 스텝 14 STOP(3) |
| D2 | `50% 점 검증 손실 1.9500 > 25% 점 1.9000` + 학습 EMA 오름 → 점 4 멈춤(6) |
| D3 | 검증 손실 NaN + 학습 EMA 오름 → 점 4 멈춤(6) |
| E | `R1′ 50% 점 BA 0.1300 < 12.5% 점 BA 0.1000 + 0.04` → 점 4 `== V16H6 CURVE STOP ==`(6) |
| E′ | 점 4 BA 0.15 → 계속, 스텝 11 STOP(3) |

(작은 모델이라 BA·손실 숫자는 의미 없음. GPU 경로 bf16·탐침 메모리는 VM 첫 로그 줄로 봄.)

## 5. R9: Kaggle 추론 실현성 (계산, 추정, design.md 6장)

- fp16(기본): T4 장마다 약 11GiB(가중치 10.0GiB + 어댑터 + 활성 약 1GiB) < 15GiB, 약 0.14 ~ 0.22초/행·fold → 숨은 test 6,000행 × 5 fold, 두 장 동시 약 0.6 ~ 0.9시간. 4,000행이면 0.4 ~ 0.6시간.
- nf4-fp16(대체): 약 4GiB, 약 0.21 ~ 0.22초/행. bf16 에뮬레이션은 약 1.8초/행이라 쓰지 않음.
- fp16 넘침은 학습 VM의 T9 일치(기준 H9 0.9915)로 미리 봅니다. 실측(공식 가중치 + 무작위 머리, Kaggle)은 비공개 데이터셋을 올린 뒤 T2 일입니다.

## 6. 판정

판정 입력 없음(학습 안 함). 미리 고정한 기준(design.md 8장): nested (M + V16H6) + clean3 X − (M) + X의 SK Δ(M 기본 4B / H3m2 / H9, S1이 넣었으면 + H11) ≥ +0.007이고 구간 하한 > 0이면 채택 후보, +0.004 ≤ Δ < +0.007 묶음 후보(구성원), Δ < +0.004 또는 단독 OOF < 0.58 기각(구성원에서 뺌), GPU 10시간에 닿으면 미결, 발산·곡선 출구 멈춤이면 판정 입력 없음.

## 7. 띄우게 되면

1. S1 지시 뒤 `req/s4_request.md`의 "---" 아래 본문을 S4(ctx_ea59e09f0ee3)에 보내고 `out/orchestration/requests.md`에 한 줄 적기(승인 줄에 S1 메시지 id).
2. 학습이 끝나면 `req/eval.json`을 expq에 냄(H11을 구성원으로 넣었으면 cmd 앞에 `H11=<npz:키>`).
3. Kaggle 제출 커널(T2): 우리 계정 비공개 데이터셋 `ntl-mistral-7b-v03-base`(가칭)에 공식 safetensors 3개 + config·토크나이저 + LICENSE를 올리고 sha256 확인.

삭제함: `out/v16/H6/smoke/work` 231M, `out/v16/H6/smoke/run` 116K (smoke 산출, 이 가설이 만든 것). 남김: `out/v16/H6/tok_mistral` 2.7M(공식 토크나이저·config, 가중치 없음, smoke 다시 돌릴 때와 Kaggle 커널 점검에 씀).
