# 실험 v16-H3 결과: 준비만, 문턱 미달로 안 띄움

**상태: 준비만, 문턱 미달로 안 띄움.** 오케스트레이터 답(msg_12b5bcbf61ac): 12-04 결정(기대 +0.007 미만은 단독 가설로 안 띄움)으로 v16-H3은 Colab에 띄우지 않습니다. 설계·코드·CPU smoke·S4 요청서까지 했습니다. 요청서는 `req/`에 커밋만 하고 S4에 보내지 않았습니다. GPU 0시간, 판정 입력 없음, 제출 없음.

## 1. 한 것

| 항목 | 경로 | 커밋 |
|---|---|---|
| 설계(판정 기준 결과 전 고정) | `design.md` | dd38105 |
| 실행 사본 만들기 (H9 사본 → 24층·lr 1e-4·warmup 10%·1 epoch·발산 멈춤) | `make_v16h3_run.py` (md5 56da42a7…) → `train_v16h3_run.py` md5 79a48416… | dd38105 |
| CPU smoke | `smoke_cpu.py`, `run_smoke.sh`, `req/smoke_cpu.json`, 로그 `logs/smoke_cpu.log` | 29bc0cb, 이 커밋 |
| Colab 도구 (H9 것 복사, 세션 `ntl-v16h3`, A100만, GPU 합 8h, 발산이면 `CHAIN FAIL`) | `colab/` (README 포함) | 5a2b0c5 |
| **S4 요청서 (보내지 않음)** | **`req/s4_request.md`** | 5a2b0c5 |
| 평가 스크립트·expq 요청 (학습 뒤에만) | `run_eval.sh`, `req/eval.json` | 5a2b0c5 |

외부 가중치: `Qwen/Qwen3-8B-Base` 공식 원본(revision 49e3418f, sha256 = H9와 같음)만. 남이 학습한 가중치 없음.

## 2. CPU smoke (expq `v16_h3_smoke_cpu`, 19:29:38 시작, 23분 7초, 최대 RSS 2.01GB)

작은 무작위 Qwen3 36층(hidden 32, seed 0으로 새로 만듦)에서 24층을 남김: `작은 모델: 남긴 층 24 / LoRA 96 / 학습 파라미터 91,154 / 남는 키 132`. 22개 점검 모두 PASS, `### V16H3 SMOKE 통과 | 23.1분`, Traceback 0.

| 칸 | 결과 (로그 그대로) |
|---|---|
| A 처음 실행 | V16H3 설정 줄 True, T2 Linear4bit 0 / LoRA 96, 깊이 [2,4,6,8,12,16,20,24], T3 230,950행, 탐침 후보 P3·P5만 → P5, lr 갱신 1 = 5.0000e-05(머리 2.5000e-04), 갱신 2 = 9.9384e-05(식 값과 같음, warmup 2 = 20 x 10%), 스텝 9에서 STOP(종료 코드 3), 체크포인트 배치 해시 b054f0a43adf |
| B 이어 하기 → 끝 | 9/20에서 이어 하기·배치 해시 같음, 곡선 8점(3,5,8,10,13,15,18,20) 모두 '계속'(점 4에서 한 번 오름 1.8 → 1.85, H3m 모양), T4 20/20, choice end, warmup Stage 1 2 / Stage 2 2(= ⌊40/20⌋), Stage 2 fold 0~4, OOF 키·모양 = H3m oof.npz, T9 fp16 경로(1순위 일치 1.0), `== V16H3 TRAIN DONE ==` |
| D1 | `== V16H3 DIVERGE STOP == 곡선 점 5: 검증 손실 두 점 연속 오름 1.8000 -> 1.8500 -> 1.9000`, 종료 코드 6 |
| D2 | `== V16H3 DIVERGE STOP == 곡선 점 4: 50% 점 검증 손실 1.9500 > 25% 점 1.9000`, 종료 코드 6 |
| D3 | `== V16H3 DIVERGE STOP == 곡선 점 4: 검증 손실 nan …`, 종료 코드 6 |

(작은 모델이라 BA·손실 숫자는 의미 없음. GPU 경로 bf16·탐침 메모리는 VM 첫 로그 줄로 봄.)

## 3. 띄울 때의 시간 예상 (추정, design.md 4장)

- A100 40GB: 탐침이 P3(8x1 checkpointing 켬)을 고를 것(P5는 24층에서 약 38GiB > 탐침 상한 34GiB), 0.49 ~ 0.58초/스텝 → Stage 1 28,869스텝 3.9 ~ 4.7시간 + 곡선 약 0.1 + Stage 2·T9 약 0.55 + VM 준비 0.3 x 2 → **약 5 ~ 6시간, VM 2개**, GPU 합 8시간 안.
- **L4로는 8시간 안에 못 끝냄**: H9 L4 실측 1.587초/스텝 x 24/18 ≈ 2.1초/스텝 → Stage 1만 약 17시간. 그래서 요청서는 A100만(L4 VM 하나만 섞여도 합 약 8.8시간, 추정). 카드의 "R7: 8B라 L4에서도 됨"은 GPU 합 8시간 안에서는 맞지 않습니다.
- CPU: 평가 약 40분 1코어(학습 뒤).

## 4. 판정

판정 입력 없음(학습 안 함). 미리 고정한 기준(design.md 6장): (c4) 4B / H3m2 / H9 / V16H3 각 1/4 + clean3 X − (b″) 각 1/3 + X의 SK Δ ≥ +0.007이고 구간 하한 > 0이면 채택 후보, 0 < Δ < +0.007 묶음 후보, Δ ≤ 0 또는 단독 OOF BA < 0.6164 기각, GPU 8시간에 닿으면 미결.

## 5. 띄우게 되면

1. S1이 사용자 OK를 받으면 `req/s4_request.md`의 "---" 아래 본문을 S4(ctx_ea59e09f0ee3)에 보내고 `out/orchestration/requests.md`에 한 줄 적기(승인 줄에 S1 메시지 id).
2. 학습이 끝나면 `req/eval.json`을 expq에 내고, 결과를 이 파일에 적은 뒤 판정 입력 보고.

삭제함: `out/v16/H3/smoke/work` 156M, `out/v16/H3/smoke/run` 112K (smoke 산출, 이 가설이 만든 것). 남김: `out/v16/H3/smoke/tok8b`(공식 토크나이저 두 파일, smoke 다시 돌릴 때 씀).
