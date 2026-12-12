# v20-H10 결과: #4 q8v5 warm-start(B0 fold) — K0 PASS, P0 커널·요청서 지어 둠(내지 않음)

T1 "실험 v20-H10"(task_2772d3f202cb, 자기 dispatch ctx_ba93a31c7be3). design **29c8335**(결과 전), 빌드 **5d7496e**(K0 push 전), 이 파일·P0 stop 고침은 결과 커밋.

## 판정 제안: K0 PASS
코드 일치 (a)·(b)·(c)가 모두 문턱 안입니다. P0 stop을 K0 실측으로 **1.13h**로 고쳤습니다(design 6장 식, K0류 결과 뒤 고침, R55).
P0 `ntl-v20-h10-q8wsp0`는 12-12 09:04 cron 뒤 S1이 칸을 줄 때 냅니다. 요청서는 `req/q8ws_p0.json`입니다.

### K0 숫자 (`logs/judge_k0.log`, 커널 로그 `out/v20/H10/k0_out/`)
| 항목 | 값 | 문턱 | 판정 |
|---|---|---|---|
| (a) 업데이트 전 B0 fold 0 128행 vs `q8v5_oof_B0.npz` | 행 중심 cos **최소 0.999993**(중앙 1.000000) | > 0.999 | PASS |
| (a) 참고 | argmax 일치 128/128, 확률 최대 차 0.0047, lp 최대 차 0.0255. 업데이트 전 정확도 0.672 | — | — |
| (b) 4업데이트(72행, B0 fold 1~4) | GradScaler 건너뜀 **0**, 손실 0.840 / 0.700 / 1.150 / 1.042(유한) | 0 | PASS |
| (c) 변화 | LoRA B 노름 0.369, 머리 1.076 | > 0 | PASS |
| (c) 저장 → 다시 읽기 | 키·shape·dtype 공개 f0와 같음(LoRA 336 / 머리 20), 값 비트 일치, adapter_config 바이트 같음 | 모두 참 | PASS |
| (c) A식 추론(합침 fp16) 32행 vs 학습 꼴 | 중심 cos 최소 **0.999997**, argmax 32/32, 확률 최대 차 0.0040 | > 0.999 | PASS |
| (d) 실측 | 학습 **0.345 s/행**(추정 0.47 ~ 0.69보다 빠름), 추론 **0.109 s/행**(GPU 한 장), GPU0 최대 10.89 GiB / 14.7 | — | P0 stop 고침 |

- 단계 시간(`run.log`): 베이스 복사 188초(샤드 5개 중 4개, 15.14 GB — 앞 24층 고르기로 아낀 몫은 작음), 적재 72초(GPU0 9.90 GiB), (a) 14초, 4업데이트 25초, 저장·검사·A식 8초. 스크립트 0.088h.
- 커널 상태: 04:52:5x push → 04:54 RUNNING → 04:59 COMPLETE(1분 간격 조회 상한 약 6분). expq done 05:03:15.

## P0 stop 고침 (결과 뒤 고침, K0 s/행, R55 — 성능 문턱은 그대로)
- 식(design 6장): 0.12 + 7,163 × 0.345 × 1.15 / 3600 + 6 × 540 × 0.109 × 1.2 / 3600 + 0.1 = **1.13h**(올림).
- 빌드 때 1.9h / hard 2.0h → **stop 1.13h / hard 1.23h**(첫 셀 기준). expq timeout 1.8h(대기 포함). 커널 `kernel_q8wsp0/` 다시 빌드. K0 커널 바이트는 그대로입니다.
- 예상 P0 벽시계(추정): 적재 0.075 + 학습 0.69 + 점검 0.10 + 저장·A식 0.03 ≈ **0.9h**. budget_5w #4 P0 1.1 ~ 1.6h보다 작습니다.
- 위험(추정): s/행은 대회 행 72개로 잰 값입니다. 추가 행이 더 길면 학습이 늘어납니다. 그래도 안쪽 멈춤(stop − 420초)에 걸리면 공식 단계 미완 → design 5장 "미결" 규칙대로 판정합니다.
- 다음 주 장부(R50): #4 나머지 5어댑터도 같은 비율이면 6 × 0.8 ≈ 4.8h(추정, 장부 5.0 ~ 7.1h → 아래 끝 밑). S1이 budget_5w에 반영합니다.

## 빌드한 것
| 것 | 경로 | 점검 |
|---|---|---|
| 학습·탐침 코드 | `q8ws.py`(probe / fold / smoke) | CPU smoke: probe 길 (b)(c) PASS(A식 cos 0.9999994, `logs/smoke.log`), fold 길 끝까지(`== Q8WS P0 DONE … complete True`, `logs/smoke_fold.log`), 샤드 고르기·UNEXPECTED만 |
| K0 커널 | `kernel_q8wsk0/` = `blkbeansoymilk/ntl-v20-h10-q8wsk0` v1 | 입력 3(대회, `dhruvtibarewal/nlm-l24-adapters-v5`, 모델 `qwen-lm/qwen-3/Transformers/8b-base/1`), T4×2, docker 고정 없음, 비공개 |
| P0 커널 | `kernel_q8wsp0/` = `blkbeansoymilk/ntl-v20-h10-q8wsp0`(push 안 함) | 입력 4(+ `blkbeansoymilk/ntl-v20h2-data` v1 ready), 셀 1 = q8ws.py 바이트 그대로, stop 1.13h / hard 1.23h |
| P0 요청서 | `req/q8ws_p0.json`(requester_dispatch ctx_ba93a31c7be3) | done `== Q8WS P0 DONE`, 산출 `out/v20/H10/p0_out/q8ws/{q8ws_f0_oof.npz,result_f0.json,q8v5ws_f0/}` |
| 판정 | `judge_k0.py`, `judge_p0.py`(ntl_eval `Base.delta`, R54 가드 값) | 자기 점검: 공개 OOF를 그대로 넣으면 cos 1.000000·Δ 0(FAIL), 30행에 정답을 넣으면 Δ +0.0148 [+0.0062, +0.0232] PASS |

- P0 뒤 할 일: `judge_p0.py out/v20/H10/p0_out/q8ws` 판정(key `lp` = A식). PASS면 같은 커널을 FOLD만 바꿔 f1 ~ f4·full(full은 B0 전 행 학습이라 짝 OOF 없음)로 갑니다.

## GPU·시간
- GPU: K0 1회. `kaggle quota` 0.46h → **0.36h**(쓴 몫 약 0.10h, 12-12 09:00 KST에 사라짐). 제출 0. 다른 커널 건드림 0(TPU `ntl-v19-tpu-cl6b2`는 COMPLETE 상태로 봄, 손대지 않음).
- CPU 약 0.8h(조사·smoke·빌드·판정).

판정 입력: K0 PASS — (a) 중심 cos 최소 0.999993(> 0.999, argmax 128/128), (b) 건너뜀 0 / 4업데이트, (c) LoRA Δ 0.369·머리 Δ 1.076, 파일 키·shape·dtype·값 일치, A식 cos 최소 0.999997, (d) 학습 0.345 s/행·추론 0.109 s/행 → P0 stop 1.13h / hard 1.23h(결과 뒤 고침, K0류), GPU ≈ 0.10h.

삭제함:
- 받은 공개 q8v5_f0 사본 `out/v20/H10/dl/`(116 MB). 다시 받기: `kaggle datasets download dhruvtibarewal/nlm-l24-adapters-v5 -f q8v5_f0/<파일>`.
- CPU smoke 재료·출력 scratchpad `h10smoke/`(121 MB), judge 자기 점검 재료 `h10judge/`(212 KB).
- 탐침 어댑터 사본 `probe_adapter/`(약 121 MB)는 커널 안에서 지움(받지 않음).
- 남김: `out/v20/H10/k0_out/`(76 KB: probe.json, probe_lp.npz, probe_astyle.npz, run.log, 노트북 로그).

## P0 결과 (12-12, T1 v20-GPU1212, expq `v20_h10_q8wsp0`, `ntl-v20-h10-q8wsp0` v1, 요청서 `req/q8ws_p0_g1212.json` = `q8ws_p0.json`에서 요청자만 바꿈, 노트북 sha256 8ae8adb0… 빌드 그대로)
- 09:06 push → 10:11 done(expq 1시간 5분 44초), 노트북 안 **1.02h**, complete True, GradScaler 건너뜀 extra 0 / official 0, 학습 0.415(추가) · 0.430(공식) s/행.
- 판정(`judge_p0.py`, design 5장 문턱 그대로, `logs/p0_judge.log`):
  - `CURVE start 0.6241 extra@212 0.5444 extra@423 0.5926 official@40 0.5963 official@80 0.6056 official@120 0.6130`
  - `== 판정 입력 (v20-H10 P0, B0 fold 0 540행, key lp): 단독 BA 0.6130 vs 공개 OOF 0.6241 | Δ -0.0111 [-0.0406, +0.0218] P(Δ>0) 0.249 | 고침 26 / 망침 32 | f 0.1611 | 완료 True | FAIL`
  - key lp_train(학습 꼴, 참고)도 같은 수(Δ −0.0111, FAIL). A식 cos 최소 0.999995.
  - R54 가드 값(판정 밖): maxprob 평균 차 +0.021, top1−top2 중앙 차 +0.047, 클래스 평균 최대 차 0.018 → pass True.
- **판정 제안: FAIL**(Δ −0.0111 ≤ 0). 추가 행 단계에서 0.6241 → 0.5444로 떨어지고 공식 단계에서 0.6130까지만 돌아옴(마지막 구간 오름 +0.0074 < 문턱과의 차 0.0211 → 미결 아님).
- PC v20-H14(같은 카드 PC판)는 R60으로 미시작이라 이 Kaggle 결과가 먼저 난 쪽. 다음 걸음(#13 q14v5 PC판 등)은 S1 몫.

삭제함: P0 어댑터 `out/v20/H10/p0_out/q8ws/q8v5ws_f0/`(116 MB, FAIL이라 안 남김). 남김: `out/v20/H10/p0_out/`(240 KB: q8ws_f0_oof.npz, result_f0.json, run.log, judge_p0_lp.json, 노트북 로그), 사본 `logs/p0_run.log` · `logs/p0_judge.log` · `logs/p0_judge_lp.json`.
