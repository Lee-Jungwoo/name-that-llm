# v21-H8 result: V1 `--prefetch` P0 — **FAIL**(시간 −15 % 문턱 반대로 +67.6 % 느려짐, page cache 다툼), 카드 1 닫음 제안

- design `eba1c9d`(결과 전), 빌드 `872e7cb`, judge · PASS 뒤 빌더 `eb03174`(결과 전). T1 v21-H8(task task_b9fe11b0d3d7, dispatch ctx_eff9dfe71d78).
- 비교 기준: v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734).
- 실행 경과:
  - R70 probe: `ntl-v21-h8-qprobe1`을 22:45:26 push했고, 22:46에 COMPLETE(바로 RUNNING)였습니다. 같은 시각 v21-H2 qprobe3는 QUEUED였습니다.
  - expq job `v21_h8_p0`: 22:47 접수 → 22:48 Kaggle RUNNING → done(1시간 21분 15초). 커널 로그 `H8 runs finished at 1.267 h`, 네 판 모두 code 0입니다.
- **GPU 사용: 커널 1.267h + probe 약 1분**(가드 1.75h 안). CPU: 빌드 · 점검 · 판정 각 1분 안. 제출 0, 받기 10 MB.
- 노드: T4×2, CPU 4개, RAM 31.3 GiB, /kaggle/temp 여유 2,513 GiB, 조각 Flash 109.5 GiB · GLM-5.3 259.0 GiB. `drop_caches`는 네 판 모두 rc 2(권한 없음)였습니다.

## 1. 판 (`logs/judge_h8.log` 그대로, 80글 · 11,826행)

| 판(순서) | total s | tokenize | Σ올리기(ready) | Σsegment | GPU 바쁨 | RAM 사용 최대 | Cached 최대 |
|---|---|---|---|---|---|---|---|
| ① Flash prefetch | **1,223** | 198(차가움) | 622 | 1,020 | 142 | 3.9 GiB | 29.5 GiB |
| ② GLM-5.3 prefetch | **1,628** | 10 | 803 | 1,606 | 327 | 3.1 GiB | 29.3 GiB |
| ③ Flash 없음 | **520** | 8 | 273 | 508 | 155 | 4.3 GiB | 29.4 GiB |
| ④ GLM-5.3 없음 | **1,181** | 6 | 614 | 1,162 | 330 | 3.0 GiB | 29.5 GiB |

- segment 시간을 보면 원인이 드러납니다.
  - GLM-5.3 prefetch는 조각 시간이 **50 s ↔ 106 ~ 131 s로 번갈아** 나옵니다(load 31 ~ 39 ↔ 42 ~ 65 s). 없음 판은 대부분 42 ~ 49 s입니다.
  - Flash prefetch는 둘째 조각 하나에서만 454 s(load 372 s)가 걸렸습니다.
  - prefetch 스레드의 읽기 속도는 170 ~ 343 MB/s입니다(Flash 208 ~ 259, GLM-5.3 170 ~ 343).
- 읽기(추정): 지금 조각(약 14 ~ 18 GiB, mmap)과 미리 읽는 다음 조각을 합치면 page cache(약 29 GiB)를 넘습니다. 그래서 서로를 밀어냅니다. RAM 사용(회수 가능 cache 뺌)은 3 ~ 4 GiB라 게이트 (c)는 이 다툼을 잡지 못합니다. Cached 최대가 29.3 ~ 29.5 GiB로 꽉 찬 것이 그 흔적입니다.
- 순서 영향: prefetch 판을 먼저 돌렸습니다(design대로, 보수적). ①의 차가운 tokenize 198 s를 빼도 Flash는 1,025 vs 512 s로 prefetch가 느립니다. GLM-5.3은 두 판 모두 둘째에 돌았는데도 1,628 vs 1,181 s입니다. drop_caches가 안 됐지만, 없음 판들 앞에 다른 모델의 큰 조각(110 · 259 GiB)이 읽혀서 없음 판도 사실상 차가웠습니다(추정).

## 2. 게이트 (design 3장, 결과 전 고정)

- (a) 점수 바이트 같음: **True**. Flash · GLM-5.3 모두 ids · offsets · tokens · scores · n_prefix가 array_equal이고 max |Δ| 0.0, features.csv 바이트도 같습니다. "same bytes"는 확인됐습니다.
- (b) 전체 시간: T_없음 1,701 s, T_prefetch 2,851 s, **gain −0.676**(문턱 ≥ +0.15) → **False**.
- (c) RAM 최대 3.92 GiB < 27 → True.
- **판정 입력: v21-H8 P0 FAIL — (a) True (b) gain −0.676 (c) RAM 3.92 GiB.** 커널 안 게이트도 FAIL(`== H8 PROBE DONE (FAIL) ==`)입니다.
- 제안: **카드 1(V1 `--prefetch`) 닫음.** Av734pf는 빌드하지 않았습니다(`make_av734pf.py`는 결과 전 커밋만, 실행 안 함). 제출 없음.

## 3. 이 노드의 V1 속도 → 실효 덮개 모의 (보고만, `judge_h8.py` 끝 절)

| 노드 모형(고정 = total − GPU 바쁨, 행당 = 바쁨 / 행) | Flash 고정 · 행당 | GLM-5.3 고정 · 행당 | 창 1.80h | 창 2.10h | 창 2.40h |
|---|---|---|---|---|---|
| 없음(= A) | 365 s · 0.01310 | 851 s · 0.02788 | 0.196 → **0.196** | 0.247 → **0.243** | 0.298 → 0.282 |
| prefetch | 1,081 s · 0.01198 | 1,301 s · 0.02761 | 0.196 → 0.145 | 0.247 → 0.186 | 0.298 → 0.228 |
| (참고) 상수 `V1_COST` | 638 s · 0.01172 | 1,326 s · 0.01949 | — | 0.247 → 0.247 | — |
| (참고) v19-H7 노드 읽기 C(v21-H4) | 1,285 s · 0.0117 | 1,324 s · 0.02375 | 0.196 → 0.156 | 0.247 → 0.204 | — |

- **이 노드는 빨랐습니다.** Flash 고정 365 s < 상수 638 s, 조각 올리기 약 370 MB/s(H7 노드 133 MB/s)입니다. 그래서 A(없음)의 실효 덮개는 계획과 거의 같습니다(2.10h 0.243 vs 0.247). v21-H4 곡선으로 보면 손실은 약 0입니다.
- 지금까지 본 노드는 둘입니다. 느린 노드 하나(H7, 12-09), 빠른 노드 하나(이번)입니다. "채점 노드가 느려 V1이 shrink"하는 상태는 있을 수 있지만 늘 그런 것은 아닙니다(추정).

## 4. 카드 2 · 3 p 다시 적기 (v21-H4 result 2장 표 고침)

| 카드 | 전 p · E × p | 새 p · E × p | 이유 |
|---|---|---|---|
| 2 `--gsq_deadline` 느린 노드 가드 | 0.2 · +0.0010 | **0.1 · +0.0005** | 느린 노드 비율 1/2 관측(표본 2). 빠른 노드에서는 V1 손실이 약 0이라 가드가 켜질 일이 없음. 문턱을 정할 채점 런 시간 정보는 여전히 없음. R47 경계도 그대로 |
| 3 gauss train 패스 미리 계산 | 0.3 · +0.0006 | **0.15 · +0.0003** | 빠른 노드에서 V1 창 +0.15 ~ 0.30h는 평평한 쪽(0.243 → 0.27 ~ 0.28: 곡선 +0.000 ~ +0.0004). 느린 노드에서만 +0.002 |
| 4 CLM 9h 가드 | ≈ 0 | ≈ 0 | 그대로(보호) |

- V1 시간 묶음 합은 E × p 약 +0.0008입니다(R72 문턱 +0.002 아래). prefetch 없이 V1 I/O를 숨길 다른 같은 바이트 경로는 payload에 없습니다. `--pack`은 점수를 바꿔 닫혔습니다(652ecb5). 그래서 이 묶음은 **띄우지 않음**을 제안합니다. 2 · 3번은 채점 노드가 느렸다는 새 근거(예: 같은 코드 LB가 크게 떨어짐)가 나올 때만 다시 봅니다.

## 5. 덧붙임 (판정 밖)

- `--prefetch`를 켠 공개 판이 있다면 같은 노드에서 V1이 약 1.7배 느려집니다(80글 기준). 공개 저자들이 꺼 둔 것과 맞습니다.
- R70 기록: 우리 probe는 1분 안에 돌았고, 같은 때 v21-H2 qprobe3(22:30 push)는 QUEUED였습니다. qprobe3는 12-13 00:1x `kernels status`에서 접근 불가(지워짐 추정)입니다. 22:4x에 막힌 것은 Kaggle 칸이 아니라 그 커널 하나였을 수 있습니다(추정).

## 파일
- `design.md`(eba1c9d), `nb_h8.py` · `probe_run.py` · `make_h8.py` · `kernel_p0/` · `req/p0.json` · `logs/make_h8.log`(872e7cb), `judge_h8.py` · `make_av734pf.py`(eb03174, 후자는 실행 안 함), `logs/judge_h8.log`, `qprobe1/`.
- 커널 출력 `out/v21/H8/kernel_out_p0/`(10 MB: 판별 scores npz · features · timing · probe json · summary.json · 커널 로그) — 판정 근거라 남김. `out/v21/H8/kernel_out_p0/judge_h8.json`.

## 삭제함
- 없음. 체크포인트 · 캐시를 만들지 않았습니다. 커널 안 `/kaggle/temp` 작업 폴더는 판마다 커널이 지웠습니다. scratchpad smoke(`h8smoke/`, 1 MB 안)만 서버 scratchpad에 있습니다.
