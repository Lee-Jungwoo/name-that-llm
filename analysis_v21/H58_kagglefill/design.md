# v21-H58 design: Kaggle 칸 채우기 — H56 근거 굳히는 P0 (결과 전)

- T1 v21-H58(task_4496de1330c7, dispatch ctx_c8af8e11201d), 12-13 11:4x KST. 상위 S1(ctx_e33261833b1a). 스펙 `out/orchestration/spec_T1_v21_H58.md`.
- 기준(R18): **v21 = Av734p20**(`ntl-v20-h19-av734p20` v1, LB 0.734). 대리 바탕은 v21-H35 design 그대로: 주 판정 A_w(BA 0.6428), B안 합친 대리 = v21-H36 `out/v21/H36/p0_logits.npz`(base0 `iq3_A_at_0.243` · H36 단독 `int4_at_c`).
- 외부 가중치: v21-H35 design 7장과 같음 — `andy2709/kimi-k3-int3-t4`(Kimi K3 License, p0–p6 판 1 · p7 판 2), `siddhantrajhans/name-that-llm-pipeline-code`(Apache-2.0, 코드 sha256 3814c355… · d78539af… · 5f7d2da7…). 새 외부 자료 없음.

## 1. P0-a: Kimi 다른 584행 (`ntl-v21-h58-kimi2`)

- **가설 한 줄**: v21-H35 P0의 신호(F1 AUC 0.9419, A_w 위 Δ +0.0048 묶음, 합친 B Δ +0.0171 PASS)는 고른 584행에만 맞춘 것이 아니라, 안 읽은 후보 행을 더 읽어도 유지된다(특히 합친 대리의 `int4_at_c` 후보 중 H35가 못 읽은 행).
- **바꾸는 요소 하나**: 읽는 행만. 커널은 `analysis_v21/H35_kimi/nb_h35.py` 셀 그대로(같은 코드 sha · 같은 8 instance · 같은 prefix · 512토큰 · L69 풀링 · 가드 4,500 s · budget 4,200 s), 경로 `h35 → h58`과 끝 표시 `== H58 P0a DONE` / `H58 P0a FAIL`만 바꿈(`make_h58.py`).
- **행 고르기**(`make_h58.py`, H35 `ids.json` 584행과 겹침 0, 라벨은 커널로 안 감):

| 단 | 규칙 | 행 |
|---|---|---|
| T1 | `int4_at_c` top-3에 kimi, 안 읽음, 확신 차 작은 순 | 146 |
| T2 | `iq3_A_at_0.243`(base0) top-3에 kimi, 안 읽음 | 26 |
| T3 | A_w top-4에 kimi(4위 고리), 확신 차 작은 순 | 232 |
| T4 | 남은 train 행 무작위(RandomState(58)) | 180 |
| | 합 | **584** |

- 참고(라벨로 센 값, 커널에는 안 감): 이 584행 안의 진짜 kimi-k3는 **0행**입니다. train의 진짜 kimi 150행은 모두 H35가 이미 읽었습니다(후보 113 + 후보 밖 37). 그래서 이 판 **혼자서는 kimi AUC를 잴 수 없고**, 두 판을 합친 1,168행으로만 판정합니다. 이 판이 더하는 것은 (i) 합친 대리 후보의 안 읽은 행(H35 결과의 `cand_read` int4c · base0 빈칸)을 채워 "읽은 행만 덮음 → 보수적" 치우침을 없앰, (ii) 후보 행 음성(kimi 아님) 수를 늘려 거짓 양성 offset을 더 엄하게 잼, (iii) Kimi 한 패스 시간의 두 번째 실측입니다.
- **판정**(원 카드 v21-H35 design 6장 · 9.2장 문턱 그대로, 1,168행 합친 판 위; `judge_h58.py`가 두 커널 출력을 이어 붙여 `judge_h35.run`을 그대로 부름 — 결과 전 커밋):
  - 신호: PASS = F1 kimi AUC ≥ 0.90 ∧ nested 18-way Δ ≥ +0.005, FAIL = Δ ≤ 0 ∨ AUC < 0.80, 그 사이 묶음.
  - B안: PASS_B = 합친(int4_at_c + Kimi F1) Δ ≥ max(H36 단독 Δ, H35 단독 Δ) + 2 SD(합친 paired) ∧ 95 % 아래 > 0.
  - 장부 관문: 이 판 kimi_stage ≤ 2,400 s ∧ 읽은 행 ≥ 95 %(두 판 각각).
  - H56 근거로 읽는 법(판정 밖): 합친 B가 1,168행에서도 PASS면 H56 대리 Δ 근거 유지. FAIL이면 H35 584행 결과가 행 고르기에 기댄 것으로 보고 S1 · H56에 바로 알림.
- **예산**: Kaggle T4×2 커널 1개, H35 실측 kimi_stage 2,216.6 s + 준비 약 8분 → 약 **0.65h**(가드 4,500 s, 최대 약 1.4h). 서버 CPU: dry-run 1분 · 판정 약 3분. 제출 0.
- **R80 CPU dry-run**(`dryrun_h58.py`, `logs/r80_dryrun_kimi2.log`): 가짜 `/kaggle/input`(실제 train.csv, 실제 siddhant 코드 3파일 바이트 → 노트북 sha 고정과 맞음, 8 instance 디렉터리를 실제 `files.json`대로 · 실제 config · tiktoken.model · 94조각 빈 파일), tiktoken 대리(서버에 없음), kimi_stage 호출만 가짜로 돌림 → 94조각 · 8 root · locate · `Tok` 올림 · prefix · 584/584 행 · 끝 표시 `== H58 P0a DONE` · `judge_h35.read_kernel` 파싱(584 × 8, ids 순서 같음) → **DRYRUN OK**. GPU 계산 자체는 H35 커널이 이미 PASS(같은 코드 바이트).
- 요청서 `req/kimi2.json`(expq, timeout_h 3.5, 산출물 `out/v21/H58/kernel_out_kimi2/h58/`).

## 2. P0-b: INT4 GLM + Flash INT4 600행 — **이번에는 짓지 않음**

- 스펙 조건 "빌드가 30분 안에 안 되면 P0-a만"에 해당합니다. 이유: v21-H36 P0는 **서버 CPU P0**(공개 특징표 `pb_train_int4_d9.parquet`로 PB-115 머리를 맞춘 대리)였고 GPU 커널이 없습니다. GLM-5.3 INT4 층 스트림 판독기 + `rameshln/ntl-glm53-flash-int4-store`(3조각 184.4 GB) 판독기를 함께 도는 커널은 처음부터 지어야 하고(R76 머리 대조 · R80 dry-run 포함), 그 빌드는 v21-H56(ctx_e7f55469e569)의 V1 교체 셀과 같은 일입니다. 두 곳에서 따로 지으면 같은 코드가 두 벌 생깁니다.
- 기본값 제안(S1 결정): H56 빌드가 끝나면 그 V1 셀만 떼어 600행 시간 · 덮개 실측 커널로 쓰는 것을 P0-b로 함(H56 워커에 status로 알림).

## 3. 파일 · 삭제

- 코드: `make_h58.py`, `dryrun_h58.py`, `judge_h58.py`, `kernel_kimi2/`, `ids_kimi2.json`, `req/kimi2.json`. 로그 `logs/`. 커널 출력 `out/v21/H58/kernel_out_kimi2/`(남김).
- 삭제(판정 입력 뒤): dry-run 산출물(스크래치 디렉터리, 저장소 밖). 체크포인트 · 캐시 없음.

## 4. 덧붙임 1 (결과 전, 12-13 11:5x; push 11:43 뒤 커널 RUNNING 중)

- `judge_h58.py` selftest(`logs/selftest_judge.log`): 둘째 판을 "못 읽음"으로 두면 H35 판정 줄이 그대로 나옴(F1 Δ +0.0048 · AUC 0.9419 · 합친 B +0.0171) + 장부 관문 FAIL(584/1168) → **OK**.
- 읽는 법(기계적 사실, 문턱은 그대로): `judge_h35.run`의 주 팔(F1 · F2 · K · PH · PO · PP)은 후보 = **A_w top-3**이고 그 547행은 H35가 이미 다 읽었으므로 **A_w 위 신호 줄은 두 판을 합쳐도 바뀌지 않습니다**(새 행은 A_w 후보 밖). 이 판으로 바뀌는 숫자는 **합친 B · H35 단독(base0) · B1 · B2 · B3**(후보 = int4_at_c · base0 top-3; 읽은 후보가 int4c 513/659 → 659/659, base0 506/632 → 632/632 기대)와 **장부 관문(두 번째 kimi_stage 실측)** 입니다. 그래서 이 P0의 판정 = **1,168행 PASS_B(문턱 9.2 그대로) + 장부 관문**이고, A_w 신호 줄은 기록만 합니다. T3(A_w 4위 232행) · T4(무작위 180행)는 판정 팔에 안 들어가고 W 맞춤 · 다음 카드(후보 넓히기) 재료로 남깁니다.
