결론: **H37 Av734q38 덮개 0의 원인은 bitsandbytes 미설치로 확정했습니다.** A 셀 9는 같은 바이트 wheel 두 벌을 pip에 한 번에 넘깁니다. Kaggle에서도 pip가 `ResolutionImpossible`로 아무것도 깔지 않았고, 판독기는 `ImportError: Using bitsandbytes 4-bit quantization requires bitsandbytes`로 죽었습니다. 판독기 env에만 bnb를 주면(b 팔) ①~④가 모두 PASS입니다: 1,014/1,014 scored, load 151.6 s, 0.629 s/행, 32행 정확도 0.969.
- **⑤(nvidia-smi 정점 ≤ 14,336 MiB)는 두 번 FAIL입니다.** 정점은 14,885 · 14,849 MiB였습니다. R55로 한 번 고친 판(alloc conf)도 같은 값이었습니다. OOM 반감은 두 번 다 0이었습니다.
- 결과 전 규칙대로면 "q38 줄 닫음 제안"입니다. 다만 ⑤가 막으려던 실패(OOM)는 일어나지 않았고, 판독기가 실패해도 A 출력은 바이트 그대로입니다. 그래서 Av734q38b는 빌드해 두었습니다(push 0). **내느냐는 S1이 정합니다.**

# v21-H76 result: q38r 탐침 P75 → anytime 가드 판 Av734q38b

- 2026-12-13 18:0x ~ 19:3x KST. T1 v21-H76(task_2bb81f860322, dispatch ctx_9684262b74ca).
- design **`783faa2`**(결과 전). 탐침 커널 · R80 dry-run `b005791`. make_h76 smoke `b0917a8`. P75b 결과 + R55 고침 `5e913b7`.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 바탕 Av734q38(ipynb sha `d0724c3e7d34`, LB 0.734).
- 쓴 것:
  - Kaggle GPU 약 0.53h: P75b 934 s, P75d 988 s. QUEUED에서 지운 q38rp75 · q38rp75c는 0입니다.
  - 서버 CPU 약 5분: dry-run · make.
  - 제출 0, A판 push 0.
- 슬러그: q38rp75(QUEUED 10분 → R45로 지움) → **q38rp75b v1**(2세션 한도로 한 번 push 실패, S1이 H72를 지운 뒤 RUNNING). R55 다시 탐침은 q38rp75c(QUEUED 16분, 우리 커널 RUNNING → R45로 지움) → **q38rp75d v1**(P75c 바이트 그대로).

## 1. R80 CPU dry-run(`logs/dryrun_p75.log`, PASS)
- 가짜 /kaggle 나무를 썼습니다: 진짜 q38r-ds 파일과 lightningv08 샤드 일곱(희소, 실제 크기), 가짜 bnb wheel 두 벌(같은 바이트)입니다. 판독기는 진짜 `locate()`를 부른 뒤 `import bitsandbytes`를 요구하는 가짜를 썼습니다.
- 두 벌일 때: a 팔은 pip가 깔지 못해 판독기가 실패했습니다. b 팔은 `/kaggle/temp/q38r_bnb`에서 import에 성공했고 1,014행을 냈습니다. 주 프로세스는 여전히 bnb가 없었습니다.
- 한 벌일 때: a 팔이 통과했고 b 팔은 돌지 않았습니다.

## 2. P75 결과(`logs/p75b/report.json`, `logs/p75d/report.json`)
### 2.1 a 팔(A 환경 그대로, P75b)
- wheel 2개: `/kaggle/input/nlm-offline-wheels/…` 와 `…/qwen38-offline-linux/…`, 둘 다 bitsandbytes-0.50.2.
- 셀 9 줄 뒤 `import bitsandbytes`는 rc 1(`ModuleNotFoundError`)이었습니다. pip `--dry-run`은 rc 1이었고 메시지는 `Cannot install bitsandbytes 0.50.2 (from …nlm-offline-wheels…) and bitsandbytes 0.50.2 (from …qwen38-offline-linux…)`였습니다.
- 판독기는 rc 1, wall 117.3 s였습니다. `transformers/quantizers/quantizer_bnb_4bit.py validate_environment` → `ImportError: Using bitsandbytes 4-bit quantization requires bitsandbytes: pip install -U bitsandbytes>=0.46.1`. 스테이징(복사)은 끝난 뒤였습니다.
- **판정(design 1장 진단)**: H37 덮개 0의 원인은 **(ii) 바퀴**입니다. H37 채점 런에서는 S10 끝 시각과 상관없이 q38r이 돌 수 없었습니다(채점 노드가 같은 이미지라는 전제, 추정). 가드 여유 3.8분(H75)은 두 번째 위험이었습니다.

### 2.2 b 팔(판독기 env에만 bnb `--target`) — 문턱 ①~⑤(결과 전 고정)

| | 조건 | P75b(고침 전) | P75d(R55: + `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8`) |
|---|---|---|---|
| ① | rc 0 ∧ scored 1,014 | **PASS**(rc 0, 1,014/1,014, nonfinite 0) | **PASS**(같음) |
| ② | load_s ≤ 600 | **PASS** 151.6 s(스테이징 copy 68.9 s) | **PASS** 170.4 s(copy 80.6 s) |
| ③ | s/행 ≤ 0.95 | **PASS** 0.629(score 637.5 s) | **PASS** 0.738(score 748.6 s) |
| ④ | 32행 정확도 ≥ 0.90 | **PASS** 0.96875(t44 0.9688과 같음) | **PASS** 0.96875 |
| ⑤ | GPU별 nvidia-smi 정점 ≤ 14,336 MiB | **FAIL** 14,885 / 14,849 | **FAIL** 14,885 / 14,849 |

- 공통 값:
  - transformers 5.20.2(이미지), torch 2.11.0+cu130, 올린 뒤 할당 7.86 / 6.22 GiB.
  - 평균 토큰 147.6.
  - OOM 반감 0, deadline 안 닿음.
  - 1,014행 정확도 0.973(학습 안 행이라 참고).
- 정점은 짧은 글부터 도는 순서에서 뒤쪽 긴 행 구간에 닿습니다. 20분할 최대: GPU0 8,173 → 14,885. 고친 판에서도 MiB 단위까지 같은 값입니다. 그래서 캐시가 아니라 bs 16 × 384토큰의 실제 활성 메모리로 봅니다(추정).
- **결과 전 규칙**: "① 또는 ⑤ FAIL → 한 번 고침(R55) → 안 되면 q38 줄 닫음 제안". 고침 한 번은 효과가 없었으므로 규칙상 판정 입력은 **⑤ FAIL → q38 줄 닫음 제안**입니다.
- **판정 밖 사실(S1 판단용, 문턱은 바꾸지 않음)**:
  - (1) ⑤의 뜻은 "채점 때 OOM 위험"입니다. 두 런 모두 OOM이 없었고, 글은 384토큰에서 잘리므로 test에서도 정점은 같은 꼴입니다(추정). 판독기는 OOM이면 bs를 반으로 줄여 이어 갑니다.
  - (2) 어떤 실패도 셀 29에서 `Q38R SKIPPED`가 되고 A 출력은 바이트 그대로입니다. 위험은 제출 한 칸입니다.
  - (3) 고친 판(alloc conf)은 정점을 못 낮췄고 느렸습니다(노드 차이도 섞임). 빌드에는 넣지 않았습니다.

## 3. Av734q38b 빌드(`kernel_Av734q38b`, `logs/make_h76.log`, `build_h76.json`) — push · 제출은 S1
- 바탕 Av734q38(sha `d0724c3e7d34`). 바꾼 셀은 **29 · 40뿐**이고 입력은 49 그대로입니다. ipynb sha **`368917966b03`**.
- 셀 29:
  - ① anytime 가드: 200행이 들어가면 돎. `Q38R_LOAD_S` 204.5(= P75d 170.4 × 1.2), `Q38R_S_ROW` 0.7382(두 런 중 큰 값). → **S10 끝 ≤ 6.867h면 돎**(옛 가드 6.596h). 판독기 deadline(6.975h − 120 s), 짧은 글 먼저, scored 행만 섞기는 그대로입니다.
  - ② **판독기 env bnb**: P75b가 실제로 돌린 바이트(`q38b_common.BNB_SNIPPET_P75B`)를 넣었습니다. 주 프로세스 환경은 A 그대로입니다.
  - ③ `Q38R_PROOF`: status, rows_selected · rows_scored, weight, changed, 경과 · est, reader_rc · load_s · score를 담습니다.
- 셀 40: variant-proof.json에 `q38r` 열쇠(채점 런 = Q38R_PROOF, FAST_COMMIT = "not run (FAST_COMMIT)").
  - 주의: 채점 런의 /kaggle/working은 보통 받을 수 없습니다. 이 기록은 받을 수 있을 때만 쓰입니다.
- CPU 점검 PASS(가짜 판독기, 가짜 wheel 두 벌):
  - 정상: 1,014행만 바뀜, proof used.
  - bnb 고침: 가짜 판독기가 import에 성공.
  - R54: w 0.6.
  - anytime: 경과 6.776h(옛 가드면 건너뜀)에서 400행 부분 덮개를 씀.
  - 시간 부족: 6.890h에서 SKIPPED, A 그대로.
  - 판독기 실패: SKIPPED, A 그대로.
  - 셀 40 json, 입력 49, wheel 입력 둘 다 붙음, expq.validate 0.
- 요청서:
  - `req/av734q38b.json`: FAST_COMMIT, T4×2, requester S1, done_marker `rows: [245586] (v20 = 245,586)`.
  - `req/submit_av734q38b.json`: `s1_decision: true`, kernel_version 1.
- **장부(R43, 실측 두 속도, 숨은 test 4,053행 → 1,014행)**:

| S10 끝 | (151.6 s, 0.629) 덮개 | (170.4 s, 0.738) 덮개 | 옛 가드 |
|---|---|---|---|
| 6.533h(nominal) | 1.00 | 1.00 | 돎(바퀴 없어 실패) |
| 6.596h | 1.00 | 1.00 | 돎(바퀴 없어 실패) |
| 6.65h | 1.00 | 1.00 | 건너뜀 |
| 6.70h | 1.00 | 0.93 | 건너뜀 |
| 6.75h | 0.84 | 0.69 | 건너뜀 |
| 6.80h | 0.56 | 0.45 | 건너뜀 |
| 6.85h | 0.28 | 0.21 | 건너뜀 |

  V1은 늘 6.975h 안에 시작하므로 V1 계획 덮개는 ≥ 0.20입니다(H75 3.1).
- 기대(추정, H75 그대로): B0 대리 순 +0.008 ~ +0.025, 카드 할인을 적용한 LB **+0.002 ~ +0.006**입니다. H37은 q38r이 한 번도 돌지 않았으므로, 이 판이 **q38r이 실제로 섞인 첫 LB**가 됩니다.
- LB 문턱(결과 전, design 2장):
  - ≥ 0.736: 채택.
  - 0.735: v22.
  - 0.733 ~ 0.734: 묶음.
  - ≤ 0.732: 닫음.
  - R83: ≤ 0.730이면 w 0.6 판 하나만 생각합니다.
- 주의(Kaggle 노드): 커밋 노드와 채점 노드 모두 T4×2여야 합니다. 판독기 device_map이 GPU 0 · 1을 씁니다. 1장이면 실패 → SKIPPED → A 그대로입니다.

## 4. R1f-02 일곱 줄 점검표(763826) 대조 — q38r 셀(Av734q38b)

| 줄 | q38r 셀 | 위험 |
|---|---|---|
| GPU 수 assert | assert 없음. 2×T4 device_map. 1장이면 load 실패 → SKIPPED(A 그대로) | 낮음(덮개 0으로 돌아갈 뿐) |
| 전체 입력 glob · 1분 CPU 커밋 | 셀 3 commit check가 FAST_COMMIT에서 `locate()` · full sha · 샤드 일곱 크기를 증명(H37 커밋 로그) | 없음 |
| Model 마운트 경로 두 꼴 | q38r은 Dataset만 씀. `/kaggle/input/**` glob이라 `/kaggle/input/<slug>`(P75b)와 `/kaggle/input/datasets/<owner>/<slug>`(P75d, t44) 두 꼴을 모두 잡음 — 실측 | 없음 |
| /tmp 복사 | 판독기 stage_base가 `/kaggle/tmp`로 복사(실측 68.9 ~ 80.6 s), 자리 없으면 symlink | 없음(R1f-04 이미 적용) |
| `/kaggle/input` 하드코딩 whl | **바로 이 줄이 H37 원인**: 셀 9 glob → wheel 두 벌 → pip 거절. **Av734q38b에서 판독기 env 설치로 고침**(P75b 실측) | 고침 |
| 빈 mirror | q38r-ds 판 고정 없이 최신. commit check가 full sha를 assert | 낮음 |
| pull 판 ≠ 점수 판 | 제출 요청서 kernel_version 1 = 이 빌드 첫 push. S1이 커밋 COMPLETE 판으로 제출 | 낮음(S1 확인) |

- 결과 전 문턱("q38r 경로에 해당하는 위험이 1개 이상이면 그 줄을 고친 판만 다음 칸에")에서, 해당 줄(whl)은 고친 판이 Av734q38b입니다.
- 같은 줄이 **다른 A 계열 판의 늦은 단계에도 있는지**(bnb를 쓰는 다른 셀)는 이 카드 밖입니다. H52 W는 "주 프로세스에 bnb 사용처 없음, GSQ는 자기 --target"이라고 적었습니다.

## 판정 입력
`판정 입력: v21-H76 | H37 덮개 0 원인 = bitsandbytes 미설치 확정(P75a: A 셀 9 wheel 두 벌 → pip ResolutionImpossible → 판독기 ImportError, Kaggle 실측) | P75 b(판독기 env bnb) ①~④ PASS(1,014/1,014 · load 151.6/170.4 s · 0.629/0.738 s/행 · acc32 0.969) · ⑤ FAIL ×2(nvidia-smi 14,885/14,849 MiB > 14,336, OOM 0, R55 alloc conf 고침 효과 0) → 결과 전 규칙상 'q38 줄 닫음 제안' | 단 ⑤ 위험(OOM)은 미발생 · 실패 시 A 그대로 → Av734q38b 빌드 PASS(sha 368917966b03, anytime 가드 S10 끝 ≤ 6.867h, 덮개 6.65h까지 100 %, 추정 LB +0.002~+0.006) push · 제출 S1 재량 | design 783faa2`

## 삭제함
- scratchpad `h76dry`(dry-run 가짜 나무 · venv 둘, 73 MB) — 지움.
- 남김:
  - `out/v21/H76/dl_p75b` · `dl_p75d` · `kernel_out_p75b`(커널 출력, 각 ~0.2 MB).
  - `logs/p75b` · `logs/p75d`(report · 판독기 로그 · smi.csv).
- 체크포인트 · 캐시는 만들지 않았습니다. Kaggle에서 QUEUED였던 `q38rp75` · `q38rp75c` 커널은 지웠습니다(R45).
