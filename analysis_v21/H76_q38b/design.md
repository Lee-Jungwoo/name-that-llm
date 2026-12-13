# v21-H76 design: q38r 탐침 P75 → anytime 가드 판 Av734q38b (결과 전)

- **R84**: (a) E × p(LB) = +0.004 × 0.45 ≈ **+0.0018** ≥ +0.001. (b) 검정력 줄은 해당 없습니다(대리 판정 카드가 아님). P75 PASS면 **곧바로 LB 판(Av734q38b)으로 빌드**하므로 R84 (b) 예외에 듭니다.
- **R75**: 실행 중인 판 Av734q38(H37, LB 0.734)에서 q38r 칸의 무게는 1.2입니다. 바뀐 행은 0으로 봅니다(H75 (a), 덮개 0). 이 카드는 "켜졌는데 0"인 원인을 고치는 카드입니다.
- **R73 grep**: hypotheses_v21에서 q38 줄을 LB에서 닫은 줄은 없습니다. H75 "q38 줄 닫지 않음"(`107d35b`), H69는 "덮개 50 % 길 없음"(속도)만 닫았고, H51은 위임 규칙 · 캡 256만 닫았습니다. run_rows 2×T4 탐침은 처음입니다.
- 2026-12-13 18:0x KST. T1 v21-H76(task_2bb81f860322, dispatch ctx_9684262b74ca). 상위 S1. 근거: `analysis_v21/H75_q38diag/result.md` 3.1 · 3.2.
- 비교 기준(R18): v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 바탕 판: Av734q38(`ntl-v21-h37-av734q38` v1, ipynb sha `d0724c3e7d34`, LB 0.734).
- 외부 가중치: 새것 없음. q38r__full.pt(siddhantrajhans, Apache-2.0, sha `ec82e95e…`)와 베이스 lightningv08 `qwen38-27b-nf4`(= greghavens/Qwen3.8-27B-bnb-4bit rev `26157380225e`, Apache-2.0)는 H37 그대로 씁니다. 바퀴는 A에 붙은 bitsandbytes 0.50.2 wheel(sha `55348a9a…`, H52 W)입니다.
- 승인: Kaggle GPU ≤ 1.5h(탐침 1 + 커밋 1), 서버 CPU ≤ 1h, 제출 0. push(커밋) · 제출은 S1(12-14 칸)이 합니다.

## 0. 결과 전에 새로 안 것(코드 읽기, GPU 0)
- **A 셀 9는 bitsandbytes를 설치하지 않을 가능성이 큽니다.** 셀 9는 `glob('/kaggle/input/**/bitsandbytes-*.whl')`로 찾은 wheel을 **모두 한 번에** `pip install --no-index --no-deps -q`(capture_output, check 없음)로 넘깁니다. A에는 같은 바이트의 wheel이 두 경로에 붙어 있습니다(`dhruvtibarewal/nlm-offline-wheels`, lightningv08 `qwen38-offline-linux`). H52 W(`analysis_v21/H52_clean/logs/wheel_sha.log`)에서 pip 26.3은 같은 바이트 두 경로를 `ResolutionImpossible`로 거절했고, 아무것도 설치하지 않았습니다.
- Kaggle 이미지에는 bitsandbytes가 없습니다(H37 t41 env FAIL "no bitsandbytes"). 판독기 `q38r_reader.py`의 `setup_transformers`는 이미지에 qwen3_5가 있으면 이미지 transformers를 쓰고, 바퀴는 깔지 않습니다. 그러면 `--rows` 길에서 NF4 4비트 로드가 bitsandbytes 없이 실패하고, 셀 29는 `Q38R SKIPPED`로 갑니다.
- t44(T4, PASS)는 wheel **하나**(`whl[-1]`)만 깔았습니다. 그래서 이 길을 보지 못했습니다.
- 그래서 H37 덮개 0의 원인 후보는 셋입니다: (i) 가드 건너뜀, (ii) bitsandbytes 없음(위), (iii) run_rows 2×T4 길의 다른 결함. (ii)는 추정이고, 이 탐침이 가릅니다.

## 1. 탐침 P75(Kaggle T4×2, 커널 `ntl-v21-h76-q38rp75`)
- 입력: 대회 · `blkbeansoymilk/ntl-v21-h37-q38r-ds`(판 그대로) · `lightningv08/ntl-olmo2-native24-final-inference-assets` · `dhruvtibarewal/nlm-offline-wheels`. A에서 `bitsandbytes-*.whl` glob에 걸리는 두 데이터셋을 그대로 붙입니다. ipynb `metadata.kaggle`은 덧붙임 2 꼴(accelerator nvidiaTeslaT4 · isGpuEnabled true · 인터넷 끔)이고, machine_shape NvidiaTeslaT4입니다.
- 행: `train.sample(32, random_state=1)`(t44 P 관문 행) + `train.drop(그 32).sample(982, random_state=2)` = 1,014행(H36 추정 숨은 test 4,053행의 25 %).
- **P75a(A 그대로)**: 셀 9의 바퀴 줄(모든 wheel 한 번에, capture_output)을 바이트 그대로 돌립니다. 그 뒤 셀 29와 같은 명령을 돌립니다: `[sys.executable, -u, <ds의 q38r_reader.py>, --rows, …, --out, …, --deadline-epoch, 시작 + 2,400 s, --eos, 248046]`. pip rc · stderr 끝, `import bitsandbytes` 성공 여부(별도 subprocess), 판독기 rc · 로그 끝을 기록합니다.
- **P75b(고친 길, a가 실패할 때만)**: 판독기 subprocess에만 bitsandbytes를 줍니다. 찾은 wheel 중 하나를 `pip install --no-index --no-deps --target /kaggle/temp/q38r_bnb`로 깔고, 판독기 env에 `PYTHONPATH=/kaggle/temp/q38r_bnb`를 붙입니다. 주 프로세스 환경은 A와 같게 둡니다(뒤 셀 V1 등에 영향 없음). 명령 · 행 · deadline(b 시작 + 2,400 s)은 a와 같습니다. 이 바퀴 코드는 Av734q38b 셀이 쓰는 것과 같은 문자열입니다(make가 한 곳에서 넣음).
  - a가 rc 0 ∧ scored 1,014면 b는 돌리지 않고, 아래 문턱은 a에 씁니다.
- 잼: 판독기 npz의 `rec`(load_s · score.s_per_row · scored · halvings · deadline_hit · stage path), `nvidia-smi --query-gpu=memory.used -lms 1000`을 백그라운드로 기록(GPU별 최대 MiB; torch 캐시를 포함하므로 torch 정점보다 엄격함), 32행 full 정확도(train 라벨), 1,014행 정확도(학습 안 행이라 참고만).
- **문턱(결과 전, H75 3.2 그대로)**:

| | 조건 | t44 참고값 |
|---|---|---|
| ① | rc 0 ∧ scored 1,014/1,014 | — |
| ② | load_s ≤ 600 | — |
| ③ | s/행(score_s / scored) ≤ 0.95 | 0.8712 |
| ④ | 32행 full 정확도 ≥ 0.90 | 0.9688 |
| ⑤ | GPU별 정점(nvidia-smi memory.used 최대) ≤ 14 GiB(14,336 MiB) | — |

- **판정(결과 전)**:
  - **H37 원인 진단(P75a)**: a 판독기가 bitsandbytes 관련 오류로 rc ≠ 0이면, H37 덮개 0의 원인은 **(ii) 바퀴**로 적습니다(가드 건너뜀과 함께 있었을 수 있음). a가 ①을 통과하면 (ii)는 아니고, (i) 가드 쪽 추정이 강해집니다. a가 다른 오류로 실패하면 (iii)으로 적고 그 오류를 옮깁니다.
  - **빌드 관문(a 또는 b 중 문턱을 적용한 쪽)**:
    - ①~⑤ 모두 PASS → Av734q38b를 잰 load_s · s/행으로 빌드합니다(2장).
    - ① 또는 ⑤ FAIL → 판독기 길이 깨진 것입니다. 원인이 코드에 있고 CPU로 고칠 수 있으면 한 번 고칩니다(R55: 코드 일치 탐침 고침만, 문턱은 그대로). 고친 판은 남은 GPU 승인(1.5h − 쓴 시간) 안에서 한 번 더 탐침합니다. 안 되면 **q38 줄 닫음**을 제안합니다.
    - ②·③만 FAIL → 빌드합니다. 가드 est에 실측값을 넣으므로 덮개만 줄어듭니다.
    - ④만 FAIL → 판독기 출력이 틀린 것입니다(LoRA · eos · 토크나이저). ①과 같이 다룹니다.
- 예상 GPU: a는 바퀴 실패면 스테이징까지 약 3 ~ 5분, b는 올리기 300 ~ 600 s + 1,014 × 0.87 s ≈ 0.35 ~ 0.45h입니다. 커널 상한은 판독기 deadline 2,400 s × 2 + 여유로 잡고, expq timeout 1.6h로 둡니다.

## 2. 빌드 Av734q38b(P75 PASS일 때, H75 3.1 ①)
- 바탕: `kernel_Av734q38`(sha `d0724c3e7d34`). 바꾸는 것:
  - **셀 29(q38r 셀)**:
    - (1) **anytime 가드**: 돎 ⇔ `경과 + 1.1·(LOAD_S + 200 × S_ROW)/3600 ≤ 6.975h`. LOAD_S · S_ROW는 P75 실측입니다(s/행은 실측 그대로, 올리기는 실측 × 1.2를 반올림해 보수로; 그 값을 build json에 적음). 판독기 deadline은 지금 그대로(6.975h − 120 s)이고, 짧은 글 먼저 끊기며, scored 행만 섞습니다. 덮개는 남은 시간이 정합니다.
    - (2) **바퀴 고침**: P75가 (ii)를 보이면 P75b 바퀴 코드를 넣습니다(판독기 env만). P75a가 ①을 통과했으면 넣지 않습니다.
    - (3) **기록**: `Q38R_PROOF` dict에 상태(used / skipped + 사유), 고른 행 수, scored 행 수, 무게, 바뀐 행 수, 경과 · est · 남은 시간, 판독기 load_s · s/행을 담습니다.
    - 나머지(25 % 고르기 · w 1.2 · R54 · 실패 시 A 그대로)는 바이트 그대로 둡니다.
  - **셀 40(감사 셀)**: variant-proof.json에 `q38r=Q38R_PROOF` 열쇠 하나를 더합니다. FAST_COMMIT이면 `"not run (FAST_COMMIT)"`입니다.
    - 주의: 채점 런의 `/kaggle/working` 산출은 우리가 받을 수 없을 수 있습니다. 커밋 산출에는 FAST_COMMIT 값만 남습니다. 이 기록은 받을 수 있는 경우에 대비한 것이고, 다음 LB 진단의 1차 근거로 쓰지는 않습니다.
- 점검(push 전, 모두 PASS):
  - 바탕 sha와 바뀐 셀 = 29 · 40만.
  - 셀 29를 CPU에서 가짜 판독기로 돌리는 다섯 길: 정상 · R54 · 시간 부족(남은 시간 < 200행 몫 → SKIPPED, A 그대로) · **경과가 지금 가드로는 건너뛰지만 anytime으로는 도는 칸(6.65h)** · 판독기 실패.
  - 가짜 판독기가 bitsandbytes import를 요구하는 길(바퀴 고침을 넣었으면 PYTHONPATH로 보임).
  - Q38R_PROOF가 셀 40의 json에 들어감.
  - 입력 49 그대로, `expq.validate` 0.
- 산출: make 스크립트 `make_h76.py` · 로그 · `build_h76.json`(ipynb sha) · `req/av734q38b.json`(FAST_COMMIT, T4×2, requester S1) · `req/submit_av734q38b.json`(`s1_decision: true`).
- **LB 문턱(결과 전, H37과 같은 꼴)**:
  - ≥ 0.736: 채택.
  - > 0.734(= 0.735): v22.
  - 0.733 ~ 0.734: 묶음.
  - ≤ 0.732: 닫음.
  - R83: ≤ 0.730(−2 × 잡음 0.004)이면 같은 방향인 A의 가정은 "q38r 낮은 확신 행 무게 1.2가 A의 V1 · 순위 단계와 겹친다"입니다(그때 w 0.6 판 하나만 생각).
- 장부(R43): V1 시작은 늘 6.975h 안이라 계획 덮개 ≥ 0.20입니다(H75 3.1 표). 장부는 P75 실측으로 다시 적습니다.

## 3. 실행 · 시간
- R80 CPU dry-run(1장 탐침 노트북): 가짜 /kaggle 나무에 진짜 ds 파일, lightningv08 샤드 일곱(희소 파일, 실제 크기 · 실제 index · 토크나이저 · config), 가짜 bitsandbytes wheel 두 벌(같은 바이트, 이 서버는 aarch64라 py3-none-any 이름)을 둡니다. 판독기는 `import bitsandbytes`를 요구하는 가짜를 씁니다(27B는 CPU에서 못 돎). 진짜 `q38r_reader.locate()`도 같은 나무에서 돌립니다. 기대 결과: a = 바퀴 실패 → b = 성공 → 1,014행 판정 json. 1코어 약 5분, 직접(1GB 아래 · 5분 안이면) 또는 expq.
- Kaggle GPU: 탐침 약 0.5h(상한 1.0h) + S1 커밋(FAST_COMMIT 약 2분). 합 ≤ 1.5h.
- 서버 CPU ≤ 1h(dry-run · make 점검).
- 삭제: 탐침 rows · 스테이징은 커널 안에서 지웁니다. 서버에는 dry-run scratch만 남고, 판정 뒤 지웁니다.
