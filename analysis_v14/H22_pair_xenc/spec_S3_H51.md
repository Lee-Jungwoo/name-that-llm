# S3 "v14 실험 H51" 스펙: v14-H22s (교차 인코더 seed 142 다시 돌리기, 두 시드 평균) — Colab 1회 → CPU 평가

너는 S3 "v14 실험 H51"이다. 상위는 S2 "실험 설계 v14-H50·H51"(dispatch **ctx_6a951bcadd03**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(게이트 뒤 OOF BA 0.6420 로컬, SK 0.6446, Public LB 0.610).
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H22_pair_xenc/design_H51.md`(이번 추가, 군·판정)와 `design.md`(원래 설계)** — 이대로 한다. 다르게 해야 하면 먼저 S2에 `ask`. 판정은 S2가 한다.
4. **원래 실행 기록: `analysis_v14/H22_pair_xenc/result.md`, `spec_S3.md`** — seed 42를 어떻게 돌렸는지(S4 요청 본문 `out/v14/H22/req/s4_request_s42.md`, Colab 도구 `colab/`, 환경 우회, 회수, 평가 순서)가 다 있다. **이번은 그 4단계(H22s)다.** 같은 방식으로 한다.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 할 일

### 1단계: Colab (S1 승인됨, T4 최대 4시간)
- 실행 사본 `out/v14/H22/run/s142.ipynb`(MODE=s142)가 준비돼 있다. `s42.ipynb`와 seed만 다른지 diff로 확인한다.
- S4(`ctx_ea59e09f0ee3`)에 Colab 요청을 보낸다. 본문은 `out/v14/H22/req/s4_request_s42.md`를 복사해 MODE·seed·세션 이름·산출 경로만 바꾼 `out/v14/H22/req/s4_request_s142.md`. 같은 줄을 `out/orchestration/requests.md`에 적는다.
  - 본문에 순서를 적는다: "**S1 순서: H51(이 요청) → H50(v14-H12 VM 2) → H48 다음 VM.** H48 P0가 지금 VM을 쓰고 있으면 그 VM이 끝난 뒤 이 요청을 먼저 받아 주세요. `pgv4-*`는 건드리지 마세요."
  - s42 때 S4가 한 환경 우회(PYTHONSAFEPATH=1, 실행된 노트북 gzip 전송)를 본문에 적어 둔다.
- 큐 반영을 직접 확인한다(PROTOCOL 'S3의 큐 반영 확인' S4 절). 15분 안에 queue.md에 없으면 다시 보내고 requests.md에 "재전송" 한 줄. 기다릴 때는 백그라운드 명령(파일 확인)을 쓴다. orca 메일 폴링은 하지 않는다.
- 학습 점검 T1~T7(설계 3.4절)과 시간 점검을 로그에서 확인한다. 어긋나면 멈추고 S2에 알린다. 라이브러리 판(torch, transformers, scikit-learn)을 적고 s42(2.14.1+cu130 / 5.23.0 / 1.6.1)와 비교한다.
- 회수 확인: `out/v14/H22/s142/xenc_scores_s142.parquet`(14,344행), `val_scores_s142.parquet`(1,223행), `curve_s142.csv`, `times_s142.json`, 가중치 `out/v14/H22/weights/xenc_seed142.pt`(약 0.87GB), 끝 표시 "== H22 TRAIN DONE ==", Traceback 없음. 세션 해제를 S4 확인으로 받는다.

### 2단계: 평가 (CPU, expq, S2 확인 없이 바로)
- `design_H51.md` 5장대로 두 번 돌린다(avg 실행, s42 + s142 실행). s_avg 표를 만드는 작은 스크립트(`analysis_v14/H22_pair_xenc/h51_avg.py`)와 실행 스크립트(`run_h51.sh`)를 새로 만든다. 기존 `h22_eval.py`·`sim_h22.py`에는 **기본 동작을 바꾸지 않는 선택 인자**(JSON·CSV 출력 경로 등)만 더할 수 있다. 기존 산출(`out/v14/H22/h22_eval.json`, `sim_runs.csv`, `logs/h22_eval.log`, `logs/sim_h22.log`)은 덮어쓰지 않는다. 새 산출은 `out/v14/H22/h51/`, 로그는 `logs/*_h51_*.log`.
- 재현 점검: R1~R6 두 실행 모두, R7(s42 + s142 실행의 H22 칸 SK 0.6498, G2 Δ̄ −0.000302가 `result.md`와 같음).
- 참고(판정 무관)도 적는다: s142 P0 값(`p0_eval.py`를 s142 표로, 출력은 새 경로), 두 파일 s_s1h 최대 차이, 쌍별 z 단독 X ∩ S 정확도(seed 42 / 142 / 평균), 진짜 짝 598개 정확도.

### 3단계: 결과와 보고
- `analysis_v14/H22_pair_xenc/result_H51.md`에 로그 숫자를 그대로 옮긴다: 실행 기록(VM 시각, 판, 시간, GPU 메모리), T1~T7, 곡선, 판정 입력 표(design_H51.md 4장 C1~C6, 기각 규칙 입력), H22s 단독 값, H22 − H22s, 시나리오별 G2 Δ(H22avg, H22s), 재현 점검. **판정은 쓰지 않는다**(S2가 한다). 원래 `result.md`는 고치지 않는다.
- 끝에 삭제 후보와 크기(12-03 디스크 규칙: `xenc_seed142.pt` 등)를 적는다. 직접 지우지 않는다.
- 커밋: 자기 파일만(`result_H51.md`, `h51_avg.py`, `run_h51.sh`, 고친 평가 파일이 있으면 그것, `logs/*h51*`). `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`. S2 파일(`design*.md`, `spec_S3*.md`)은 고치지 않는다.
- `worker_done`(--outcome succeeded, 실패면 failed)으로 S2에 보고: 판정 입력 숫자(C1~C6), 남은 일. 숫자는 로그에서 그대로, 추측에는 "(추정)".

## 규칙
- 실행 큐: CPU 작업·1GB 넘는 작업은 expq(`tools/exp_queue/README.md`, `requester_dispatch` = 네 dispatch id). Colab은 S4 + requests.md. 서버에서 무거운 작업을 직접 돌리지 않는다.
- 기존 파일을 지우거나 통째로 덮어쓰지 않는다(`out/v14/H22/s42/`, `out/v11/H4/`, 다른 가설 파일은 읽기만). 필요하면 S2에 `ask`.
- 5GB가 넘는 산출을 받기 전에 df로 남은 공간을 본다(이번은 약 1GB).
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 막히면 `send --type escalation`, 질문은 `ask`. 메일은 폴링하지 않는다(Orca가 깨운다).
- 보고는 한국어, 숫자에는 이름과 정의를 붙인다.
