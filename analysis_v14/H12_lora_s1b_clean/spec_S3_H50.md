# S3 "v14 실험 H50" 스펙: v14-H12 VM 2 (C0 → H12r) 다시 돌리기 — Colab VM 2 → CPU 본 평가

너는 S3 "v14 실험 H50"이다. 상위는 S2 "실험 설계 v14-H50·H51"(dispatch **ctx_6a951bcadd03**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(게이트 뒤 OOF BA 0.6420 로컬, SK 0.6446, Public LB 0.610).
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H12_lora_s1b_clean/design_H50.md`(이번 추가, 판정 읽는 법)와 `design.md`(원래 설계, 특히 4장·6장·7장)** — 이대로 한다. 다르게 해야 하면 먼저 S2에 `ask`. 판정은 S2가 한다.
4. **원래 실행 기록: `analysis_v14/H12_lora_s1b_clean/result.md`, `spec_S3.md`, `colab/README.md`** — VM 1(H12)을 어떻게 돌렸는지(S4 요청 본문 `out/v14/H12/req/`, VM 끊김과 체크포인트 이어 하기, 환경 우회 PYTHONSAFEPATH=1, 평가 `run_h12.sh`)가 다 있다. **이번은 그 VM 2(CHAIN `C0,H12r`)다.** 같은 도구·같은 방식으로 한다.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 할 일

### 1단계: 준비 확인 (CPU, 가볍게)
- 실행 사본 `out/v14/H12/run/v14h12_C0.ipynb`, `v14h12_H12r.ipynb`가 `v14h12_H12.ipynb`와 tag·표본 파일·seed만 다른지 diff로 확인한다.
- `out/v14/H12/stage1b/C0_train.parquet` md5 `2c6309b05cc1a0e67b0ae209e75e4776`, `manifest.json`, H12r 시작 가중치 `out/v14/H12/H12/ntl_lora_v14h12_stage1b.pt`(읽기만) 있음.

### 2단계: Colab VM 2 (S1 승인됨, 약 6.5~7시간)
- **순서: H51(S3 "v14 실험 H51", 같은 S2)의 Colab 요청이 먼저다.** `out/orchestration/queue.md`에 v14 실험 H51 요청 줄이 생긴 뒤에 네 요청을 보낸다(백그라운드 `until grep -q 'v14 실험 H51' out/orchestration/queue.md; do sleep 60; done`). 2시간이 지나도 안 생기면 S2에 알린다.
- S4(`ctx_ea59e09f0ee3`)에 요청: 본문 `out/v14/H12/req/s4_request_vm2.md`(VM 1 요청 본문을 복사해 CHAIN `C0,H12r`로). 같은 줄을 `out/orchestration/requests.md`에 적는다.
  - 본문에 적는다: "**S1 순서: H51 → H50(이 요청) → H48 다음 VM.** `pgv4-*`는 건드리지 마세요." / `NTL_STOP_AT` = VM 시작 + 7.3시간 / H12r은 C0 뒤 남은 시간 ≥ 100분일 때만, 아니면 VM 3에서 H12r만 / VM이 사라지면 체크포인트로 새 VM에서 이어 함(VM 1과 같음).
- 큐 반영을 직접 확인한다(PROTOCOL 'S3의 큐 반영 확인' S4 절). 기다릴 때는 백그라운드 명령(파일 확인)을 쓴다. orca 메일 폴링은 하지 않는다.
- 학습 점검 T1~T8(설계 4.3절)을 로그에서 본다. 이번에 처음 재는 **T4**(Stage 1b 0% train 손실 C0 vs H12 1.1476, 차이 ≤ 0.002)와 **T7**(C0 fold 시작 해시가 군 안에서 같고 H12 `9466d46ee0b1`과 다름, H12r 시작 해시 = H12 Stage 1b 해시)를 꼭 적는다. 어긋나면 멈추고 S2에 알린다. T8(처음 200스텝 > 2.0초/스텝)이면 멈추고 알린다.
- 라이브러리 판(torch, transformers, scikit-learn)을 적고 H12(2.14.1+cu130 / 5.23.0 / 1.6.1)와 비교한다. 다르면 결과에 적는다.
- 회수 확인: `out/v14/H12/C0/`, `out/v14/H12/H12r/`의 OOF npz, fold 가중치, 곡선(C0), 로그, 끝 표시 `== H12 TRAIN DONE v14h12c0 ==`·`v14h12r`, Traceback 없음. 세션 해제를 S4 확인으로 받는다.

### 3단계: 본 평가 (CPU, expq, S2 확인 없이 바로)
- `bash analysis_v14/H12_lora_s1b_clean/run_h12.sh`(본 평가: V11·C0·H12·H12r + 참고 S43·S44)를 expq `cpu`로. 기존 `logs/h12_interim.log`, `logs/sim_h12_interim.log`, `out/v14/H12/*interim*`는 덮어쓰지 않는다(본 평가 로그·산출 이름이 다른지 먼저 확인하고, 같으면 기본 동작을 바꾸지 않는 선택 인자만 더한다).
- 재현 점검 R1~R5(설계 6.1절)와 **R6**(본 평가의 H12 − V11이 중간 평가와 같음: SK Δ +0.0022, G2 Δ̄ +0.003001, P7 최솟값 −0.0018, ≤ 1e-6).

### 4단계: 결과와 보고
- `analysis_v14/H12_lora_s1b_clean/result_H50.md`에 로그 숫자를 그대로 옮긴다: 실행 기록(VM 시각, 판, 시간), T1~T8, 판정 입력 표(design_H50.md 4장 C1~C6, 기각 규칙 입력, LB 1회 후보 조건 입력), 채울 값(C0 − V11, H12r − V11, D2~D5, H12 − C0 쌍 표·라벨 recall·G2 Δ̄, 부분 주장). **판정은 쓰지 않는다**(S2가 한다). 원래 `result.md`는 고치지 않는다.
- 끝에 삭제 후보와 크기(12-03 디스크 규칙: Stage 1b 체크포인트 `_ckpt.pt`, fold 가중치 등)를 적는다. 직접 지우지 않는다.
- 커밋: 자기 파일만(`result_H50.md`, 새 로그, 고친 평가 파일이 있으면 그것). `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`. S2 파일(`design*.md`, `spec_S3*.md`)은 고치지 않는다.
- `worker_done`(--outcome succeeded, 실패면 failed)으로 S2에 보고: 판정 입력 숫자(C1~C6), 남은 일. 숫자는 로그에서 그대로, 추측에는 "(추정)".
- 설계 9장(LB 후보 커널 준비)은 S2가 따로 요청할 때만 한다.

## 규칙
- 실행 큐: CPU 작업·1GB 넘는 작업은 expq(`tools/exp_queue/README.md`, `requester_dispatch` = 네 dispatch id). Colab은 S4 + requests.md. 서버에서 무거운 작업을 직접 돌리지 않는다.
- 기존 파일을 지우거나 통째로 덮어쓰지 않는다(`out/v14/H12/H12/`, `out/v9/`, 다른 가설 파일은 읽기만). 필요하면 S2에 `ask`.
- 5GB가 넘는 산출을 받기 전에 df로 남은 공간을 본다(이번은 약 0.4GB, 추정).
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 막히면 `send --type escalation`, 질문은 `ask`. 메일은 폴링하지 않는다(Orca가 깨운다).
- 보고는 한국어, 숫자에는 이름과 정의를 붙인다.
