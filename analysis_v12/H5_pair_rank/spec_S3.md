# S3 "v12 실험 H5" 스펙: 같은 프롬프트 짝 순위 손실로 DeBERTa Stage 2 다시 학습

너는 S3 "v12 실험 H5"이다. 상위는 S2 "실험 설계 v12-H5"(dispatch **ctx_a08df19e2493**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md`: 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(아래).
2. `out/orchestration/spec_v12.md` (v12 규칙).
3. **설계: `analysis_v12/H5_pair_rank/design.md`**: 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. 판정(6장)은 S2가 한다.
4. 참고 코드 (**import·복사만**, 고치지 않음):
   - `analysis_v11/H4_deb_stage1_ep2/` (`design.md`, `make_v11_H4.py`, `h4_eval.py`, `colab/`, `smoke_cpu.py`)
   - `analysis_v12/H2_gpt_head/` (`make_v12_H2.py`, `colab/`, `smoke_cpu.py`): H4 노트북에서 DeBERTa 셀을 고친 가장 최근 예, Colab 도구
   - `analysis_v12/H1_blend_w/h1lib.py`(import), `analysis_v12/H3_gbdt_meta/sim_h3.py`(복사), `analysis_v12/pair_table/pair_v10_v11.py`(`PAIRS`, `pair_stats` 복사)
   - `analysis_intra_org/experiment_plan.md` (쌍 손실 B, 규제 R1~R3, 구현 스케치)
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬 `h4_eval.log` H4 줄) / 0.6427(커널), 게이트 뒤 + Sinkhorn 0.6446, Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = v11 블렌드(n-gram v8 + LoRA v9 + DeBERTa H4 `out/v11/H4/ntl_deb_v11h4_oof.npz`, 0.6/0.2/0.2) + 회사 게이트.

## 할 일

### 1단계: CPU 준비 (GPU 승인 전에 끝냄)
1. `analysis_v12/H5_pair_rank/make_v12_H5.py`: `name_that_llm_v11_H4.ipynb`(읽기만, 시작 md5를 기록하고 확인) → **`name_that_llm_v12_H5.ipynb`** (학습 노트북, 저장소 루트). 설계 3장을 넣는다:
   - Stage 1 = H4 Stage 1b 가중치(`ntl_deb_v11h4_stage1.pt`)를 그대로 불러 씀(Stage 1b 학습 없음). fp16 저장분을 불러 시작(H4와 같은 반올림).
   - `deb_train_stage`에 짝 흐름(설계 3.3)과 손실 항(3.2: λ_t·L_pair, β·KL, λ 워밍업 20%)을 넣는다. `deb_pair_rank=False`일 때는 H4와 **같은 코드 경로**여야 한다(C0).
   - `deb_cv`를 설계 3.4 순서(fold마다 C0 → p_ref → H5, 그다음 전체)로 바꾸고, 단계별 이어 하기를 넣는다.
   - 곡선 파일에 CE·짝·KL 손실, 학습 짝 정확도를 따로 남긴다. 파일 이름은 설계 3.5 표 그대로.
   - n-gram, LoRA, 블렌드, 게이트, 중심화, Sinkhorn 셀은 건드리지 않는다. 머리말·4-2장에 v12-H5 변경을 짧게 적는다(존댓말).
2. 단위 점검(설계 5장 R4, R6): 짝 손실 함수와 짝 목록 생성(fold별 짝 수, 누수 0)을 CPU로 확인한다.
3. CPU 동작 점검(`smoke_cpu.py`처럼, H4 smoke venv `out/v11/H4/smoke/venv`와 작은 DeBERTa): fold 하나에서 C0 몇 스텝 → p_ref → H5 몇 스텝이 돌고, 이어 하기가 되고, 산출물 키·모양([2,699 × 18])이 맞는지. 1GB 넘거나 오래 걸리면 expq로 낸다.
4. `analysis_v12/H5_pair_rank/h5_eval.py`, `sim_h5.py`: 설계 4·5·7장. 재현 점검 R1~R3와 **selftest**(H5 = C0 = V11 OOF → Δ 정확히 0)를 expq `cpu`로 돌려 `logs/h5_eval_selftest.log`, `logs/sim_h5_selftest.log`에 남긴다. 판정 입력 줄(C1~C5 값과 참/거짓, 기각 규칙 값)을 따로 출력한다.
5. GPU 실행 사본을 두 갈래 다 준비해 둔다(S1이 어느 쪽을 쓸지 정함):
   - Colab: `analysis_v12/H5_pair_rank/colab/` (v12-H2 도구 복사, 세션 이름 `ntl-v12h5`, 서버 저장 위치 `out/v12/H5/`, 시작 가중치 `out/v11/H4/ntl_deb_v11h4_stage1.pt`를 VM `/content/data/deb-init/`에 올림, 읽기만).
   - Kaggle: `analysis_v12/H5_pair_rank/kernel_train/` (비공개 커널, T4, `"is_private": true`). Stage 1b 가중치용 비공개 데이터셋 폴더(예 `out/v12/H5/kaggle_stage1_ds/`, id `blkbeansoymilk/ntl-deb-v11h4-stage1`)는 만들어만 두고, 올리는 것은 S2가 Kaggle을 고른 뒤에 한다.
6. 1단계가 끝나면 S2에게 `send --to dispatch:ctx_a08df19e2493 --type status`로 짧게 알린다(selftest·smoke 로그 끝, 실행 사본 경로).

### 2단계: GPU 실행 (S2가 "GPU 승인: Colab" 또는 "GPU 승인: Kaggle"을 보낸 뒤에만)
- **S2에게서 승인 메시지를 받기 전에는 S4·expq에 GPU 요청을 내지 않는다.** (GPU 사용은 S1이 정하고 S2가 전달한다.)
- Colab: **S4 `ctx_ea59e09f0ee3`**에 PROTOCOL "S4 실행 요청 형식"(종류: colab)으로 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch` 요청한다. 본문은 `out/v12/H5/req/s4_request.md`에 둔다. **`out/orchestration/requests.md`에 한 줄 적는다**(시각, 요청자 이름·dispatch id, 제목, 실행물 경로). PROTOCOL "S3의 큐 반영 확인: S4" 절을 그대로 한다.
- Kaggle: 데이터셋을 비공개로 올린 뒤 expq `kaggle_kernel`(timeout_h 8)로 낸다. PROTOCOL "S3의 큐 반영 확인: expq" 1~4번을 한다.
- 기다릴 때는 백그라운드 명령을 쓰고, orca 메일 폴링은 하지 않는다. 모르는 Colab 세션(`pgv4-*`)은 절대 건드리지 않는다. 3시간 넘게 자리가 안 나면 S2에게 알린다.
- 예상: GPU 약 2.3시간(C0 약 38분 + p_ref 약 5분 + H5 약 75분 + 준비 약 20분), VRAM은 H4 Stage 2 수준(8.1GB). `NTL_STOP_AT` = VM 시작 + 7.3시간.
- 학습 로그에서 R5(C0 fold BA, 배치 수, 짝 수)를 확인하고, 어긋나면 S2에게 알린다.

### 3단계: 평가
- 산출물이 서버에 오면 `h5_eval.py`, `sim_h5.py`를 expq `cpu`로 돌려 `logs/h5_eval.log`, `logs/sim_h5.log`에 남긴다. 학습 로그·곡선은 `logs/`에 복사한다.
- 설계 7장의 표를 모두 출력하고, `analysis_v12/H5_pair_rank/result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 S2).

### 4단계 (S2가 "채택"을 알릴 때만): 설계 8장 후보 노트북·데이터셋 폴더·커널 폴더. 업로드·push·실행·제출은 하지 않는다.

## 실행 큐 규칙 (요약, 자세한 것은 PROTOCOL)
- **CPU 작업, Kaggle 커널, 1GB 넘는 작업은 expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식은 `tools/exp_queue/README.md`, `requester_dispatch`에 네 dispatch id). 작업 id를 기록하고 PROTOCOL "S3의 큐 반영 확인: expq" 1~4번을 한다.
- **Colab은 S4 `ctx_ea59e09f0ee3`** + requests.md 기록.
- Kaggle 대회 제출은 하지 않는다.

## 파일 규칙
- 내 파일: `analysis_v12/H5_pair_rank/` 아래(`design.md`, `spec_S3.md`는 S2 것이니 고치지 않음), `name_that_llm_v12_H5.ipynb`, 산출물 `out/v12/H5/`.
- `out/v11/`, `out/v10/`, 다른 가설 폴더의 파일은 **읽기만** 한다. 기존 파일 삭제·덮어쓰기가 필요하면 S2에게 `ask`.
- 커밋: 자기 파일만 `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `out/`은 커밋하지 않는다.
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 세션의 파일을 건드리지 않는다.

## 보고 (S2에게)
- 질문은 `ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded, 학습이 끝나지 못하면 failed): 한국어로 짧게, 판정 입력 표(C1~C5 값, 기각 규칙 값), 기전 점검(OOF 짝 정확도 V11/C0/H5), 8쌍 표 요약, 로그 경로. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다.
