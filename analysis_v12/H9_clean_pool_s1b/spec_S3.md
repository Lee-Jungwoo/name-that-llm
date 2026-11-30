# S3 "v12 실험 H9" 스펙: 정제한 풀 + 새 외부 데이터로 DeBERTa Stage 1b

너는 S3 "v12 실험 H9"이다. 상위는 S2 "실험 설계 v12-H9"(dispatch **ctx_3fb91c4e39d8**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md`: 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(아래).
2. `out/orchestration/spec_v12.md` (v12 규칙).
3. **설계: `analysis_v12/H9_clean_pool_s1b/design.md`**: 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. 판정(6장)은 S2가 한다.
4. 참고 (**import·복사만**, 고치지 않음):
   - `analysis_v11/H4_deb_stage1_ep2/` (`design.md`, `spec_S3.md`, `make_v11_H4.py`, `colab/`, `smoke_cpu.py`, `h4_eval.py`, `logs/colab_v11h4.log`, `logs/colab_chain.log`): **이번 학습은 H4와 같은 Stage 1b + Stage 2이고 풀 파일만 다르다.** H4 노트북 `name_that_llm_v11_H4.ipynb`, H4 Colab 도구를 바탕으로 한다.
   - `analysis_v12/H5_pair_rank/` (`h5_eval.py`, `sim_h5.py`, `result.md`): 평가 스크립트를 복사할 원본.
   - `analysis_v12/H1_blend_w/h1lib.py`(import), `analysis_v12/pair_table/pair_v10_v11.py`(`PAIRS`, `pair_stats` 복사).
   - `docs/10_aug_pairs_v12.md`, `analysis_v12/AUG_pairs/audit_v12_public_and_filters.py`(S5 필터·전이 AUC 계산).
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬 `h4_eval.log`) / 0.6427(커널), 게이트 뒤 + Sinkhorn 0.6446, Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = v11 블렌드(n-gram v8 + LoRA v9 + DeBERTa H4 `out/v11/H4/ntl_deb_v11h4_oof.npz`, 0.6/0.2/0.2) + 회사 게이트.

## 할 일

### 1단계: CPU 준비 (GPU 승인 전에 끝냄)
1. **풀 준비** `analysis_v12/H9_clean_pool_s1b/prep_pool_h9.py` (설계 2장): 11/18 풀 `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8` 확인)과 `data/aug_pairs/` 파일(읽기만)로 `out/v12/H9/ntl_pool_v12h9.parquet`와 `pool_manifest.json`을 만든다. 규칙 P0~P2, A1~A5, 누수 필터, 중복 확인, `prompt_group` 규칙은 설계 2.2절 그대로. **라벨별 행 수가 설계 2.3 표와 한 행이라도 다르면 멈추고 S2에 `ask`**(D1). 1GB 넘으면 expq `cpu`로 낸다(약 2GB 예상 → expq).
2. **데이터 점검 D3** (판정 안 함, 같은 expq 작업이나 따로): 목표 3쌍(gemini-3.7·3.8, glm-5.3·flash, gpt-5.5·kimi-k3)의 이진 TF-IDF+LR train 전이 AUC와 짝 정확도를 H4 풀(P0만) vs H9 풀로 잰다. S5 `audit_v12_public_and_filters.py`의 계산을 복사해 쓴다. 무거우면 expq.
3. **학습 노트북** `analysis_v12/H9_clean_pool_s1b/make_v12_H9.py`: `name_that_llm_v11_H4.ipynb`(읽기만, 시작 md5 기록·확인) → **`name_that_llm_v12_H9_train.ipynb`** (저장소 루트). 바꾸는 것:
   - Stage 1b 풀을 H9 풀 파일로 읽고 md5를 확인한다(설정 키 예 `deb_stage1_pool_file`, `deb_stage1_pool_md5`). 다른 분기·셀이 풀을 읽는지 확인하고, 읽으면 그 경로는 H4와 같게 둔다(DeBERTa Stage 1b 데이터만 바뀌어야 한다).
   - 파일 접두어 `ntl_deb_v12h9_`(곡선 `deb_curve_v12h9.csv`), H9r용 접두어 `ntl_deb_v12h9r_`(Stage 1b 건너뛰고 H9 Stage 1b 파일을 씀, fold 5개만, 전체 모델 안 만듦).
   - Stage 1b·Stage 2 설정, 시작 가중치(v10 Stage 1), 배치 seed 43, 이어 하기, 체크포인트는 H4 그대로. 머리말·4-2장에 v12-H9 변경을 짧게 적는다(존댓말).
4. **CPU 동작 점검** (H4 `smoke_cpu.py`처럼, venv `out/v11/H4/smoke/venv`와 작은 DeBERTa): H9 풀 파일의 작은 표본으로 Stage 1b 몇 스텝 → Stage 2 fold 하나 몇 스텝이 돌고, 풀 md5 확인·행 가중치·이어 하기·산출물 키와 모양([2,699 × 18])이 맞는지. H9r 실행 사본이 Stage 1b를 건너뛰는지. 1GB 넘거나 오래 걸리면 expq로 낸다.
5. **평가** `analysis_v12/H9_clean_pool_s1b/h9_eval.py`, `sim_h9.py`: 설계 4·5·7장. 군 V11 / C0h5(`out/v12/H5/ntl_deb_v12h5c0_oof.npz`, 읽기만) / H9 / H9r. 재현 점검 R1~R4와 **selftest**(H9 = H9r = V11 OOF → Δ(H9 − V11) 정확히 0)를 expq `cpu`로 돌려 `logs/h9_eval_selftest.log`, `logs/sim_h9_selftest.log`에 남긴다. 판정 입력 줄(C1~C7 값과 참/거짓, 기각 규칙 값)을 따로 출력한다.
6. **Colab 도구** `analysis_v12/H9_clean_pool_s1b/colab/`: H4 도구(`analysis_v11/H4_deb_stage1_ep2/colab/`)를 복사해 고친다. 세션 이름 `ntl-v12h9`, 서버 저장 위치 `out/v12/H9/`, 받을 파일 이름, VM에 올릴 입력(v10 Stage 1 가중치 `out/v10/ntl_deb_v10_stage1.pt` md5 `5bd3cb4c…`, **H9 풀 파일**), 실행 순서 H9 → (남은 VM 수명 ≥ 45분이면) H9r, `NTL_STOP_AT` = VM 시작 + 7.3시간. `out/v10/`, `out/v11/`에는 쓰지 않는다(고친 사본만 쓴다).
7. 1단계가 끝나면 S2에게 `send --to dispatch:ctx_3fb91c4e39d8 --type status`로 짧게 알린다(매니페스트 라벨별 행 수, D3 숫자, selftest·smoke 로그 끝, 실행 사본 경로).

### 2단계: GPU 실행 (S2가 "GPU 승인: Colab"을 보낸 뒤에만)
- **S2에게서 승인 메시지를 받기 전에는 S4에 GPU 요청을 내지 않는다.** (GPU 사용과 순서는 S1이 정하고 S2가 전달한다.)
- **S4 `ctx_ea59e09f0ee3`**에 PROTOCOL "S4 실행 요청 형식"(종류: colab)으로 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch` 요청한다. 본문은 `out/v12/H9/req/s4_request.md`에 둔다. **`out/orchestration/requests.md`에 한 줄 적는다**(시각, 요청자 이름·dispatch id, 제목, 실행물 경로). PROTOCOL "S3의 큐 반영 확인: S4" 절을 그대로 한다.
- 기다릴 때는 백그라운드 명령을 쓰고, orca 메일 폴링은 하지 않는다. 모르는 Colab 세션(`pgv4-*`)은 절대 건드리지 않는다. 3시간 넘게 자리가 안 나면 S2에게 알린다.
- 예상: GPU 약 6.4시간(준비 약 25분 + Stage 1b 약 4.8시간 + Stage 2 약 38분 + H9r 약 33분), VRAM은 H4 수준(8.1GB).
- **필수 점검(설계 5장 D4)**: 학습 로그에서 행 수 233,002, 가중치 최소 0.472 / 최대 3.618, 스텝 14,563, warmup 728, 배치 seed 43, fold 분할이 커널과 같음, **Stage 1b 0스텝 검증 손실 1.1683 ± 0.003, BA 0.5572 ± 0.003**. 어긋나면 S4에 멈추라고 하고 S2에 알린다. 30분마다 체크포인트가 `out/v12/H9/`로 받아지는지(fetch.log, md5) 본다.

### 3단계: 평가
- 산출물이 서버에 오면 `h9_eval.py`, `sim_h9.py`를 expq `cpu`로 돌려 `logs/h9_eval.log`, `logs/sim_h9.log`에 남긴다. 학습 로그·곡선은 `logs/`에 복사한다.
- 설계 7장의 표를 모두 출력하고, `analysis_v12/H9_clean_pool_s1b/result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 S2).

### 4단계 (S2가 "채택"을 알릴 때만): 설계 8장 후보 노트북 `name_that_llm_v12_H9.ipynb`·데이터셋 폴더·커널 폴더. 업로드·push·실행·제출은 하지 않는다.

## 실행 큐 규칙 (요약, 자세한 것은 PROTOCOL)
- **CPU 작업, Kaggle 커널, 1GB 넘는 작업은 expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식은 `tools/exp_queue/README.md`, `requester_dispatch`에 네 dispatch id). 작업 id를 기록하고 PROTOCOL "S3의 큐 반영 확인: expq" 1~4번을 한다.
- **Colab은 S4 `ctx_ea59e09f0ee3`** + requests.md 기록.
- Kaggle 대회 제출은 하지 않는다.

## 파일 규칙
- 내 파일: `analysis_v12/H9_clean_pool_s1b/` 아래(`design.md`, `spec_S3.md`는 S2 것이니 고치지 않음), `name_that_llm_v12_H9_train.ipynb`(채택 뒤 `name_that_llm_v12_H9.ipynb`), 산출물 `out/v12/H9/`.
- `data/`, `out/v10/`, `out/v11/`, `out/v12/H5/`, 다른 가설 폴더의 파일은 **읽기만** 한다. 기존 파일 삭제·덮어쓰기가 필요하면 S2에게 `ask`.
- 커밋: 자기 파일만 `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `out/`·`data/`는 커밋하지 않는다.
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 세션의 파일을 건드리지 않는다.

## 보고 (S2에게)
- 질문은 `ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded, 학습이 끝나지 못하면 failed): 한국어로 짧게, 필수 점검 결과(D1·D4), 판정 입력 표(C1~C7 값, 기각 규칙 값), 요약 표(V11 / C0h5 / H9 / H9r × M0·M2·SK), 목표 3쌍·fable-5·GLM 2쌍 표, 13개 라벨 recall 평균, D3, 로그 경로. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다.
