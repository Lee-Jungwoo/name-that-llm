# S3 "v14 실험 H8" 스펙: DeBERTa Stage 1b 임베딩 kNN 검색 분기 (P0 Colab 임베딩 → CPU kNN → CPU 평가)

너는 S3 "v14 실험 H8"이다. 상위는 S2 "실험 설계 v14-H8"(dispatch **ctx_50d46cd0953e**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`, S4는 본문 '요청자' 줄)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "S4 실행 요청 형식", "S4 메시지 유실 대비", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v11이 아니라 v14다: `analysis_v14/H8_deb_knn/`, 노트북 `name_that_llm_v14_H8.ipynb`, 실험 기록 이름 "실험 14-H8".
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H8_deb_knn/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. P0 판단(3.5절)과 판정(6장)은 S2가 한다.
4. **바로 앞 실험 v14-H4(ModernBERT)가 같은 틀로 P0까지 돌았다.** 이것을 가장 먼저 참고한다(import·복사만, 고치지 않음):
   - `analysis_v14/H4_modernbert/`: `make_v14_H4.py`(노트북 생성기), `colab/`(Colab 도구 일체: `make_deb_run.py`, `vm_launch.py`, `vm_setup.py`, `vm_daemon.py`, `vm_chain.py`, `fetcher.sh` 등), `smoke_cpu.py`, `p0_eval.py`, `h4_eval.py`, `sim_h4.py`, `run_h4.sh`, `result.md`(P0 실행 기록·시간), `logs/`.
   - v11-H4 Colab 도구는 서버의 가중치 파일(`out/v10/ntl_deb_v10_stage1.pt`)을 VM에 올려 시작점으로 썼다(`analysis_v11/H4_deb_stage1_ep2/colab/`). 이번에도 **`out/v11/H4/ntl_deb_v11h4_stage1.pt`(읽기만)를 VM에 올리는 방식**을 그 도구에서 가져온다.
   - 원본 노트북: `name_that_llm_v11_H4.ipynb`(데이터 셀, DeBERTa 셀 21: `DebertaClassifier`, `build_deberta`, `deb_tokenize`, `deb_collate`, `deb_stage1_pool`, `load_deb`, `deb_predict`; 셀 18: `make_batches`).
   - 평가 공통: `analysis_v12/H1_blend_w/h1lib.py`(`Blend` import), `analysis_v12/pair_table/pair_v10_v11.py`(import하면 실행되므로 복사).
   - torch·transformers가 든 CPU 파이썬: `out/v11/H4/smoke/venv/bin/python`. 저장소 `.venv`에는 transformers가 없다. 작은 무작위 DeBERTa: `out/v11/H4/smoke/tiny_base/`.
   - S2 기준 계산: `analysis_v14/H8_deb_knn/s2_p0_ref.py`, `logs/s2_p0_ref.log`.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 핵심 (설계 1장 요약)
- v11-H4 fold 가중치는 없다. **임베딩 모델은 `out/v11/H4/ntl_deb_v11h4_stage1.pt`(Stage 1b, 풀만 학습, md5 `7e8c71a25a23d3d0ec04957bab563d6c`)로 고정**이다. train을 본 적이 없어 누수가 없고, kNN 로짓은 fold와 무관하게 한 번만 계산한다.
- 학습은 없다. GPU는 **순전파 한 번**(풀 230,950행 + train 2,699행의 평균 풀링 임베딩과 머리 로짓)뿐이다.
- kNN: 풀 평균 빼고 L2 정규화, 코사인 정확 검색, k 50, τ 0.05, 라벨 균형, p = 0.99·q/Σq + 0.01/18, 로짓 log p. 색인은 풀만(train 넣지 않음).

## 할 일

### 1단계: CPU 준비 (지금 바로)
1. **`make_v14_H8.py`** → `name_that_llm_v14_H8.ipynb`(저장소 루트). `name_that_llm_v11_H4.ipynb`(읽기만, 시작 md5 확인)의 데이터 셀·DeBERTa 셀을 가져오고 학습(LoRA·n-gram·DeBERTa Stage 1/2)은 모두 끈다. 설계 3.2절대로:
   - `deb_pool_mode="full"`, `deb_drop_train_prompt_ids=True`로 `deb_stage1_pool()` → 색인 풀(E2: 230,950행, 18라벨).
   - `build_deberta(ntl_deb_base)` + `load_deb(ntl_deb_v11h4_stage1.pt)`(E1 md5·cfg 출력), eval, no_grad, fp16 autocast.
   - 순전파 함수: 길이 정렬 배치로 `z`(평균 풀링 벡터)와 `head(z)`를 함께 돌려준다(`deb_predict`와 로짓이 같아야 함). 배치 크기는 VRAM에 맞춰 64 안팎.
   - 풀은 20,000행 조각 저장·이어 하기, 끝나면 `out/v14/H8/emb/`의 `pool_emb.npy`(fp16), `pool_logits.npy`(fp16), `pool_meta.npz`(`y`, `row`, `prompt_group`, `text_md5`), `train_emb.npy`, `train_logits.npy`, `train_ids.npy`, `emb_times.json`.
   - 점검 E1~E6 출력(E3: train 머리 BA 0.5706 ±0.003, E5: 앞 64행 배치 크기 8로 재계산 차이 < 0.02).
   - 시간 멈춤(설계 3.4절): 풀 처음 10,000행으로 잰 행/초로 예상 풀 시간 > 2.3시간이면 조각 저장 후 멈춤. `NTL_STOP_AT` = VM 시작 + 2.8시간.
   - 끝 표시 `== H8 EMB DONE ==`, 실패 표시 `== H8 FAIL ==`. 끝에 원본과의 코드 셀 줄 단위 diff를 출력한다. 머리말·설명은 존댓말로 짧게.
2. 실행 사본 `out/v14/H8/run/emb.ipynb`와 Colab 도구 `analysis_v14/H8_deb_knn/colab/`(H4_modernbert 것을 복사해 이름·저장 위치 `out/v14/H8/`·세션 이름(예 `ntl-v14h8`)만 바꾸고, Stage 1b 가중치 올리기는 v11-H4 도구 방식). 받아 올 것: `out/v14/H8/emb/` 전부와 로그.
3. **`smoke_cpu.py`**(expq `cpu`, `out/v11/H4/smoke/venv/bin/python`):
   - (가) 작은 무작위 DeBERTa(`tiny_base`)로 풀 200행 + train 50행 임베딩 → 조각 저장·이어 하기·산출 파일 형식이 맞는지.
   - (나) **E7 교차 점검용 값**: 진짜 `ntl_deb_v11h4_stage1.pt`를 CPU fp32로 읽어 train 앞 32행의 머리 로짓을 `out/v14/H8/smoke/train32_cpu_logits.npy`로 저장(메모리 약 4GB, 2코어 정도).
4. **`knn.py`**(CPU, `.venv/bin/python`): 설계 1.2절 정의 그대로. 입력 `out/v14/H8/emb/`, 출력 `out/v14/H8/knn/ntl_knn_v14h8_oof.npz`(키 `oof` [2,699 × 18] = log p, `y`, `fold`, `ids`), `ntl_s1h_v14h8_oof.npz`(`oof` = train 머리 로짓), `knn_nbrs.npz`(쿼리별 상위 200 이웃 번호·유사도, 격자·보고용). 같은 이웃 목록으로 k·τ 격자와 KNN+T(같은 fold 밖 train 행을 색인에 더함) 변형도 계산해 `knn_variants.npz`에 둔다. 쿼리 묶음(예 256행)으로 행렬곱해 메모리를 3GB 안에 둔다. R6(k = 1, τ → 0이면 1순위 = 1위 이웃 라벨)과 E7(GPU train 로짓 앞 32행 vs smoke CPU 값 < 0.05)을 출력한다. 끝 표시 줄을 둔다.
5. **`p0_eval.py`**(H4_modernbert 것 복사): 설계 3.5절 **P0-1 ~ P0-6**(fold 0 540행)과 함께 보고 항목, R5 기준 숫자 재계산(v4 4B fold 0 0.5426 / 0.3167 / 0.5056 / 40 / 0.4278, DeBERTa C0 vs H4 불일치 0.1574). '판정 입력' 줄을 따로 출력한다.
6. **`h8_eval.py`, `sim_h8.py`, `run_h8.sh`**(`selftest` 인자): H4_modernbert 것을 복사해 군 이름(H4 → H8, H4s → S1H, D15 → D10), 파일, w(0.15 → 0.10, 기존 몫 0.85 → 0.9)만 바꾼다. 판정 입력 줄: C1(Δ_SK·구간·P·fold 부호 수), C2(Δ̄), C3(P 7개 최솟값과 시나리오별 값), C4(Δ_SK(H8 − D10)), C5(Δ_SK(H8 − S1H)), 기각 규칙 각각 참/거짓. 설계 7장 참고 항목(w 격자, k·τ 격자, KNN+T)도 출력한다.
7. **selftest**(R1~R5, H8·S1H 자리에 v9 4B 로짓 사본)를 expq `cpu`로 돌려 `logs/h8_selftest.log`에 남긴다.
8. 1단계 중 노트북·Colab 도구·smoke가 끝나면 바로 2단계 GPU를 낸다. knn·평가 코드와 selftest는 GPU가 도는 동안 해도 된다.

### 2단계: P0 GPU 임베딩 (Colab T4, **S1 승인됨: 최대 3시간**)
- **S4 `ctx_ea59e09f0ee3`**에 PROTOCOL "S4 실행 요청 형식"(종류: colab)으로 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch`로 요청한다. 본문에 "GPU 최대 3시간, 넘으면 멈춤", 올릴 파일(`out/v11/H4/ntl_deb_v11h4_stage1.pt` 868MB, 풀 parquet, `ntl_deb_base/`), 받을 파일(`out/v14/H8/emb/` 약 0.5GB)을 적는다. **`out/orchestration/requests.md`에 한 줄** 적고, PROTOCOL "S3의 큐 반영 확인 — S4" 절을 그대로 한다. 모르는 Colab 세션(`pgv4-*`)은 절대 건드리지 않는다. 자리가 없으면 기다린다.
- 산출물이 오면 직접 확인(시각, 끝 표시, Traceback 없음, E1~E6)하고 `knn.py` → `p0_eval.py`를 expq `cpu`로 돌려 `logs/knn.log`, `logs/p0_eval.log`에 남긴다.
- 그다음 S2에게 **`ask`**로 P0 결과를 올린다: 판정 입력 표(P0-1~6 값과 기준), 함께 보고 항목, 임베딩 점검 E1~E7, 행/초·GPU 시간. 답을 기다린다(턴을 끝낸다).
- P0 거짓이면 S2가 기각으로 판정한다. 그때는 3단계 없이 `result.md`(P0 부분)만 쓰고 `worker_done`한다.

### 3단계: 본 평가 (S2가 "본 평가 진행"이라고 답할 때만)
- `run_h8.sh`를 expq `cpu`로 돌려 `logs/h8_eval.log`, `logs/sim_h8.log`에 남긴다.
- `result.md`에 숫자를 로그에서 그대로 옮긴다(판정은 쓰지 않음. S2가 함).

### 4단계: 채택 뒤 (S2가 따로 알릴 때만)
- 설계 8장(데이터셋 폴더, 후보 노트북, 커널 폴더, 로컬 점검). **데이터셋 업로드, 커널 push·실행, 대회 제출은 하지 않는다.**

## 실행 큐 규칙 (요약, 자세한 것은 PROTOCOL)
- **CPU 작업, Kaggle 커널, 1GB 넘는 작업은 expq**(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식은 `tools/exp_queue/README.md`, `requester_dispatch`에 네 dispatch id). 작업 id를 기록하고 PROTOCOL "S3의 큐 반영 확인 — expq" 1~4번을 한다. 기다릴 때는 백그라운드 명령을 쓰고 orca 메일 폴링은 하지 않는다.
- **Colab은 S4 `ctx_ea59e09f0ee3`** + `out/orchestration/requests.md` 기록 + 큐 반영 확인.
- 가벼운 작업(p0_eval, 수십 초)도 expq로 낸다. expq가 오래 막히면 S2에게 묻는다.
- Kaggle 대회 제출은 하지 않는다.

## 파일 규칙
- 내 파일: `analysis_v14/H8_deb_knn/` 아래(`design.md`·`spec_S3.md`·`s2_*.py`·`logs/s2_*.log`는 S2 것이니 고치지 않음), `name_that_llm_v14_H8.ipynb`, 산출물 `out/v14/H8/`.
- `out/v9/`~`out/v13/`, `out/v11/H4/`(가중치 포함), `analysis_v14/H4_modernbert/` 등 다른 가설 폴더의 파일은 **읽기만** 한다. 기존 파일 삭제·덮어쓰기가 필요하면 S2에게 `ask`.
- 커밋: 자기 파일만 `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `out/`은 커밋하지 않는다. `git add -A`·`git add .`·`git stash`·`git reset` 금지.
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 다른 세션의 파일을 건드리지 않는다. EXPERIMENTS.md는 S2가 쓴다.

## 보고 (S2에게)
- 질문·P0 결과는 `ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded, 계산이 끝나지 못하면 failed): 한국어로 짧게. 판정 입력 표, 요약 표(V11/H8/S1H/D10 단독·M1·M2·SK), kNN 단독, 오차 겹침(설계 7장), 임베딩 점검, GPU 시간, 로그 경로. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다.
