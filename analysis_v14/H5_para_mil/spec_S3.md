# S3 "v14 실험 H5" 스펙: 문장 창 단위 n-gram 다중 사례(MIL) 분기 — CPU만 (expq)

너는 S3 "v14 실험 H5"이다. 상위는 S2 "실험 설계 v14-H5"(dispatch **ctx_99410c8064a4**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 expq 요청의 `requester_dispatch`에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v14다: `analysis_v14/H5_para_mil/`, 실험 기록 이름 "실험 14-H5". 노트북은 만들지 않는다(CPU 스크립트).
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H5_para_mil/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. 판정(7장)은 S2가 한다.
4. **참고 (import·복사만, 고치지 않음)**:
   - 분할 규칙: `analysis_v14/H5_para_mil/seg.py` (S2 작성, **import만**. `split_windows(text)`).
   - S2 기준 계산: `analysis_v14/H5_para_mil/s2_ref.py`, 로그 `logs/s2_ref.log` (설계 2장, R4·R5 기대값).
   - 평가 틀(주 셀, 18라벨 w 0.1 섞기): `analysis_v14/H15_charlm/`의 `p0_eval.py`, `h15_eval.py`, `sim_h15.py`, `run_h15.sh`(그 원본 `analysis_v14/H8_deb_knn/`). **`analysis_v14/H5_para_mil/`에 복사해** 군 이름·파일만 바꾼다(H15 → H5, H15s → H5s, 참고 변형 H5mean·H5max·H5lr). 부 셀(쌍 재분배, h15p_*) 코드는 가져오지 않는다.
   - fit 틀: `analysis_pool/pool_oof.py`(노트북 셀 실행 `run_notebook`·`nb_cell`, 메모리 절약 조립 `stack_blocks`·`csr_parts`, `require_memory`, `PeakMemory`), `analysis_v14/H3_kimi_pool/h3k_pool.py`(표본 다시 뽑기·`check_aligned`·fit 흐름), `analysis_v11/H3_pool1125/h3_pool.py`(`check_aligned`).
   - 평가 공통: `analysis_v12/H1_blend_w/h1lib.py`(`Blend`, `lsm`, `best_t`, `sinkhorn_balance` import), `analysis_corpus/common.py`.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 핵심 (설계 요약)
- train·풀 지문에 줄바꿈이 없어 '문단' = **연속 문장 창**(약 3문장, 최대 6창, 창 최소 12단어; `seg.py`). train 창 4,435개(창 1개 지문 48.9%), 풀 표본 창 약 157k.
- v8과 **같은 풀 표본**(노트북 `sample_pool(5000, seed=0)`, 88,107행)을 창으로 나눔. 창 라벨 = 글 라벨. 노트북 4뷰 TF-IDF(어휘는 풀 창으로 맞춤), **문체 블록 없음**, `LinearSVC(C=0.1)`. 창 가중치 = 글의 v8 가중치(train 12, 풀 라벨 균형) / 글의 창 수.
- 창 decision → ℓ = lsm(d / τ), τ = best_t(창 OOF) → 글 점수 z = ½·mean ℓ + ½·max ℓ → w 0.10으로 v11 블렌드에 섞음(0.18 / 0.54 / 0.18 / 0.10), 게이트·Sinkhorn은 V11 그대로.
- 대조: H5s(풀 시드 1), D10(v4 4B), NG10(v8 n-gram 한 번 더).

## 할 일

### 1단계: 코드 + selftest
1. **`h5_mil.py`**: 하위 명령 `prepare <seed>`(노트북 데이터 셀·`sample_pool`로 표본 → R2(시드 0) → `seg.split_windows`로 풀·train·test 창 → 4뷰 맞춤 → 캐시 `out/v14/H5/cache_s<seed>/`, R5·R6 가중치 점검), `fit <seed> <0|1|2|3|4|full>`(fold 하나씩 따로 프로세스로 돌릴 수 있게; train 창 decision을 `win_dec_s<seed>.npz`에 채움, R6 누수 점검), `agg`(설계 3.3·3.4: τ, z, H5mean/max/lr, `ntl_mil_v14h5_oof.npz`; P0 때는 fold 0만 있는 상태를 처리), `selftest`(풀 라벨당 200행·2 fold 작은 경로로 R7 결정성과 R5 분할 점검). 단계별 시간·최대 RSS·nnz·liblinear 반복을 meta.json에 적는다. 끝 표시 `### H5 <단계> 끝`, 실패 표시 `### H5 실패`. **지문 원문은 출력하지 않는다.**
2. **평가**: `p0_eval.py`(설계 5.3절 P0-1~4와 함께 보고할 값. fold 0 행만. 마지막 줄 `P0 통과|거짓`, `out/v14/H5/p0.json`), `h5_eval.py`·`sim_h5.py`(설계 4장 군, 7장 C1~C6), `run_h5.sh <selftest|p0|main>`(main은 `p0.json`이 통과일 때만 돎). 판정 입력 숫자는 `out/v14/H5/{p0,h5_eval}.json`에도 쓴다.
3. **selftest**(expq `cpu`): 작은 fit 경로 + 평가 경로를 MIL 자리 = v9 4B 로짓 사본으로 돌려 R1~R7 통과. 어긋나면 멈추고 S2에 알린다.

### 2단계: P0 (expq `cpu`, 무거운 작업)
- `run_h5.sh p0`: `prepare 0` → `fit 0 0` → `agg` → `p0_eval`. `est_mem_gb`는 selftest 실측과 설계 3.6절(약 7.5GB)로 잡는다(S2 추정 8.5, `est_cores` 4, `timeout_h` 3). 5GB 넘는 산출물을 쓰기 전에 `df -h`로 남은 공간을 확인한다(캐시 약 1.8GB).
- 큐 반영을 직접 확인한다(PROTOCOL 'S3의 큐 반영 확인' expq 절 1~4).
- **P0가 모두 참이면 S2 답을 기다리지 말고 바로 3단계로 간다**(S2에 `send --type status`로 P0 숫자 한 줄). **하나라도 거짓이면 멈추고** `result.md`에 P0 숫자를 옮기고 `worker_done`으로 보고한다(main 안 함).

### 3단계: main (expq `cpu`, 무거운 작업)
- `run_h5.sh main`: `fit 0 1..4` → `fit 0 full`(test용, 산출만 저장) → `prepare 1` → `fit 1 0..4` → `agg` → `h5_eval` → `sim_h5`. `timeout_h` 6. 로그 `analysis_v14/H5_para_mil/logs/`. done 알림 뒤 산출 파일 시각·끝 표시·Traceback 없음을 직접 확인한다. 중간에 실패하면 이미 끝난 fold는 다시 돌리지 않도록 이어 하기를 넣는다(산출 파일 시각으로 판단하지 말고 meta에 적힌 완료 fold로).

### 4단계: 기록과 보고
- `result.md`에 실행 기록(작업 id, 시간, 메모리), R1~R7, P0, C1~C6 숫자와 설계 8장 보고 항목을 로그에서 그대로 옮긴다. **판정은 쓰지 않는다**(S2가 한다). 끝에 **디스크 삭제 후보**(`out/v14/H5/cache_s0/`, `cache_s1/` 등 재생성 가능한 캐시와 크기)를 적는다(삭제는 하지 않음).
- 커밋: 자기 파일만(`analysis_v14/H5_para_mil/` 아래 네가 만든 파일. S2 파일 `design.md`·`spec_S3.md`·`s2_ref.py`·`seg.py`·`logs/s2_ref.log`는 S2가 커밋함). `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`. 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `worker_done`(--outcome succeeded, 실패면 failed)으로 S2에 보고: 무엇을 했는지, 판정 입력 숫자(P0-1~4, C1~C6), 남은 일. 숫자는 로그에서 그대로, 추측에는 "(추정)".
- 설계 9장(LB 후보 커널 준비)은 S2가 따로 요청할 때만 한다.

## 규칙
- 실행 큐: CPU 작업·1GB 넘는 작업은 expq(`tools/exp_queue/README.md` 형식, `requester_dispatch` = 네 dispatch id). 서버에서 무거운 작업을 직접 돌리지 않는다(1분 안의 짧은 확인용 계산만). Colab은 쓰지 않는다(이 가설은 GPU가 없다. 필요해지면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록 규칙).
- 기존 파일을 지우거나 통째로 덮어쓰지 않는다(풀·OOF·캐시·다른 가설 파일은 읽기만). 필요하면 S2에 `ask`.
- 다른 가설 세션의 파일은 고치지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 막히면 `send --type escalation`, 질문은 `ask`. 메일은 폴링하지 않는다(Orca가 깨운다).
- 보고는 한국어, 숫자에는 이름과 정의를 붙인다.
