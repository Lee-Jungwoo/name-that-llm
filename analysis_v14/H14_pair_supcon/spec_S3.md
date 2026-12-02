# S3 "v14 실험 H14" 스펙: v9 LoRA Stage 2에 같은 프롬프트 짝 대조 보조 손실 — CPU 준비 → Kaggle P0(fold 0, 두 시드) → (S2 "진행" 뒤) 본 단계 → CPU 평가

너는 S3 "v14 실험 H14"이다. 상위는 S2 "실험 설계 v14-H14"(dispatch **ctx_63b3b7ef1a9b**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v14다: `analysis_v14/H14_pair_supcon/`, 노트북 `name_that_llm_v14_H14.ipynb`, 실험 기록 이름 "실험 14-H14".
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H14_pair_supcon/design.md`** — 이 설계대로 한다. 고정값(λ 0.5, τ 0.1, 10% 램프, 갱신당 사각 묶음 2개, 시드, 보류 규칙)·문턱·표는 고치지 않는다. 설계와 다르게 해야 할 이유가 생기면 바꾸기 전에 S2에 `ask`. P0 판단과 판정(5·7장)은 S2가 한다.
4. **참고 (import·복사만, 고치지 않음)**:
   - LoRA 학습: `name_that_llm_v12_H4.ipynb`(시작 노트북), `analysis_v12/H4_lora_seed_avg/`(`make_v12_H4.py`, **`kernel_train/`**(Kaggle 학습 커널 틀, NTL_CFG로 batch 4 × accum 2), `check_train.py`, `result.md` T1 ~ T6), `analysis_v14/H12_lora_s1b_clean/`(`make_v14_H12.py`, `kernel_C0/`, `smoke_cpu.py`: v12-H4 노트북을 바꾸는 최근 예).
   - 평가: `analysis_v14/H12_lora_s1b_clean/h12_eval.py`·`sim_h12.py`(LoRA 자리를 바꾸는 평가, 복사해 군 이름만 바꿈), `analysis_v12/H1_blend_w/h1lib.py`(`Blend` import), `analysis_v14/H14_pair_supcon/s2_ref.py`(S2 기준 숫자 = 설계 2장, P0 정의의 출처), `analysis_v12/H4_lora_seed_avg/logs/h4_eval.log`(R2 기준), `analysis_v12/pair_table/pair_v10_v11.py`(`pair_stats`, import하면 실행되므로 옮겨 씀).
   - 데이터: `data/aug_pairs/matched_v14/`(읽기만), `docs/12_aug_pairs_v14.md`, `analysis_corpus/common.py`(`norm`).
   - Kaggle 커널·데이터셋 올리기: `tools/exp_queue/README.md`(`kaggle_kernel`), v14-H12·v12-H4 expq 기록(`out/orchestration/cpu_queue.md`).
   - torch·transformers가 든 CPU 파이썬: `out/v11/H4/smoke/venv/bin/python` (저장소 `.venv`에는 transformers가 없다).
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8(`analysis_v10/oof_v10.npz` `ng_logits`) + LoRA v9(`oof_v10.npz` `lora_logits`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 핵심 (설계 요약)
- v9 Stage 1 가중치(`out/v9/ntl_lora_v9_stage1.pt`, md5 `8dc7e64718c355674cf5af37126e1fa7`, 읽기만; Kaggle에서는 `blkbeansoymilk/ntl-lora-weights-v9-fullpool`)에서 **Stage 2만** 다시 합니다. C0_s = CE만(v12-H4 코드 그대로), H14_s = CE + λ·L_con(사각 묶음 지도 대조, 설계 3.2절).
- 사각 묶음 = 같은 종류(FG·FF·GF·GM)의 두 프롬프트 × 두 라벨 지문 4개. 특징 = 머리 입력(깊이별 LayerNorm 이어 붙임, dropout 전), L2 정규화, τ 0.1, λ 0.5(처음 10% 램프), 갱신당 CE 마이크로 배치 2개 + 사각 묶음 2개.
- **GPU는 S1이 Kaggle(expq `kaggle_kernel`)로 fold 0 P0만 ≤ 6h 승인했습니다.** P0 커널 하나(C0_42, H14_42, C0_43, H14_43, fold 0, 약 2.3h 추정)는 S2 "진행" 없이 1단계 점검이 끝나면 바로 낸다. 본 단계(fold 1~4·full)는 S2가 알릴 때만.

## 할 일

### 1단계: CPU 준비 + 점검 (지금 바로)
1. **`h14_data.py`**: 설계 3.1절(거르기 (1)~(4), 종류별 뺀 수, 5% 넘으면 멈추고 S2에 ask, 보류 프롬프트 rng 14014 · 종류별 300, 다른 파일의 같은 `prompt_canon` 행도 학습에서 뺌, E-ext 고정 사각 묶음 종류당 150 rng 14015), `out/v14/H14/pairs/pairs_train.parquet`·`pairs_heldout.parquet`·`eext_squares.json`·`manifest.json`. T7 누수 점검 출력. 결정성: 두 번 만들어 md5 같은지.
2. **`make_v14_H14.py`** → `name_that_llm_v14_H14.ipynb`: `name_that_llm_v12_H4.ipynb`(읽기만, 시작 md5 확인)에 설계 3.4절 변경만 더한다. 끝에 v12-H4 노트북과의 코드 셀 줄 단위 diff 출력(3.4절 1~3 말고 차이 없어야 함). 학습 기록(3.2절 끝), 점검 T1 ~ T4·T6·T8 출력, 부분 파일 저장·이어 하기, 커널 안 시간 예산 5.5h. 끝 표시 `== H14 TRAIN DONE <단계> ==`, 실패 표시 `== H14 FAIL ==`. 머리말·설명은 존댓말로 짧게.
   - P0 커널 산출(`/kaggle/working/` → 받아서 `out/v14/H14/p0/`): 군마다 fold 0 로짓(540 × 18, 2,699행 기준 위치·ids·y 포함), fold 0 특징(float16), E-ext 특징·로짓, 학습 곡선 csv, 시간 json, Stage 1 모델의 E-ext 특징. fold 0 가중치(`ntl_lora_v14h14_<군>_fold0.pt`)도 저장(본 단계 재사용·재현용).
3. **`kernel_p0/`**: `kernel-metadata.json`(id `blkbeansoymilk/ntl-v14h14-p0`, `"is_private": true`, T4, 인터넷 없음, 데이터 `ntl-lora-weights-v9-fullpool` + `ntl-v14h14-pairs`, 대회 `name-that-llm`, 모델 `qwen-lm/qwen-3/Transformers/4b-base/1`, docker 이미지는 v12-H4 `kernel_train`과 같게) + 노트북 사본. 짝 데이터셋 폴더 `out/v14/H14/kaggle_ds/pairs/`(`dataset-metadata.json` id `blkbeansoymilk/ntl-v14h14-pairs`, 비공개).
4. **`smoke_cpu.py`** (expq `cpu`, `out/v11/H4/smoke/venv/bin/python`): 작은 무작위 Qwen3 계열 모델(v14-H12 smoke와 같은 방식)로 T5(`lora_pair_con=False`이면 v12-H4 노트북과 로짓이 같음, L_con 단위 점검: 네 특징이 같으면 앵커마다 log 3, 손으로 만든 예 1e-6), C0·H14 fold 0 몇 스텝, T3·T4 형식, 특징 저장 형식, 이어 하기, 끝 표시.
5. **`p0_eval.py`**: 설계 4장 정의로 P0-1 ~ P0-5와 5장 "함께 보고" 항목 전부. R6(s2_ref 표의 V11·S43·S44 줄을 그대로 다시 냄), R5(H14_s = C0_s이면 Δ 0·고침 = 망침 = 0) selftest. 출력 `out/v14/H14/p0.json`, 로그 끝에 "== P0 판정 입력" 절(조건별 값과 참/거짓, P0 참/거짓).
6. **평가 코드(본 단계용, 지금 준비만)**: `h14_eval.py`, `sim_h14.py`(v14-H12 것을 복사, 군 V11·C0_42·H14_42·H14_43·S43·S44, 설계 6·7장), `run_h14.sh`(인자 `data` / `selftest` / `p0eval` / 없음 = 본 평가; 마지막 줄 `### H14 <단계> 끝`, 실패 `### H14 <단계> 실패`). 판정 숫자는 json에도 쓴다.
7. expq로 낸다(순서대로):
   | # | 작업 | 명령 | est_mem_gb | est_cores | timeout_h |
   |:-:|---|---|:-:|:-:|:-:|
   | 1 | 데이터 (약 10분 추정) | `bash analysis_v14/H14_pair_supcon/run_h14.sh data` | 4 | 2 | 1 |
   | 2 | smoke + p0_eval·평가 selftest (R1 ~ R6, 약 40분 추정) | `bash analysis_v14/H14_pair_supcon/run_h14.sh selftest` | 4 | 2 | 2 |
   | 3 | 짝 데이터셋 올리기 | `kaggle datasets create` 방식(v14-H12 `kds` 예 참고) | 1 | 1 | 1 |
   - 큐 반영을 직접 확인한다(PROTOCOL 'S3의 큐 반영 확인' expq 절).

### 2단계: Kaggle P0 (1단계 점검이 모두 맞으면 바로)
- expq `kaggle_kernel`로 `kernel_p0/`를 낸다(`timeout_h` 8, `download_dir` = 비어 있는 `out/v14/H14/p0_dl/`). 큐 반영·RUNNING·커널 버전을 직접 확인한다. Kaggle GPU 대기가 길 수 있다(H16도 Kaggle을 쓴다).
- done이면 산출 파일 시각·끝 표시·Traceback 없음, T1 ~ T4·T6·T8을 직접 확인하고 `out/v14/H14/p0/`로 옮긴다.
- 점검이 어긋나면(T2, T6 등) 다시 내기 전에 S2에 알린다.
- `bash analysis_v14/H14_pair_supcon/run_h14.sh p0eval`을 expq `cpu`로(`est_mem_gb` 3, `est_cores` 2).
- **P0 결과를 S2에 `send --type status`로 보고하고 기다린다**: P0-1 ~ P0-5 값(시드별·평균), 함께 보고 항목, T 점검, 커널 시간. P0가 거짓이면 본 단계 없이 4단계로 간다.

### 3단계: 본 단계 (S2가 "진행"이라고 알린 뒤에만)
- 설계 3.3·3.6절: 커널 A(C0_42·H14_42 fold 1~4 + H14_42 full + test 로짓) / 커널 B(H14_43 fold 1~4). fold 0은 P0 실행분(가중치·로짓)을 쓴다. 군마다 OOF npz(키 `oof`, `test`(있으면), `y`, `fold`, `ids`)를 `out/v14/H14/<군>/`에 합친다.
- 평가: `run_h14.sh`(본 평가)를 expq `cpu`로(`est_mem_gb` 4, `est_cores` 2, `timeout_h` 2). R1 ~ R5가 어긋나면 멈추고 S2에 알린다.

### 4단계: result.md와 보고
- `result.md`에 설계 5장(P0)·7장(C1 ~ C5) 숫자, 꼭 보고할 항목, 학습 기록(커널 버전·시간·T 점검·사각 정확도 곡선)을 로그에서 그대로 옮긴다. **판정은 쓰지 않는다**("판정은 S2"). 추측에는 "(추정)".
- 디스크(12-03 규칙): 이 가설의 재개용 체크포인트·fold 가중치·캐시 등 **삭제 후보와 크기**를 result.md에 적는다. 직접 지우지 않는다(자기 임시 파일만 예외).
- 커밋: 자기 파일만(`analysis_v14/H14_pair_supcon/` 아래 네가 만든 파일, `name_that_llm_v14_H14.ipynb`). `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`. 커밋 메시지는 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `worker_done`(--outcome succeeded. P0 거짓으로 끝나도 실행이 끝났으면 succeeded. 코드·환경 문제로 끝내지 못하면 failed)으로 S2에 보고: 무엇을 했는지, 판정 입력 숫자, result.md 경로, 커밋 해시. 숫자는 로그에서 그대로.
- 9장(LB 후보 커널 준비)은 S2가 따로 요청할 때만 한다.

## 규칙
- 실행 큐: CPU 작업·Kaggle 커널·1GB 넘는 작업은 expq(`tools/exp_queue/README.md` 형식, `requester_dispatch` = 네 dispatch id). Colab은 쓰지 않는다(필요하면 S2에 ask; 쓰게 되면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md`). 서버에서 무거운 작업을 직접 돌리지 않는다(짧은 확인용 계산만).
- 5GB가 넘는 산출물을 받기 전에 `df -h`로 남은 공간을 확인한다.
- 다른 가설의 파일·`out/v9/`·`out/v11/`·`out/v12/`·`data/`는 읽기만 한다. 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 하위 에이전트(Agent 도구)를 쓰지 않는다. 폴링 스크립트로 orca 메일을 확인하지 않는다(파일·프로세스 확인은 백그라운드 명령으로).
- 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`. 중간 보고는 위 1·2단계 끝의 status만.
