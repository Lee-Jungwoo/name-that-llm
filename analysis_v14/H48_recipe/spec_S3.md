# S3 "v14 실험 H48" 스펙: LoRA v9 Stage 1을 풀에서 1 epoch 더 (Stage 1b) — P0 fold 0 → (승인 뒤) P1 5-fold

너는 S3 "v14 실험 H48"이다. 상위는 S2 "실험 설계 v14-H48"(dispatch ctx_efb703df0b5a)이다. 저장소: `/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃).

## 먼저 읽을 것 (이 순서로, 처음부터 끝까지)

1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙', '보고 규칙'.
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
4. **설계: `analysis_v14/H48_recipe/design.md`** (이 실험의 모든 설정·점검·기준). P0-0 근거: `analysis_v14/H48_recipe/p00.md`.
5. 틀로 쓸 것: `analysis_v14/H12_lora_s1b_clean/` (design.md 4장, `make_v14_H12.py`, `kernel_H12/`, `h12_eval.py`, `sim_h12.py`), `name_that_llm_v14_H12.ipynb`, `analysis_v14/H14_pair_supcon/` (`p0_eval.py`, `kernel_p0/`, design.md 3장). 다른 가설 파일은 **import·복사만** 하고 고치지 않는다.

## 기준

v11: 게이트 뒤 OOF BA 0.6427(커널) / 0.6420(로컬 h4_eval), Public LB 0.610. v9 LoRA 단독 OOF 0.6072, fold 0 단독 0.5870, fold 0 SK 0.6296(v14-H14 s2_ref).

## 할 일

### 단계 A — 준비 (CPU, GPU 승인 전에 해도 됨)

1. `analysis_v14/H48_recipe/make_v14_H48.py`로 `name_that_llm_v14_H48.ipynb`(저장소 루트)를 만든다: `name_that_llm_v14_H12.ipynb` + design 3.3절 키(`lora_stage1b_mode = "v9pool"`, lr 1e-4, epoch 번호 1 → 섞기 seed 43, 라벨 균형 가중치, 체크포인트, `NTL_STOP_AT`). 끝에 H12 노트북과의 코드 셀 diff를 출력한다.
2. `analysis_v14/H48_recipe/smoke_cpu.py`: 작은 무작위 Qwen3 config(2~4층, hidden 64, CPU fp32)로 다음을 짧게 확인하고 "### H48 SMOKE 통과"를 출력한다.
   - `lora_stage1b_mode = "v9pool"`의 데이터 경로(작은 가짜 풀): 라벨 균형 가중치가 v9 Stage 1과 같은 함수에서 나옴, 섞기 seed 43 ≠ 42.
   - 스텝 수 식, warmup 5%, 체크포인트 저장 → 강제 종료 → 이어 하기(손실 연속).
   - `lora_stage1b_mode = None`이면 v12-H4와 같은 동작(C0).
   - fold 0 학습 행에 fold 0 지문 0개, 산출 npz 키·모양.
3. 평가 코드:
   - `p0_eval.py` = v14-H14 `p0_eval.py`를 복사해 군을 C0_42, C0_43, H48_42, H48_43으로 바꾸고 design 5장 P0-a·b·c와 '함께 보고'를 낸다. `--selftest`(가짜 P0 폴더: H48_s = C0_s = V11 fold 0 로짓 → 모든 Δ 0, 고침 = 망침 = 0).
   - `h48_eval.py`·`sim_h48.py` = v14-H12 `h12_eval.py`·`sim_h12.py`를 복사해 군을 V11, C0_42, S43, H48_42, H48_43으로 바꾸고 design 6장 C1 ~ C5와 '꼭 보고'를 낸다. `--selftest`(모든 군 = V11 사본 → 모든 Δ 정확히 0).
   - 셀프테스트 로그를 `analysis_v14/H48_recipe/logs/`에 남긴다.
4. Kaggle 커널 폴더 `analysis_v14/H48_recipe/kernel_p0/`(id `blkbeansoymilk/ntl-v14h48-p0`, `"is_private": true`, T4, 인터넷 없음, `kernel_H12/kernel-metadata.json`을 본뜸). 입력: `blkbeansoymilk/ntl-lora-weights-v9-fullpool`, v9 풀 비공개 데이터셋 `ntl-open-pool-20261118`(md5 `10d1c13b…` 확인), 대회 데이터, 모델 `qwen-lm/qwen-3/Transformers/4b-base/1`. 세션 2용 체크포인트 데이터셋은 세션 1 뒤에 만든다.
5. 단계 A가 끝나면 S2에 `ORCA orchestration ask`로 "준비 끝, GPU 대기"를 알린다(짧게: 셀프테스트 결과, 예상 시간). **GPU 커널은 S2가 S1의 GPU 승인을 전달한 뒤에만 낸다.** 승인 전에 단계 A가 끝나면 답을 기다린다.

### 단계 B — P0 (GPU, S2 승인 뒤)

- design 8장대로: 세션 1(준비 + Stage 1b 0 → 약 11h, 체크포인트 저장) → 체크포인트를 비공개 데이터셋으로 → 세션 2(Stage 1b 끝까지, Stage 1b만 fold 0 BA, H48_42·H48_43·C0_42·C0_43 fold 0). T4 두 장으로 C0를 세션 1에 함께 돌릴지는 네가 정하고 기록한다.
- design 9장 점검 T1 ~ T9를 로그에 남긴다. **T2·T3·T5·T7·T9가 어긋나거나 T8(≤ 2.0 s/스텝)을 넘으면 멈추고 S2에 알린다.** T6은 기록만 하고 계속한다.
- 산출: `out/v14/H48/p0/`. 끝나면 `p0_eval.py`를 돌리고, P0 표를 붙여 S2에 `ask`로 보고한다(P1 진행 여부는 S2가 S1 승인을 받아 답한다). P0 거짓이면 P1 없이 단계 D로 간다.

### 단계 C — P1 (S2가 진행이라고 답한 뒤)

- 커널 `kernel_p1/`: P0의 Stage 1b 가중치에서 H48_42 fold 1~4 + full + test 로짓, H48_43 fold 1~4, C0_42 fold 1~4. fold 0은 P0 실행분을 쓴다(같은 커널 코드·같은 플랫폼). 산출 `out/v14/H48/p1/`.
- `h48_eval.py`, `sim_h48.py`를 돌린다.

### 단계 D — 결과

- `analysis_v14/H48_recipe/result.md`: 실행 정보(커널 id·버전, 세션 시간, GPU 시간), 점검 T1 ~ T9, P0 표, (P1) C1 ~ C5 표와 '꼭 보고' 항목. 숫자는 로그에서 그대로 옮기고 추측에는 "(추정)"을 붙인다. 판정은 쓰지 않는다(S2가 한다).
- **디스크(12-03 규칙)**: 이 가설의 재개용 체크포인트·캐시 등 **삭제 후보와 크기**를 result.md 끝에 적는다. 기존 파일은 지우지 않는다(지우는 것은 S2 → S1 → 오케스트레이터 → 사용자 승인). 5GB 넘는 산출물을 받기 전에는 `df -h`로 남은 공간을 확인한다.
- 자기 파일만 커밋·푸시한다(`analysis_v14/H48_recipe/`, `name_that_llm_v14_H48.ipynb`). 커밋 메시지는 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `out/`은 커밋하지 않는다.
- S2에 `worker_done`(--outcome succeeded, 실험이 끝났으면 기각이어도 succeeded; 학습이 끝나지 못했으면 failed)으로 보고한다. 본문: 무엇을 했나, 핵심 숫자(P0 표, P1 C1 ~ C5), 남은 일.

## 실행 큐 규칙 (PROTOCOL 'expq 요청'·'S3의 큐 반영 확인')

- **CPU 작업, Kaggle 커널, 1GB 넘는 작업은 expq**에 요청 JSON으로 낸다: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>` (형식 `tools/exp_queue/README.md`). 요청 JSON의 `requester_dispatch`에 **네 dispatch id**를 넣는다. `submit`이 출력한 작업 id를 기록한다.
- Kaggle 커널은 `kind: kaggle_kernel`, `"is_private": true`, `download_dir`는 비었거나 없는 폴더. Kaggle GPU는 대기가 몇 시간 걸릴 수 있으니 `timeout_h`를 넉넉히(세션 1은 14 이상).
- Colab으로 바꿔야 하면 **S4 `ctx_ea59e09f0ee3`**에 `send --to dispatch:ctx_ea59e09f0ee3 --type dispatch`로 요청하고(본문에 네 dispatch id), `out/orchestration/requests.md`에 한 줄 적는다. 플랫폼을 바꾸면 C0도 같은 플랫폼에서 다시 돌린다.
- 요청 뒤 알림만 믿지 말고 `cpu_queue.md`·`queue.md`, 프로세스, 로그, 산출물 시각을 직접 확인한다. 기다릴 때는 백그라운드 명령(`until grep -q '<작업 id>' out/orchestration/cpu_queue.md; do sleep 60; done` 등)을 쓴다. orca 메일 폴링은 하지 않는다.
- CPU 무거운 작업(>6GB 또는 4코어)은 expq가 한 번에 하나만 돌린다. Colab `pgv4-*` 세션은 건드리지 않는다.

## 규칙

- PROTOCOL.md를 따른다. 하위 에이전트(Agent 도구)는 쓰지 않는다. 다른 가설 세션의 파일은 건드리지 않는다.
- 설계(학습 설정, P0·판정 기준)를 바꾸지 않는다. 설계대로 할 수 없으면 멈추고 S2에 `ask`한다.
- 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`. 중간 보고는 위에 적은 두 번(단계 A 끝, P0 끝)만 한다.
- 공개 노트북의 가중치·어댑터는 쓰지 않는다(사용자 12-03 결정). 학습은 우리 코드와 우리 데이터로만 한다.
