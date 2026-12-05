# 실험 15-H6c 설계: 주 분기 백본 Qwen3-14B-Base를 Colab A100에서 (PC H6 P0 체크포인트 이어 받기 → 통과면 풀 전체)

T1 세션 "실험 v15-H6c" (dispatch ctx_f65ee9dc9f76, task task_3353402e9b51, 상위 S1 ctx_e33261833b1a). 2026-12-06 작성.
스펙: `out/orchestration/spec_T1_v15_H6c.md`. 공통 규칙: `out/orchestration/spec_v15.md`, `out/orchestration/PROTOCOL.md`.
PC 설계(그대로 물려받음): `analysis_v15/H6_qwen14b/design.md`(W팀장 S2, 커밋 567c9d7). **이 문서와 PC 설계가 다른 곳은 이 문서의 2·4·6·7장만입니다(GPU 종류, 이어 하기 점검, VM 사슬, A100 시간 승인).**
**이 문서는 결과 로그보다 먼저 커밋합니다. 4장(이어 하기 점검), 5장(P0 판정), 6.2절(본 학습 시간 규칙), 7장(본 판정)의 숫자와 규칙은 결과를 본 뒤 바꾸지 않습니다.** 제출은 없습니다.

## 1. 가설과 바꾸는 요소

| 항목 | 값 |
|---|---|
| 가설 한 줄 | 주 분기(LoRA, 블렌드 몫 0.6)의 백본을 Qwen3-8B-Base(H3m L18A)에서 **Qwen3-14B-Base**로 키우면(구조 L18A·데이터·학습 설정 그대로) 단독 OOF와 블렌드 뒤 SK가 오릅니다 |
| 바꾸는 요소 (하나) | 백본 크기 8B → 14B (PC 설계 1장 그대로) |
| 이 세션에서 다른 것 | **실행 자리만**: PC RTX 3060 → Colab A100(안 되면 L4, 둘 다 거절이면 T4). 같은 nf4 설정, 같은 L18A, 같은 예산 A 표본(44,984행), 같은 Stage 2 시드 42, 같은 GPU 메모리 상한 10.5GiB |
| 근거 | 백본을 키운 두 번이 모두 올랐습니다: v9 4B(LB +0.032), H3m 8B 풀 전체(단독 OOF 0.6164 = 4B 0.6072 + 0.0092, 교체 SK +0.0052, 작은 묶음 경로 +0.0120). 이 계열은 안 닫혔습니다(`hypotheses_v15.md` 닫힌 계열 표 아래 "안 닫힌 것") |
| 바뀌는 자리 | 블렌드의 LoRA 자리(w 0.6)를 H6c OOF로 **교체** (`ntl_eval.py --mode replace --slot lora`) |
| 같은 예산 비교 | P0: `budget_ladder.md` 예산 A fold 0 **8B 앞 18층 0.5630**(v12-H6), 4B 0.5426. 본 학습: 예산 B **H3m(8B L18A, 시드 42)** 단독 OOF 0.6164, 교체 SK +0.0052 |

## 2. 외부 가중치

| 칸 | 값 |
|---|---|
| 외부 가중치 | 베이스 사전학습 모델 **`Qwen/Qwen3-14B-Base`**(Qwen 공식 원본, 범용, Apache-2.0), **revision `0b0bd3732e2c374d483664439ea334928b65f304`**. VM에서 Hugging Face로 받고(`HF_HUB_DISABLE_XET=1`) safetensors 8개 sha256과 config·tokenizer md5를 PC 설계 2.1절 값과 비교합니다(다르면 멈춤) |
| 우리 가중치 | PC가 학습한 Stage 1 이어 하기 파일 `out/v15/H6/run_p0/ntl_lora_v15h6_stage1_ckpt.pt`(2,374/5,623스텝, md5 `d3ed4c7c74fccd893f5c57adf7951d40`, 122,054,891B, PC에서 `wsl_sync.sh pull`로 가져옴. 같은 이름 PC 파일과 md5 같음). 탐침 결과 `probe.json`(md5 `f373b66ee27c9b6d93b783bbc2f8c96f`, P2 = 마이크로 배치 4 × 누적 2, checkpointing 켬). 읽기만 합니다 |
| 남이 학습한 가중치·어댑터 | **없음** |

## 3. 코드 (PC 코드 복사 → Colab 실행 사본)

- PC 코드 `analysis_v15/H6_qwen14b/`(W팀장 세션 것)는 **읽기만** 하고, 복사본을 `analysis_v15/H6c_colab/pc_h6/`에 둡니다(`train_h6.py` md5 `7c8af11147252cca169f40826e4bffd7` = 커밋 567c9d7 판).
- `make_h6c_run.py`가 `pc_h6/train_h6.py`에서 **문자열 치환**(치환마다 정확히 1번 맞아야 함, 바뀐 줄에 `H6c:` 주석)으로 Colab 실행 사본 `train_h6c_run.py`를 만듭니다. 학습 식(손실, 옵티마이저, 스케줄, 배치 만들기, 구조, 풀링, echo 입력, 예측)은 한 글자도 바꾸지 않습니다.
- Colab 틀은 R3·R10(`analysis_v15/R10_qemb8b/colab/`: get_gpu, bootstrap, fetcher, pinger, vm_daemon, vm_chain, vm_launch, vm_setup)을 복사하고, fetcher는 90조각 버그를 고친 R13 판의 조각 이름 규칙을 씁니다.

| 치환 | 내용 | 까닭 |
|---|---|---|
| ROOT | `H6C_ROOT` 환경 변수가 있으면 그것(VM `/content/repo`, CPU smoke 폴더) | VM에 저장소 모양 폴더를 만들어 씀 |
| 산출 폴더 | `out/v15/H6c/`, 작업 폴더 `run_p0/`·`run_main/`(파일 이름 tag `v15h6` 그대로: 체크포인트 이름이 같아야 이어 함) | PC 산출물(`out/v15/H6/`)과 섞지 않음 |
| 끝 표시 | `== H6c P0 GPU DONE ==`, `== H6c MAIN GPU DONE ==`, 실패 `== H6c FAIL ==`, VM 멈춤 `== H6c VM STOP ==`(종료 코드 3), 이어 하기 어긋남 `== H6c RESUME MISMATCH ==`(종료 코드 4) | |
| VM 멈춤 | `NTL_STOP_AT`(VM 시작 + `STOP_H`) − 10분이 되면 Stage 1은 가중치 갱신 경계에서 체크포인트를 저장하고 VM 멈춤. Stage 2는 fold를 시작하기 전에 남은 분 < 필요 분(마지막에 잰 초/스텝 × 540 ÷ 60 × 1.15 + 8분, 없으면 45분)이면 VM 멈춤 | VM 약 4.0시간에 사라짐. 끝난 fold는 다음 VM에서 읽기만 함(PC 코드의 이어 하기) |
| 이어 하기 점검 | 4장. 이어 한 첫 50스텝의 마이크로 배치 손실 평균을 PC 로그 띠와 비교 | 스펙 2 |
| Stage 1 배치 순서 해시 | Stage 1 epoch 0의 배치 순서(seed 42, 마이크로 배치 4) md5 앞 12자리를 로그에 적음(VM마다 같아야 함) | 스펙 2 "같은 시드·배치 순서 해시" |
| 정밀도 | sm ≥ 8(A100·L4)이면 **bf16 그대로**(PC와 같음). T4(sm 7.5)일 때만 fp16 autocast + GradScaler(R9b와 같은 치환), T6 점검 이름을 amp_ok·scaler_ok로 | A100·L4는 PC와 정밀도가 같음 |
| 예측 속도 | 시간 추정의 예측 행/초를 `h6c_infer_rows_per_s`(CFG)로 덮을 수 있게(P0 A100 실측 곡선 점에서 셈). 없으면 PC 코드 그대로 | PC `s2_feas.json`은 3060 값 |
| 본 학습 시간 승인 | `main_budget_h` 45 → **28**(30시간 승인 − VM 준비 몫 2시간, 6.2절), `h3_speed_ratio` r = **1.166** | 스펙 GPU 승인(본 학습 30시간, A100 기준) |
| T3 대조 파일 | `out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz`(md5 `0b531d6c…`)를 VM에 올림(PC와 같은 파일) | PC T3와 같음 |

## 4. 이어 하기 점검 (P0, VM 1, 실행 전 고정)

PC 로그(`out/v15/H6/h6_gpu_p0.log`)의 Stage 1 손실 줄(112스텝마다, 손실 = 마이크로 배치 손실의 지수 이동 평균, 계수 0.98)에서 이어 하기 직전 일곱 점:

| 스텝 | 1680 | 1792 | 1904 | 2016 | 2128 | 2240 | 2352 |
|---|---|---|---|---|---|---|---|
| PC 손실 | 2.154 | 2.044 | 2.184 | 1.888 | 2.033 | 2.012 | 1.923 |

- 띠 = [최솟값 − 0.15, 최댓값 + 0.15] = **[1.738, 2.334]**. (참고: 처음부터 학습한 첫 세 점은 3.152 / 3.273 / 3.256 이라, 이어 하기가 실패해 LoRA·머리가 초기값이면 띠 밖으로 나옵니다.)
- A100 값 = 이어 한 첫 **50스텝(2,375 ~ 2,424, 마이크로 배치 100개)의 마이크로 배치 손실(행 가중치 곱한 값) 단순 평균**. 지수 이동 평균(체크포인트에서 되돌린 값으로 시작)은 함께 적기만 합니다.
- 함께 적음(판정에 안 씀): 10스텝마다 손실, 이어 한 첫 갱신의 LoRA B grad norm, 배치 순서 해시, 체크포인트의 다음 마이크로 배치(bi 4748), 50% 곡선 점 BA(PC 37.5% 점 0.3519과 나란히).

| 결과 | 조건 | 다음 |
|---|---|---|
| **맞음** | A100 값이 띠 안, 비정상 손실 0 | P0 이어 감 |
| **어긋남** | 그 밖 | 코드가 `== H6c RESUME MISMATCH ==`(종료 코드 4)로 멈춤. **처음부터** 다시 함: 같은 VM에서 체크포인트를 빼고 `lora_mem_probe` 끄고 마이크로 배치 4 × 누적 2(PC 탐침이 고른 P2) 그대로, Stage 1 5,623스텝을 A100에서 처음부터(예산 A, 추정 2~3시간). P0 6시간 승인 안이면 묻지 않음 |

## 5. P0 판정 (PC 설계 5장 그대로, 실행 전 고정)

- "BA" = Stage 2 시드 42 fold 0(540행) 단독 balanced accuracy(1순위 기준). 계산은 `p0_decision_h6c.py`(PC `p0_decision_h6.py`의 입력 경로만 `out/v15/H6c/`로 바꾼 복사본, 규칙 그대로).

| 결과 | 조건 | 다음 |
|---|---|---|
| **통과** | BA ≥ **0.5630** | S1 답 없이 본 학습(6장). 시작 전에 9장(A100 실측 시간 추정)을 이 문서에 더해 커밋 |
| **기각 제안** | BA < 0.5630 이고 오름폭 ≤ (0.5630 − BA) | 멈추고 worker_done(기각 제안) |
| **미결(예산 부족)** | BA < 0.5630 이고 오름폭 > (0.5630 − BA) | 멈추고 worker_done(미결 제안, 체크포인트 남김) |

- 오름폭 = Stage 1 곡선(Stage-1만 fold 0 540행 BA, 12.5%마다 8점)의 100% 점 − 75% 점. 8점 가운데 앞 3점(12.5·25·37.5%)은 PC 3060에서, 나머지 5점은 A100에서 찍힙니다(같은 jsonl에 이어 씀).
- |BA − 0.5630| < 0.02이면 "문턱 ±0.02 안, 잡음 안"을 함께 적되 결과는 위 규칙대로입니다.
- 참고(판정에 안 씀): Stage-1만 fold 0 BA를 같은 예산 8B 0.5259와 나란히, fold 0 행만 넣은 `ntl_eval.py --mode replace --slot lora` SK Δ(같은 예산 8B fold 0 교체 −0.0241과 나란히, 서버 값), 고침·망침, f.
- `budget_ladder.md` 예산 A에 넣을 한 줄(S1 몫): `| Qwen3-14B-Base 앞 18층 nf4 LoRA attention, echo (L18A) | Stage-1만 fold 0 | 단독 fold 0 (시드 42) | 안 잼 | v15-H6c P0 (PC 42% + Colab) |`
- P0 GPU 승인: **합 6시간 안**(VM 준비 포함). 6시간을 넘을 것 같으면 S1에 status "결정 요청"(기본값: 멈추고 미결 보고).

## 6. 본 학습 (P0 통과일 때만)

### 6.1 순서 (PC 설계 6.1 그대로, 실행 자리만 Colab VM 사슬)

1. **Stage 1**: Open Pool 고정판 전체 230,950행, 라벨 균형 가중치, 1 epoch, lr 2e-4, warmup 5% + cosine. **백본에서 새로 시작**(P0 Stage 1에서 이어 가지 않음, H3m과 같음). 첫 VM에서 탐침(P1~P4, 상한 10.5GiB, PC 규칙)이 마이크로 배치를 고르고 `probe.json`을 저장합니다. **30분마다 체크포인트**, VM이 끝나기 10분 전에도 저장 → fetcher가 서버로 받음 → 다음 VM이 되돌려 놓고 이어 함. 12.5%마다 fold 0 검증 8점.
2. **Stage 2**: fold 0~4, 시드 42, 2 epoch, lr 5e-5. fold마다 가중치·조각(fold 행 로짓 + test 로짓)을 저장하고 서버로 받음.
3. 합친 OOF `out/v15/H6c/oof.npz`(키 `oof` (2699, 18), `test` (3, 18) = fold 5개 평균, `y`, `fold`, `ids`, `test_ids`, `labels`).
4. VM마다 `STOP_H` 3.7(Colab VM 약 4.0시간). VM 사슬: VM n의 로그는 `out/v15/H6c/vmlogs/*_vm<n>.*`로 옮김.

### 6.2 시간 규칙 (실행 전 고정)

| 항목 | 값 |
|---|---|
| GPU 승인 | 본 학습 **합 30시간 안**(A100 기준, VM 준비·베이스 받기 포함, 끊긴 시간 제외) |
| 코드 점검 | 첫 VM 탐침이 고른 후보의 예상 합계(Stage 1 + Stage 2 5 fold + 예측) × r **1.166** > **28시간**(= 30 − VM 준비 몫 2시간: VM 약 5개 × 약 0.4시간, 추정)이면 Stage 1을 시작하지 않음 |
| r | 1.166 = H3m 풀 전체 실측 ÷ 탐침(PC 설계 6.1-4). PC H6 P0의 실측 ÷ 탐침은 1.09라 1.166이 더 보수적 |
| Stage 1 시간 예산 | 28 − (탐침 기준 Stage 2·예측 + 0.5)시간(학습 초, VM을 이어 셈). 닿으면 체크포인트만 남기고 멈춤 → S1에 status |
| 넘을 때 기본값 | **`stage1_frac` 0.6**(Stage 1을 풀 전체 배치 순서의 앞 60%에서 멈추고 그 가중치로 Stage 2, cosine은 줄인 스텝 수로). 이때 S1에 status "결정 요청: H6c 본 학습이 30시간을 넘을 것 같아 Stage 1 앞 60%로 함"(본문 첫 줄 기본값 = 앞 60%로 계속) 보내고 기본값으로 계속 |
| 0.6으로도 넘으면 | 시작하지 않고 S1에 status "결정 요청"(기본값: 본 학습 안 함, P0 통과로 보고) |
| 미리 셈 | P0가 끝나면 A100 실측 초/스텝으로 합 추정을 9장에 적어 **본 학습 시작 전에 커밋**합니다(스펙 4) |

추정(P0 전, A100 초/스텝은 아직 잰 적 없음): 3060 실측 4.39초/스텝 ÷ 약 3(추정) ≈ 1.5초/스텝이면 Stage 1 28,869스텝 약 12.0시간 + Stage 2 5 × 540스텝 약 1.1시간 + 예측(곡선 8점 + fold 예측) 약 0.3시간 = 약 13.4시간 × 1.166 = 15.6시간 + VM 준비 5개 × 0.4 = **약 17.6시간**(추정). L4면 약 2배(추정), T4면 30시간을 넘음(추정) → T4로는 본 학습을 시작하지 않습니다(코드 점검이 멈추게 둠, 위 "0.6으로도 넘으면").

### 6.3 중간 점검과 진행 보고

- Stage 1 곡선 8점(`run_main/ntl_lora_v15h6_stage1_val.jsonl`). **다섯째 점(62.5%)이 찍히면 S1에 status 1회**(곡선 5점, 경과 GPU 시간, 남은 예상).
- 참고(판정에 안 씀): H3m(8B L18A 예산 B) Stage 1 곡선 0.2833 / 0.4537 / 0.4444 / 0.4741 / 0.4815 / 0.5333 / 0.5426 / 0.5630.

## 7. 본 판정 (`spec_v15.md` "판정" 그대로, 실행 전 고정)

평가는 서버 `.venv`, `tools/eval/ntl_eval.py`(재현 점검 V11 SK 0.6446이 통과해야 함, `--allow-mismatch` 없음). 로그 `analysis_v15/H6c_colab/logs/`, `--save` 파일 `out/v15/H6c/eval/`.

| # | 후보 | 명령 꼬리 | 로그 | 쓰임 |
|:-:|---|---|---|---|
| **E1** | H6c | `--cand H6=out/v15/H6c/oof.npz:oof --mode replace --slot lora --save out/v15/H6c/eval/p_h6_replace.npz` | `h6c_eval_replace.log` | **판정** |
| E2 | H3m 시드 42 | `--cand H3m=out/v15/H3/oof.npz:oof --mode replace --slot lora --save out/v15/H6c/eval/p_h3m_replace.npz` | `h3m_eval_replace_save.log` | 짝 입력(서버 `analysis_v15/H3m_server/replace.log`의 +0.0052가 다시 나와야 함) |
| E3 | H6c − H3m 짝 | `.venv/bin/python analysis_v15/R6_8b_seed3/pair2.py H6=out/v15/H6c/eval/p_h6_replace.npz:H3m=out/v15/H6c/eval/p_h3m_replace.npz` (읽기만) | `h6c_pair.log` | 보고 |
| E4 | H6c 더하기 | `--cand H6=out/v15/H6c/oof.npz:oof --mode add --take lora --w 0.1,0.2,0.3` | `h6c_eval_add.log` | 보고(nested 줄) |

| 판정 (E1, SK Δ = 교체 구성 SK − v15 기준 SK, 프롬프트 150개 paired bootstrap) | 조건 |
|---|---|
| **채택 후보** | SK Δ ≥ **+0.007** 이고 95% 구간 아래 끝 > 0 |
| **묶음 후보** | 0 < SK Δ < +0.007(잡음 안), 또는 SK Δ ≥ +0.007이지만 구간 아래 끝 ≤ 0 |
| **기각** | SK Δ ≤ 0 |

- Stage 1을 앞 60%로 줄였으면 판정 줄 옆에 적습니다(규칙은 같음).
- 함께 보고(판정에 안 씀): E1 고침·망침, f, P(Δ > 0), fold 수, 작은 묶음 경로 Δ(LB 제출의 필요 조건으로만); E3 짝 차이 H6c − H3m(시드 42)의 SK Δ·구간·P·고침·망침(**P ≥ 0.90이면 "14B가 8B보다 더함"**, 아니면 "가리지 못함"); 단독 OOF BA·fold별 BA를 **H3m 0.6164**(0.6093 / 0.6148 / 0.6407 / 0.6117 / 0.6056)와 나란히; Stage-1만 fold 0을 H3m 0.5630과; E4 nested 줄; Stage 1 곡선 8점과 마지막 1/4 오름폭. 넓힌 대리는 나중에(nf4 커널 H3n 결과를 보고 S1이 정함).
- `budget_ladder.md` 예산 B에 넣을 한 줄(S1 몫): `| Qwen3-14B-Base 앞 18층 nf4 LoRA attention, echo (L18A) | Stage-1만 fold 0 | 단독 fold 0 | 단독 OOF | v15-H6c (Colab) |`
- 미결 규칙: 본 학습 Stage 1 곡선 마지막 1/4 오름폭은 적기만 합니다(본 판정은 SK Δ로 함).

## 8. 실행·삭제·보고

| 항목 | 값 |
|---|---|
| Colab | S4(`ctx_ea59e09f0ee3`) 요청 + `out/orchestration/requests.md`. 순서 **R14(T4, 도는 중) → R9b → H6c**(겹치지 않음). GPU는 `GPUS="A100 A100 L4 L4 T4"`로 잡음, 거절 문구는 `out/v15/H6c/vmlogs/get_gpu_vm<n>.log`에 그대로. 세션 이름 `ntl-v15h6c`. `pgv4-*`는 건드리지 않음 |
| P0 요청 | VM 1: `MODE=p0`, `STOP_H` 3.7. 예상: 준비(GPU·올리기·베이스 29.5GB 받기·sha256) 약 0.4시간 + Stage 1 남은 3,249스텝 약 1.4시간(1.5초/스텝, 추정) + 곡선 5점 + Stage-1만 예측 + Stage 2 fold 0 540스텝 약 0.25시간 = **약 2.1시간**(추정, 6시간 승인 안) |
| 본 학습 요청 | P0 통과 뒤, 9장 커밋 뒤에 `MODE=main` 요청서를 따로 냄(VM 사슬, VM마다 같은 요청서, `RESTORE=1`) |
| 서버로 받기 | 체크포인트(약 122MB)·Stage 1 가중치·fold 가중치·조각·곡선·로그. 서버 디스크 여유 약 27GB(87% 사용), 이 실험 약 1GB |
| CPU | smoke(1코어, 1GB 아래, 5분 안, 직접), 평가 E1~E4(각 약 1.5분, 0.5GB, 직접 또는 expq) |
| 삭제(판정 입력 뒤, 승인 없이) | 이 가설이 만든 이어 하기 체크포인트 `out/v15/H6c/run_p0/*_ckpt*.pt`, `out/v15/H6c/run_main/*_ckpt*.pt`, PC에서 가져온 서버 사본 `out/v15/H6/run_p0/ntl_lora_v15h6_stage1_ckpt.pt`, smoke 폴더 `out/v15/H6c/smoke/`, 작업 폴더 `out/v15/H6c/work/`, `.tmp/`. **미결이면 체크포인트를 남김.** P0 체크포인트는 본 판정 입력까지 남김. PC 원본(`/home/linux/jw/...`)은 지우지 않음(S1 몫) |
| 남김 | Stage 1·fold 가중치, OOF·로짓 npz, 곡선, 로그, `eval/`, result.md |
| 보고 | design 커밋 뒤 실행. P0 끝에 S1 status(통과/멈춤 숫자), 본 학습 중간 1회(6.3), 끝에 worker_done(머리말의 worker_done 명령, task·dispatch id 포함). 결정은 status "결정 요청: …"(첫 줄 기본값). ask 쓰지 않음 |

## 9. A100 실측 시간 추정 (P0 뒤, 본 학습 시작 전에 채워 커밋)

(P0 결과가 나온 뒤 채웁니다.)
