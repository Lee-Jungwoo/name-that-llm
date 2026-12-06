# v15-H9: Qwen3-8B-Base 앞 18층 **bf16**, Stage 1 풀 전체 **2 epoch** + Stage 2 fold 0~4 (Colab A100 > L4)

T1 세션 "재는 일 v15-R9b"(dispatch ctx_feb888ad0288)가 S1 지시 msg_9d16fa4e4392(사용자 결정 U3, `out/orchestration/user_decisions.md` 맨 위, 계획 `out/orchestration/reflection_20261206.md` 3.4)로 R9b 대신 맡은 실험입니다.
**결과 전에 커밋합니다. 판정은 S1.** 숫자 예상은 모두 추정입니다.

## 1. 가설과 바꾸는 것 (H3m 대비)

가설: 공개에서 따로 잰 레시피 이득(Stage 1 2 epoch, 8B 단독 +0.011)이 우리 8B L18A에도 있다. H3m Stage 1 곡선은 끝까지 오르고 있었다(마지막 1/8에 BA +0.0204, `analysis_v15/H3_qwen8b_l24/result.md` 7.3).

| 요소 | H3m (PC 3060) | **H9 (Colab A100 > L4)** |
|---|---|---|
| 몸통 정밀도 | nf4 4비트(compute bf16) | **bf16, 양자화 없음** (사용자 U3: A100에서는 bf16 학습) |
| Stage 1 | 풀 전체 230,950행 **1 epoch**, 28,869스텝, warmup 1,443, cosine 한 번 | 같은 풀 **처음부터 2 epoch**, 57,738스텝, **cosine 한 번이 2 epoch 전체**(H4처럼 lr을 다시 올려 이어 붙이지 않음). warmup은 코드 그대로 전체의 5% = 2,886 |
| Stage 1 곡선 | 12.5%마다 8점 | **epoch마다 8점 = 16점**(epoch 안 비율이 H3m과 같음). 8번째 점 = epoch 1 끝(28,869), 12번째 = epoch 2 중간(43,304), 16번째 = 끝 |
| 메모리 상한 | 10.5GiB, 탐침 상한 10.0GiB | **상한 없음**, 탐침 상한 = GPU 전체 × 0.85(A100 40GB 약 34GiB, L4 약 19GiB) |
| 탐침 후보 | P1 2×4, P2 4×2, P3 8×1, P4 1×8 (모두 checkpointing 켬) | 같은 넷 + **P5 8×1·P6 4×2 checkpointing 끔**. 실효 배치 8 그대로. 5% 안 동률이면 P5 > P3 > P6 > P2 > P1 > P4 |
| 배치 순서 | `make_batches` 길이 정렬 `np.argsort`(안정 정렬 아님) | **안정 정렬**(`kind="stable"`). R9b에서 같은 시드인데 Colab과 PC의 배치 순서가 달랐음(numpy 판·CPU 차, 추정). VM을 바꿔 이어 할 때 순서가 바뀌면 지문을 빼먹거나 두 번 보므로, 체크포인트에 그 epoch 배치 순서 해시를 넣고 이어 할 때 같은지 확인(다르면 멈춤) |
| 산출 이름 | tag `v15h3`, `oof.npz` | tag `v15h9`, `ntl_lora_v15h9_oof.npz`, `h9_gpu.json` |

그대로인 것: L18A 구조(36층 중 앞 18층, echo 입력, 깊이 [2, 4, 6, 9, 12, 15, 18] 풀링, LoRA r16·α32·dropout 0.05 q·k·v·o 72개, 학습 파라미터 8,241,170), Stage 1 lr 2e-4·머리 ×5·label smoothing 0.05·라벨 균형 가중치·train 프롬프트 id 86행 제외(230,950행, 행 md5 58d29eed…), Stage 2(fold `analysis_v4/oof_v4.npz`, 2 epoch, lr 5e-5, seed 42, fold 0~4, test = fold 모델 5개 평균), 30분 체크포인트, 점검 T1~T8.
H3m Stage 1 가중치는 쓰지 않습니다(처음부터).

## 2. 코드 (`make_h9_run.py`)

`analysis_v15/H3_qwen8b_l24/train_h3.py`(md5 a5b905e57baf7d6596deee2fa08a9265, H3m·H3m2 판)를 고치지 않고 문자열 치환으로 실행 사본 `train_h9_run.py`를 만듭니다(R9b `make_r9b_run.py` 틀, 치환은 모두 정확히 1번, 바꾼 줄에 `H9:` 주석). 1장 표 말고 바꾸는 것:

- `NTL_STOP_AT`(VM 시작 + STOP_H) 5분 전이 되면 Stage 1은 가중치 갱신 경계에서 체크포인트를 저장하고 `== H9 STOP ==`(종료 코드 3). Stage 2는 R9b처럼 fold 시작 전 남은 분 < 필요 분이면 `== H9 STOP ==`. 다음 VM이 이어 합니다.
- 이어 하기 VM의 GPU가 탐침한 GPU보다 작아(예: A100 → L4) 고른 설정의 최대 메모리가 이 GPU의 상한을 넘으면 **checkpointing만 켭니다**(마이크로 배치·누적은 체크포인트와 같아야 함, 계산 결과는 같음).
- "H9 시간 예상" 줄: 각 실행의 첫 Stage 1 로그 줄에서 잰 초/스텝으로, 남은 Stage 1 + Stage 2 5 fold + 예측 + 새 VM 준비(VM마다 0.3시간) + 앞 VM GPU 합(`H9_GPU_USED_H`, S4가 넘김)을 더해 20시간과 비교. 넘으면 `== H9 BUDGET WARN ==` 줄.
- `H9_STOP_AFTER_EP1=1`(예산 결정 기본값, 또는 R1·R2 결정 요청에 S1이 "epoch 1로"를 고를 때): epoch 1 끝에서 멈추고 epoch 1 가중치로 Stage 2. 이미 epoch 1을 지났으면 시작하자마자 epoch 1 가중치로 Stage 2.
- T9(새, 기록만): 끝에 몸통의 고정 가중치만 fp16으로 바꾸고(LoRA·머리는 fp32 그대로, Kaggle T4 커널이 할 방식) fp16 autocast로 fold k 어댑터의 fold k 행을 다시 예측 → bf16 OOF와 1순위 일치율·로짓 최대 차·BA·NaN 수(`h9_fp16_check.npz`). Kaggle T4 fp16 추론과 맞는지 미리 재 두는 것입니다(A100의 fp16 커널이라 T4와 같지는 않음, 한계).

## 3. 멈춤 규칙 (S1 msg_9d16fa4e4392, **결과 전 S1 msg_af1aa8526980으로 바꿈**)

| # | 언제 | 조건 | 하는 일 |
|---|---|---|---|
| R1 | epoch 1 끝 (점 8, 스텝 28,869) | Stage-1만 fold 0(540행) BA가 **H3m 곡선 50% 지점보다 0.02 넘게 낮음**: BA < **0.4541** (H3m 50% 점 = 37.5% 점 0.4444와 50.0% 점 0.4741(14,435/28,869) 사이 선형 보간 0.47407, − 0.02 = 0.45407. 같은 cosine 가운데라 lr이 비슷) | 학습은 **계속**하고 `== H9 DECISION R1 ==` 줄 → 요청자가 S1에 status "결정 요청"(**기본값: epoch 2를 계속**, 덜 식은 epoch 1 가중치로 Stage 2를 하지 않음) |
| R2 | epoch 2 중간 (점 12, 스텝 43,304) | fold 0 검증 손실 **> epoch 1 끝 검증 손실** | 학습은 **계속**하고 `== H9 DECISION R2 ==` 줄 → status "결정 요청"(**기본값: 계속**) |
| — | 끝 (점 16, 스텝 57,738) | — | 끝 가중치로 Stage 2 |

- S1이 "epoch 1로"를 고르면: 다음 VM(또는 지금 VM을 다시 시작)에서 `H9_STOP_AFTER_EP1=1` → 이미 epoch 1을 지났으면 시작하자마자 epoch 1 끝 가중치로 Stage 2, 아직이면 epoch 1 끝에서 멈추고 Stage 2.
- epoch 1 끝 가중치 `ntl_lora_v15h9_stage1_ep1.pt`(검증 손실·BA를 함께 적음)는 어느 경우에도 남깁니다(삭제 안 함). Stage 2가 쓴 것은 `h9_stage1_choice.json`(ep1 | ep2, 사유, 점 값).
- 참고(기록만): H3m Stage 1 끝(100%) 0.5630, 50% 점 손실 1.3625. 이 비교값의 출처 `out/v15/H3/run_main/ntl_lora_v15h3_stage1_val.jsonl`(md5 2df2e5f6…).
- 처음 규칙(epoch 1 끝 BA < 0.5430이면 멈춤, R2면 epoch 1로)은 epoch 1 끝이 cosine 가운데라 H3m 끝 값과 조건이 달라 바꿨습니다(설계자 지적, S1 승인).

## 4. 자원·예산

- GPU: A100 > L4(14B H8이 A100을 먼저 가져가면 L4). T4는 쓰지 않습니다(bf16 학습 전제, sm < 8이면 멈춤).
- **GPU 합 20시간 안**(모든 VM의 VM_START ~ 세션 종료). VM마다 `STOP_H = min(3.7, 20 − T − 0.1)`(T = 앞 VM들의 합). 새 VM은 20 − T < 0.5시간이면 잡지 않습니다.
- 예상(추정): R9b A100 nf4 Stage 2가 0.465초/스텝(checkpointing 켬)이었습니다. bf16은 역양자화가 없고 P5(checkpointing 끔)도 있어 0.30 ~ 0.45초/스텝으로 봅니다 → Stage 1 57,738스텝 4.8 ~ 7.2시간 + 곡선 16점 + Stage 2 5 fold 약 0.4시간 + 예측 + VM 준비 → **A100이면 약 6 ~ 9시간, VM 2 ~ 3개**. L4는 nf4 1.613초/스텝이었으므로 bf16 약 1.1 ~ 1.4초/스텝 → Stage 1만 18 ~ 22시간이라 20시간을 넘을 수 있습니다.
- `== H9 BUDGET WARN ==`가 나오면 요청자가 S1에 status "결정 요청: …"을 보냅니다. **기본값: epoch 1 체크포인트로 Stage 2**(다음 VM부터 `H9_STOP_AFTER_EP1=1`).

## 5. 점검

- T0 베이스 sha256(R9b와 같음), T1 fold, **T2 Linear4bit 0·LoRA 72·학습 파라미터 8,241,170·몸통 bf16**, T3 230,950행, T5 토큰, **T4 Stage 1 스텝 = 2 × 28,869 = 57,738**(R1·R2로 멈추면 멈춘 스텝을 기록), T6 bf16 autocast·GradScaler 없음, T7 탐침(상한 = GPU × 0.85), T8 로짓 NaN/inf 0, T9 fp16 일치(기록만).
- "H9 설정" 줄: Stage 1 2 epoch, 곡선 16점, 양자화 끔, lr 2e-4 / 5e-5, 시드 42, fold 0~4, 상한 없음 — 다르면 멈춤.
- CPU smoke(작은 무작위 Qwen3, 실제 토크나이저, Stage 1 행을 줄임): (a) 2 epoch Stage 1 곡선 16점·한 번의 cosine, (b) VM 시간 멈춤 → 이어 하기에서 배치 해시 같음·스텝 이어짐, (c) 배치 해시가 다르면 멈춤, (d) R1·R2 결정 줄이 나와도 학습이 이어지고 끝 가중치를 씀, 안 나오는 경우, (e) `H9_STOP_AFTER_EP1`, (f) Stage 2 fold 멈춤·이어 하기, OOF 키·모양, (g) T9 경로, (h) 탐침 6후보 규칙(가짜 값).

## 6. 판정 (결과 전 고정, 판정은 S1)

평가는 서버 CPU에서 `tools/eval/ntl_eval.py`(expq):

- **E1 교체(판정)**: `--cand H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof --mode replace --slot lora --save …` → spec_v15 규칙(사용자 U1 "그대로"): SK Δ ≥ +0.007 그리고 95% 구간 아래 끝 > 0이면 **채택 후보**, 0 < Δ < +0.007 또는 아래 끝 ≤ 0이면 **묶음 후보**, Δ ≤ 0이면 **기각**. 작은 묶음 경로 Δ도 적음. 사용자 U2: 주 분기 강화 후보는 하루 3회까지 LB로 확인(제출은 S1 몫, 이 세션은 제출하지 않음).
- E2 더하기: `--mode add --w 0.1,0.2,0.3 --take lora`.
- E3 S1의 판독기 앙상블 모드(`analysis_v15/E1_reader_ensemble`, `tools/eval`에 들어가 있으면 그 명령 그대로 4B v9 + H9). 없으면 "없음"으로 적음.
- **E4 H9 − H3m 짝 차이**: (a) 단독 OOF BA(2,699행) 차와 프롬프트 150개 paired bootstrap, (b) H3m(`out/v15/H3/oof.npz`, 시드 42) 교체를 같은 명령으로 다시 돌려 `--save` 두 개의 SK 짝 차이(`analysis_v15/R6_8b_seed3/pair2.py` 계산).
- 기록만: Stage 1 곡선 16점 대 H3m 8점(같은 epoch 비율), fold별 BA, T9 fp16 일치율.

## 7. 산출물·보고·삭제

- `out/v15/H9/`: `ntl_lora_v15h9_oof.npz`(oof, test, y, fold, ids, test_ids, labels), fold 어댑터 `ntl_lora_v15h9_fold{0..4}_s42.pt`, `ntl_lora_v15h9_stage1.pt`(Stage 2가 쓴 것), `ntl_lora_v15h9_stage1_ep1.pt`, `h9_stage1_choice.json`, `ntl_lora_v15h9_stage1_val.jsonl`(곡선), `probe.json`, `h9_gpu.json`, `h9_fp16_check.npz`, `H9.log`, `vmlogs/`.
- 외부 가중치: `Qwen/Qwen3-8B-Base` 공식 원본(revision 49e3418f, sha256 확인)만. 남이 학습한 가중치·어댑터 없음.
- S1 status: 시작(첫 VM의 탐침·시간 예상), epoch 1 끝(R1 결과), 끝. 끝에 worker_done.
- 삭제(판정 입력 뒤): smoke 폴더, 작업 폴더(`work/`), `.tmp/`, Stage 1 이어 하기 체크포인트(`ntl_lora_v15h9_stage1_ckpt.pt`). 남김: 위 산출물 전부. result.md에 "삭제함" 줄.

## 8. R9b 정리 (S1 같은 지시)

A100에서 도는 R9b SEEDS는 이 실험의 S4 요청서가 들어갈 때까지 둡니다. 끝난 시드의 OOF(`out/v15/R9b/ntl_lora_v15r9b_s*_oof.npz`)만 남겨 보고하고 **판정(평가)은 하지 않습니다**(`analysis_v15/R9b_h3m_seed3/result.md`).

## 8.1 실행 기록 (결과 아님)

- 코드 커밋: `make_h9_run.py`·`smoke_cpu.py`·`run_smoke.sh`·`colab/`. CPU smoke 1회차(`logs/smoke_cpu_try1_t6.log`)는 T6 점검이 checkpointing 켬을 요구해 P5(끔)에서 멈춤 → T6을 "탐침이 고른 대로"로 고침, smoke Stage 1을 24 → 16스텝으로 줄임. 2회차 `logs/smoke_cpu.log`.
- 2회차 smoke가 도는 동안 요청서를 보냄(S1 msg_8b31f2489dd5). 그 뒤 고친 것: `h9_stage1_choice.json` 사유 문구 한 줄("끝까지(R1·R2 안 걸림)" → "끝까지 학습(R1·R2는 결정 요청 줄만, 학습 계속)"). 실행 사본은 smoke판과 이 한 줄만 다름.
- VM 1 (Colab L4, A100은 H8이 먼저 잡아 "Allocation refused (precondition failed)" 2회): 06:28:08 ~ 06:37:14 **0.1517시간**. H9 설정·T0·T3·T7 통과 직후 사용자 "Colab 한 세션" 제한(S1 msg_f11d701b46ea)으로 멈춤. 체크포인트 없음 → 다음 VM은 처음부터, `H9_GPU_USED_H=0.1517`. 로그 `out/v15/H9/H9_1796506088.log`. H8 다음 순서로 대기.
- CPU smoke 2회차(`logs/smoke_cpu.log`, 커밋 b8e442e판)는 expq 1.5시간 제한에 C(T9 fold 4)에서 끊김: A·B 17개 통과, C는 로그로 Stage 1·fold 0·1 읽기만, fold 2~4 학습, OOF 합치기, T9 fold 0~3(1순위 일치 0.994 ~ 1.000) 확인. 남은 C 끝·V·D·E·F는 2부(`run_smoke2.sh`, `logs/smoke_cpu_part2.log`)로. 고친 것: T9가 CPU 점검에서만 fold마다 앞 `H9_CPU_FP16_ROWS`행(GPU는 전체).
- CPU smoke 2부(`logs/smoke_cpu_part2.log`, 커밋 68b158f판): **통과**. C2(fold 0~4 읽기만, OOF 키 = H3m oof.npz, T9 fold 5개 + 전체 줄, 끝 표시), V(VM 시간 멈춤), D(배치 해시 다름 → 멈춤), E(H9_STOP_AFTER_EP1 → 스텝 8에서 멈추고 epoch 1 가중치로 Stage 2), F(epoch 1 지난 뒤 H9_STOP_AFTER_EP1 → Stage 1 없이 epoch 1 가중치). 1부(A·B 17개 + C 로그)와 합쳐 설계 5장 (a)~(h) 모두 확인.
  (expq는 이 2부를 "failed"로 표시함: 사유가 로그의 Traceback뿐인데, 이는 D(배치 해시 다름 → 멈춤)가 일부러 낸 것. 종료 코드 0, "### H9 SMOKE 통과".)
- VM 1(L4)에서 멈추기 전에 확인된 GPU 경로: T0 sha256, T1, **T2 Linear4bit 0 / LoRA 72 / 학습 파라미터 8,241,170**(bf16 몸통 읽기), T3 230,950행(행 md5 58d29eed…), T5, T7 L4 22.03GiB·탐침 상한 18.73GiB, H9 설정 True, 탐침 6후보 시작. 판: torch 2.14.1+cu130, transformers 5.24.0, numpy 2.4.6.
- VM 2 (Colab **A100 40GB**, 첫 시도): 08:46:50 ~ 12:25:49 **3.6497시간**. 탐침 P5(8x1, checkpointing 끔, 0.258 s/스텝, 29.1GiB) → 실측 0.305초/스텝. Stage 1 처음부터 40,783/57,738스텝, epoch 1 끝 fold 0 BA 0.5296 / 손실 1.2954 (R1 안 걸림), epoch 1 가중치 md5 a0e4b656…. 마지막 체크포인트 40783 받음(RESUME OK) 뒤 세션 종료. 누적 GPU T = 3.8014시간.
- VM 3 (Colab **L4**, A100 2회 "Bad Gateway"): 12:34:49 ~ 16:13:30 **3.6447시간**. 40,783에서 이어 하기(배치 해시 같음), L4 상한 18.73GiB라 checkpointing 켬(8x1 그대로, 최대 10.46GiB), 1.587초/스텝(A100의 5.2배). epoch 2 중간(43,304) 손실 1.2180 / BA 0.5537 → R2 안 걸림. 48,629에서 멈춤(RESUME OK). S1: L4로 계속, 다음 VM부터 A100 두 번 먼저(msg_d16e27c16cdb). 누적 GPU T = 7.4461시간.
- VM 4 (Colab **A100 40GB**): 16:37:16 ~ 17:49:53(받기 확인) **1.2103시간**. 48,629에서 이어 하기(배치 해시 같음), 탐침 P5(checkpointing 끔), 0.301초/스텝. Stage 1 끝 57,738스텝(건너뜀 0) 검증 손실 1.1426 / BA 0.5815, Stage 2 fold 0~4(각 2.95분, 0.31초/스텝), T9, `== H9 TRAIN DONE ==` 17:49. OOF md5 4475e068… 받기 확인 뒤 S4에 "H9 끝, 세션 넘겨도 됨"(msg_d6743aeab849) → 같은 VM에서 H11로. 누적 GPU T = 8.6564시간.
