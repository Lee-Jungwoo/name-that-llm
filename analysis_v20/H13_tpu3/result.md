# v20-H13 결과(빌드): TPU3 q14v5 칸(Qwen3-14B-Base 앞 24층) 2칩 나누기 — 빌드·CPU 점검, push 준비(push 안 함, S1이 R59대로)

작성: T1 "실험 v20-H13" (task_ce889d5a9d44, 자기 dispatch ctx_06d97a2cc8fc), 2026-12-11 KST. design **cf27694**(결과 전), 빌드 **52ae34a**, budget_5w 4장 **7f4b393**.
판정 제안: **빌드 PASS, push 대기**(나누기 일치 PASS: SPMD vs 나누지 않은 판 1.19e-06 / 2.38e-06, 문턱 1e-2 → 대체 판(판 22 ll8v5·q8v5)은 짓지 않음). 학습 결과(OOF Δ)는 TPU 커널이 돈 뒤에 나옵니다. 관문은 design 7장 그대로입니다(tpul24 OOF ≥ 0.600 → TPU2 COMPLETE 30분 안 push / < 0.580·실패 → 안 냄 / 사이 → S1, 기본 안 냄).

## 1. 나누기 방식 (design 3장)
- **torch_xla SPMD, 메시 (4 데이터, 2 모델), 프로세스 1개**(`src/ntl_spmd.py`, 새로 씀). 나누기는 파라미터 주석뿐입니다(q·k·v·gate·up 몸통·LoRA B → 출력 축 'model', o·down 몸통·LoRA A → 입력 축 'model', 임베딩 → 어휘 축 'model', 나머지 복제; 입력 ids·mask → 'data'). 몸통은 **파라미터 하나씩** 장치에 올리고 바로 주석을 답니다(전체 `.to()`는 SPMD에서 칩마다 17.4GB 복제 → OOM).
- 고른 까닭: GSPMD 나누기는 값을 바꾸지 않으므로(메모리·속도만) 일치 위험이 내가 고친 학습 고리에만 남고, 그것은 CPU에서 TPU2 코드와 직접 비교됩니다. 데이터 축 기울기 평균은 컴파일러가 넣어서 손 all-reduce·rendezvous가 없습니다. 층 나누기 × 데이터 병렬 4묶음은 프로세스 사이 p2p API가 없고, 칩 2개짜리 프로세스 4개를 v5e-8(2×4)에 띄우는 `TPU_CHIPS_PER_PROCESS_BOUNDS` 조합을 실측 없이 맞춰야 합니다.
- **stage 1** = TPU2 `ntl_dp.py` 수학: BandSampler(같은 seed) 15행 조각 8개를 한 배치 120행으로 이어 붙이고(데이터 묶음마다 30행), 조각마다 TPU2 손실(centered A 행렬은 조각 안 묶음만) → 8조각 평균(= rank 평균). lr × 2, 1 epoch 1,299 step, 점검 4번. 재시도: 조각 9행(전역 72).
- **stage 2** = TPU2 `ntl_tpu.py` 6일을 **차례로** 8칩 전부에서: 배치 15행(GroupSampler, 같은 seed) + 가중치 0 덧댐 1행 = 16행. 몸통은 한 번만 올리고, 일마다 LoRA·머리를 stage 1 가중치로 되돌림(`cl6_load.load_state`) + 새 옵티마이저. 끝에 held-out 점검 → A 꼴 폴더 + 원 `.pt` + `job_<f>.npz`(TPU2 꼴).
- **A 꼴(keep 27)**: A Av20c 셀 26 q14v5 줄은 `keep 27, layers [2..24], max_len 384, eos 없음, no_final_norm 없음`(cpu_test가 원문에서 확인). 학습은 END 24 + final norm 끔(hs[24] = 층 23 출력)이고, 내보낸 어댑터는 0 ~ 23층 LoRA만 가집니다(키 336 = 24 × 7 × 2).
- **베이스 읽기**: Kaggle Model `qwen-lm/qwen-3/Transformers/14b-base/1`(8 shard, 2025-04-28 판 = A 판)에서 0 ~ 23층 + 임베딩이 든 shard만 임시 디스크에 복사하고 index를 그 키로 줄여 바로 적재합니다. HF `Qwen/Qwen3-14B-Base` index로 셈하면 shard 1 ~ 5(19.7GB)이고, final norm(shard 8)은 쓰지 않아 뺍니다. 자르기 저장 단계(TPU2 17GB)는 없습니다.
- 큐(`src/main_queue.py`, 새로 씀): run마다 `ntl_spmd.py` 프로세스 하나(1차 조각 15 → 2차 조각 9; 이미 끝난 stage 1·일은 건너뜀). q14v5 → q14v5e2(남은 ≥ 2h, epoch = min(2, 맞춤), 맞춤 < 0.3이면 건너뜀). `TIME_LIMIT_H 8.3`.

## 2. CPU 시험 길 (`cpu_test.py` → `logs/cpu_test.log`, 노트북 셀 로그 `logs/cpu_test_notebook.log`)
작은 Qwen3(30층, hidden 32, 머리 4·kv 2, 진짜 Qwen3-14B-Base 토크나이저, bf16, 60KB shard 11개 + index)로 노트북 셀 전부를 돌렸습니다. QUICK, train 100행, 풀 720행, `REQUIRE_XLA 0`, backend cpu(나누지 않은 같은 코드). 두 run 모두 6 / 6일 done이고 약 0.07h 걸렸습니다.
| 점검 | q14v5 | q14v5e2 |
|---|---|---|
| (a) A 폴더 6개 + 원 `.pt` 6개 | PASS | PASS |
| (b) A `l24_predict` 원문(fp32로 바꿈, **keep 27**) vs 학습 코드 stage 2 held-out, 최대 \|Δlog p\| / argmax | **9.54e-07** / 100 % | **9.54e-07** / 100 % |
| (c) A 원문(fp16) | 2.22e-03 | 1.86e-03 |
| (d) 6어댑터 + groups(centered) + train_texts 유한 | PASS | PASS |
| (e) meta.json 라벨 = A LABELS / (f) 키 336(0 ~ 23층)·heads 20 | PASS | PASS |
| (g) 대조: keep 24(hs[24]에 final norm)면 달라짐 / keep 24 + no_final_norm은 같음 | 1.66e-01 / 7.15e-07 | 1.78e-01 / 9.54e-07 |
| (h) stage 1 점검 4번, 8조각 × 15, meta에 stage 1 정보 | PASS | PASS |
- (i) shard 고르기: 원본 11파일 332텐서 → 9파일 265텐서(0 ~ 23층 + 임베딩) PASS. q14v5e2 init = `stage1/q14v5_s1.pt` PASS. → **CPU TEST PASS**.

## 3. 일치 시험 (design 9장 실패 기준)
### 3.1 내 학습 고리 = TPU2 수학 (로컬, `equiv_test.py --mode tpu2` → `logs/equiv_tpu2.log`)
fp32, LoRA dropout 0, 같은 seed·같은 행(풀 720행, train 100행, stage 1 2 epoch = 12 step, stage 2 6일).
| 비교 | stage 1 점검 4번 최대 \|Δlog p\| | stage 2 held-out 5 fold | full 일 LoRA 인자 |
|---|---|---|---|
| (b) `ntl_spmd.py` backend cpu vs (c) TPU2 코드 그대로(`ntl_dp.py single accum 8` → `ntl_tpu.py` 6일) | **9.54e-07** | **9.54e-07** | 1.37e-06 |
| 민감도: stage 1 첫 점검 → 끝 점검 | 1.21 | | |
→ **PASS**(문턱 1e-2). 조각 이어 붙이기·조각별 손실 평균·덧댐 행·일마다 되돌리기가 TPU2와 같은 값을 냅니다.

### 3.2 SPMD 나눈 판 = 나누지 않은 판 (Kaggle CPU 커널 `ntl-v20-h13-xlacpu`, expq, 쿼터 0)
Kaggle CPU 이미지(Python 3.13)에 torch 2.8.0 + **torch_xla 2.8.0**(Kaggle TPU 이미지 torch 2.8.0과 같은 판)을 깔았습니다. `PJRT_DEVICE=CPU`, **`CPU_NUM_DEVICES=8`**에서 `xr.use_spmd()` 장치 수가 **8**이었습니다(첫 후보로 바로 됨). 출력: `out/v20/H13/xlacpu_out/`(`xlacpu_report.json`, `main_all.log`, `equiv_spmd.log`, `work_logs/`). 커널 1h 51m, 쿼터 0.
- **노트북 셀 전부(bf16, QUICK, 작은 Qwen3 30층, 길이 통 64·128)**: `devices 8, mesh 4x2 (data x model) | 337 tensors split`. 두 run 모두 stage 1(8조각 × 15 = 전역 120, 데이터 묶음마다 30행) → stage 2 6일 차례로 → A 꼴 폴더 12개 → 결과 셀 `oof.npz`. main exit 0, Traceback 없음. 점검 8개 모두 PASS(`== XLACPU PASS`): 장치 8, exit 0, 메시 4×2, 나뉜 텐서 > 0, A 폴더, oof, Traceback 없음, 나누기 일치.
- **나누기 일치(design 9장 실패 기준, fp32·dropout 0, 풀 360행·train 50행, stage 1 2 epoch = 6 step, stage 2 6일)**:
| 비교 | stage 1 점검 4번 최대 \|Δlog p\| | stage 2 held-out 5 fold | full 일 LoRA 인자 |
|---|---|---|---|
| (a) `ntl_spmd.py` backend **spmd**(메시 4×2, 가상 장치 8) vs (b) backend cpu(나누지 않음) | **1.19e-06** | **2.38e-06** | 2.40e-06 |
| 민감도: stage 1 첫 점검 → 끝 점검 | 0.769 | | |
→ **PASS**(문턱 1e-2). 3.1과 묶으면 **SPMD 나눈 판 = 나누지 않은 판 = TPU2 코드 수학**입니다. design 9장의 대체 판(판 22 데이터 ll8v5·q8v5)은 짓지 않습니다.
- 컴파일 계수 관찰: `CompileTime` 수가 stage 2 일마다 약 336씩 늘었습니다(2,192까지). "Compilation Analysis"(그래프 컴파일 원인) 줄은 f0 뒤로 없습니다. 그래서 그래프 캐시는 맞고, 늘어난 수는 나뉜 LoRA 텐서 168개를 호스트로 모을 때(`state_of`·`export_a`, 일마다 2번) 생기는 작은 모음 계산으로 봅니다(추정). TPU에서 일마다 수 초로 추정하고, stage 1 가드 창(step 120 ~ 300)에는 호스트 이동이 없어 가드에 걸리지 않습니다. stage 1은 step 2 뒤로 새 컴파일 0(3 → 3)이었습니다.
- 한계: PJRT CPU는 칩 메모리 조회가 안 됩니다(`chip memory n/a`, 코드는 예외를 잡음). 칩당 메모리·14B 컴파일 시간·장치 사이 통신 속도는 TPU 실행이 첫 실측입니다.

## 4. 판 22 정리판 (design 4장, 정보만 — 쓸지는 S1; `pool22_count.py` → `logs/pool22_count.log`, CPU 1분 55초)
- 로컬 `out/v20/T/pool22/ntl_open_pool.parquet` 348,023행에 cosmorin 규칙을 그대로 적용했습니다. ① `flag_kb_proxy_after_ruling` 22,941 · `flag_train_prompt_regen` 0 · served-model 불일치 1,665 → 합 24,606 뺌 → **323,417** → ② filter A(fable × `abdullah1afify/ntl-generations`) 989 뺌 → 322,428 → ③ filter B(TF-IDF cos ≥ 0.3) 1,063 뺌 → **321,365**. cosmorin 노트북 숫자(323,417 → 321,365)와 같습니다.
- 우리 거르개(train·test 글 키 겹침, 빈 글, 18클래스 밖, 키 중복): 모두 0 → **321,365행(넣은 판)**.
- **R52 대조**: ystsuji(`ystsuji/ntl-stage1-pool-union-meta`) 행 중 `openai_codex` 34,517 + `claude_code_cli` 14,930 = 49,447행을 뺀 판 = **271,918행(R52 기본)**. 뺀 행은 claude 5클래스 약 3,000씩과 gpt-5.6-luna·sol·terra·gpt-6-astra 8,126 ~ 9,337입니다. 넣은 판을 쓰려면 뺀 판과의 대조 run이 있어야 합니다.
- TPU2 데이터(판 20 거르개 155,836행)와 키 겹침: 154,100행(98.9 %)이 뺀 판 안에 있습니다. 뺀 판은 TPU2의 **1.74배**이고, 클래스 최소는 qwen3.8-max 4,805행입니다.
- 주의: cosmorin 규칙은 옛 `flag_kb_proxy` 깃발 대신 `flag_kb_proxy_after_ruling`을 씁니다. 그래서 TPU2가 뺀 옛 kb_proxy 행 중 **65,765행이 뺀 판에 남습니다**. TPU2(옛 깃발로 89,750행 뺌)와 거르는 기준이 다르다는 점을 S1 결정 재료로 적습니다.

## 5. 시간 셈 (design 6장, 추정; tpul24·TPU2 실측이 나오면 다시 셈)
| 단계 | 전역 28.6 rows/s | 반 속도 14.3 rows/s |
|---|---|---|
| 준비(shard 5개 19.7GB 복사, 토큰화 158k, 장치 올리기) | 0.6h | 0.6h |
| 컴파일(stage 1 통 8 + 점검 + stage 2 통 8) | 0.5h | 1.0h |
| q14v5 stage 1: 155,836행 = 1,299 step × 120 | 1.51h | 3.03h |
| q14v5 stage 2 ×6 차례로 | 0.44h | 0.87h |
| q14v5e2(남은 ≥ 2h, 맞춤) + stage 2 | 2.0 epoch 3.02 + 0.44h | 0.36 epoch 1.08 + 0.87h |
| 결과 | 0.15h | 0.15h |
| **합 / 상한 8.3h** | **약 6.7h(81 %)** | **약 7.6h(91 %)** |
- 근거: cl6b2 실측 Llama-3B 19층(비임베딩 1.91B) 19.8 rows/s/칩 → 계산량 비례로 Qwen3-14B 24층(7.93B) 4.8 rows/s/칩, 텐서 나누기 통신 효율 0.75(추정).
- 칩당 메모리(추정): 몸통 7.9 + 임베딩 0.8 + LoRA·Adam 0.6 + checkpoint 층 입력 2.8 + 재계산 1.5 ≈ **13.6GB / 16.9GB**(재시도 12.0GB, stage 2 9.5GB). TPU 실행이 첫 실측입니다.

## 6. push 준비 (이 T1은 push 안 함)
- 커널 폴더 **`analysis_v20/H13_tpu3/kernel_tpu3/`**(`build_kernel.py`), 슬러그 **`blkbeansoymilk/ntl-v20-h13-tpu3`**, TpuV5E8, internet 켬, 입력 = 대회 + `blkbeansoymilk/ntl-v20h12-data` + Kaggle Model `qwen-lm/qwen-3/Transformers/14b-base/1`. `kernel_sources` 없음, 남이 학습한 가중치 없음.
- 지금 커널 바이트: `kernel_tpu3/ntl-v20-h13-tpu3.ipynb` sha256 `35de8162a5962317…`(--time-limit-h 8.3).
- S1이 관문(design 7장)대로 TPU2 COMPLETE 30분 안에 내는 한 줄(`TL` = min(8.3, `kaggle quota` TPU 남은 h − 0.3)):
```
python3 analysis_v20/H13_tpu3/build_kernel.py --time-limit-h $TL && .venv/bin/kaggle kernels push -p analysis_v20/H13_tpu3/kernel_tpu3
```
- 끝난 뒤: `df -h .` → `kaggle kernels output blkbeansoymilk/ntl-v20-h13-tpu3 -p out/v20/H13/run`(약 3.8GB, 추정) → run마다 `.venv/bin/python -I analysis_v20/H13_tpu3/judge_h13.py q14v5 out/v20/H13/run/ntl_h13_tpu/q14v5/oof.npz --vs out/v20/H12/run/ntl_h12_tpu/q8v5/oof.npz`(q14v5e2도) → "판정 입력" 줄. 문턱은 design 8장 그대로입니다.
- `judge_h13.py`: 기준 = 공개 q14v5 B0 정직 OOF `out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz`(0.6346, B0 fold 대조 assert). CPU 시험 `oof.npz`(100행)로 돌려 꼴만 확인했습니다(Δ는 작은 몸통이라 의미 없음).
- TPU에서만 볼 수 있는 위험: 칩당 메모리(추정 13.6GB), 14B SPMD 컴파일 시간, 파라미터별 주석 달기 시간(17.4GB 호스트 왕복 가능성, 수 분 추정), 임시 디스크(shard 19.7GB). 1차가 OOM이면 2차(조각 9)로 자동 재시도합니다.

## 7. 쓴 것·안 한 것
- GPU 0, TPU 0, 제출 0. CPU: 로컬 시험 약 0.3h(CPU 시험 0.1h + 일치 시험 0.1h + 판 22 셈 0.03h), Kaggle CPU 커널 1h 51m(쿼터 0, expq `v20_h13_xlacpu`).
- 14B 가중치는 받지 않았습니다(config·index 40KB만 HF에서 받음).
- 로컬 CPU 시험은 expq 없이 직접 돌렸습니다(H12와 같음, 3코어 약 0.2h — PROTOCOL "1GB·5분·1코어" 기준보다 큼, 기록만). 판 22 셈은 expq(`v20_h13_pool22`)로 돌렸습니다.
- 이 서버는 aarch64라 torch_xla 휠이 없어 XLA 길은 Kaggle CPU에서만 봤습니다.

## 삭제함
- CPU 시험 산출물 scratchpad `cpu1/`(89 MB: 작은 모델·A 꼴 폴더·체크포인트). 로그는 `logs/`에 옮겨 둠.
- Kaggle CPU 점검 출력 중 작은 모델 A 꼴 폴더 `out/v20/H13/xlacpu_out/ntl_h13_weights/`(21 MB), `__pycache__`. 남김: 보고·로그·`ntl_h13_tpu/`(oof·npz 256 KB).
