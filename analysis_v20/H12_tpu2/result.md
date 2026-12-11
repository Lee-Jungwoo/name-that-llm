# v20-H12 결과(빌드): TPU2 "세션 꽉 채우기" — 빌드·CPU 점검 PASS, 데이터 병렬 일치 9.5e-07, push 준비 끝(push 안 함, S1이 tpul24 판정 뒤)

작성: T1 "실험 v20-H12" (task_6307e5bead81, 자기 dispatch ctx_3ec750ca9964), 2026-12-11 KST. design **7f56087**(결과 전), budget_5w 4장 **5f1b3d4**.
판정 제안: **빌드 PASS, push 대기**. 학습 결과(OOF Δ)는 TPU 커널이 돈 뒤에 나옵니다. push 문턱은 design 6장 그대로입니다(tpul24 OOF ≥ 0.600 또는 PASS → push / < 0.580·실패 → 안 냄 / 사이 → S1, 기본 안 냄).

## 1. 데이터 (`make_pool.py` → `logs/make_pool.log`)
- Open Pool 판 20(sha256 `135ab360…`, 245,586행)에서 `flag_kb_proxy` 89,750행을 뺐습니다. `flag_train_prompt_regen`은 0행, train·test 글 키 겹침도 0행이었습니다. 빈 글·키 중복을 빼고 **155,836행**을 얻었습니다(design 셈과 같음).
- tpul24 풀 77,820행은 **전부** 이 안에 있습니다(77,820 / 77,820). 데이터는 tpul24의 2.0배입니다.
- 클래스: gemini-3.8-flash 20,016 … qwen3.8-max 4,268. 프롬프트 묶음 41,748개(≥ 2행 묶음 27,860개 / 141,948행), 가장 큰 묶음 3,414행. ystsuji 0행.
- 비공개 새 데이터셋 **`blkbeansoymilk/ntl-v20h12-data`**(`logs/upload_data.log`, 10:36 ready): `pool_h12.parquet` sha256 `52b4e4b7e6552fa5…`(87.0 MB), `fold_B0.csv` sha256 `d975679e…`(tpul24와 같은 바이트, train 글 없음).

## 2. 빌드 (design 3장)
바탕은 tpul24 코드(`analysis_v20/H11_tpul24/src`)입니다. 복사해서 고쳤고 H11 폴더는 건드리지 않았습니다.
- **`src/ntl_dp.py`(새로 씀)**: stage 1을 한 번만 돕니다.
  - backend `xla`: `torch_xla.launch`로 칩마다 프로세스 1개를 띄웁니다. 기울기는 `xm.reduce_gradients`(rank 평균)로 모읍니다. 시작 때 학습 파라미터를 `xm.collective_broadcast`로 맞추고, 실패하면 같은 seed 초기값으로 갑니다.
  - backend `gloo`: CPU 시험용으로 같은 코드 길을 씁니다. backend `single`: 칩 하나에서 전역 배치를 기울기 누적으로 돕니다.
  - 모든 rank가 같은 seed로 **같은 전역 배치**(rank × 15행)를 뽑습니다. 배치는 길이 띠 하나에서 뽑습니다. 띠는 그 묶음 가중치 몫의 확률로 고르고, 띠 안에서는 레시피 가중치를 그대로 씁니다. 그래서 묶음마다 뽑힐 확률은 LoRA24 GroupSampler와 같고, 패딩은 적습니다. 길이 통은 전역 배치 최댓값을 씁니다. 따라서 모든 rank가 같은 모양, 같은 그래프를 돕니다.
  - 재컴파일 가드(step 120 ~ 300)와 시간 멈춤(10 step마다)은 `xm.mesh_reduce`로 모든 rank가 같이 판단합니다.
  - stage 1 점검은 4번이고, 2,699행 전부를 rank별로 나눠 예측한 뒤 rank 0이 모읍니다. 끝나면 rank 0이 `<run>_s1.npz`, `stage1/<run>_s1.pt`, `runs/<run>_s1_done.json`(rows/s 포함)을 씁니다.
- **`src/ntl_tpu.py`**: 일 이름은 `<run>:<fold>`입니다. stage 1은 돌리지 않고 공유 가중치를 `cl6_load.load_state`로 읽은 뒤 stage 2만 돕니다(tpul24와 같은 lr·배치·export). 출력 폴더는 run마다 따로 둡니다(`ntl_h12_weights/<run>/<A 이름>_fK`).
- **`src/main_queue.py`(새로 씀)**: run마다 stage 1 DP → stage 2 6일(칩마다 1일) 순서로 돕니다.
  - 순서는 q8v5 → ll8v5(남은 시간 ≥ 3h) → q8v5e2(≥ 1.5h)입니다. 뒤 run의 epoch는 q8v5 실측 속도 × slow(ll8v5 1.15)로 남은 시간에 맞춥니다(design 3.5).
  - stage 1 실패 대비: 1차 BS 15 → 2차 BS 9 → 3차 칩 하나(`single`, 시간에 맞춘 epoch). 재컴파일 가드로 멈추면 다시 하지 않습니다.
  - ll8v5 모델 준비는 q8v5 학습 중에 호스트에서 합니다(`PREP_AHEAD 2`).
- **`src/main_prep.py`**: 두 모델(Kaggle `qwen-lm/qwen-3/Transformers/8b-base/1`, `alexchilton/llama-3-1-8b-base/Transformers/default/1` = A와 같은 바이트; 없으면 HF `Qwen/Qwen3-8B-Base`·`unsloth/Meta-Llama-3.1-8B`), RUNS 표, `POOL_PER_CLASS None`(전부), DP lr × 2(q8v5e2 × 1), stage 2 = 레시피 × 0.5(= tpul24).
- `src/main_results.py`: run마다 stage 1(2,699행) / stage 2 OOF BA를 찍고, 기준(q8v5 0.6142, ll8v5 0.5968)을 적은 뒤 `<run>/oof.npz`를 냅니다(tpul24 꼴 그대로라 `judge_h12.py`가 바로 읽음).
- 커널 폴더 **`analysis_v20/H12_tpu2/kernel_tpu2/`**(`build_kernel.py`), 슬러그 **`blkbeansoymilk/ntl-v20-h12-tpu2`**, TpuV5E8, internet 켬, 입력 = 대회 + `ntl-v20h12-data` + 모델 2개. `kernel_sources` 없음, 남이 학습한 가중치 없음.

## 3. CPU 시험 길 (`cpu_test.py` → `logs/cpu_test.log`; 노트북 셀 로그 `logs/cpu_test_run1_notebook.log`)
작은 Qwen3·작은 Llama(26층, hidden 32, 진짜 Qwen3·Llama-3.1 토크나이저, bf16 저장)로 노트북 셀 전부를 돌렸습니다. 설정은 QUICK, train 100행, 풀 360행, `REQUIRE_XLA 0`, stage 1 = gloo world 2입니다. 세 run 모두 끝났습니다(0.45h, 18 / 18일 done, failed 0, skipped 0).
| 점검 | q8v5 | ll8v5 | q8v5e2 |
|---|---|---|---|
| (a) A 폴더 6개 + 원 `.pt` 6개 | PASS | PASS | PASS |
| (b) A `l24_predict` 원문(fp32로 바꿈) vs 학습 코드 stage 2 held-out, 최대 \|Δlog p\| / argmax | **9.54e-07** / 100 % | **9.54e-07** / 100 % | **9.54e-07** / 100 % |
| (c) A 원문(fp16) | 3.56e-03 | 1.48e-03 | 1.72e-03 |
| (d) 6어댑터 + groups(centered) + train_texts(gaussian) 유한 | PASS | PASS | PASS |
| (e) meta.json 라벨 = A LABELS / (f) 키 336·heads 20 | PASS | PASS | PASS |
| (g) 대조: `no_final_norm`이면 달라짐 | 0.17 | PASS | PASS |
| (h) stage 1 DP 점검 4번(world 2, 100행), meta에 stage 1 정보 | PASS | PASS | PASS |
- **시간 맞춤 갈래**(QUICK 강제 끔, `H12_QUICK_FORCE=0`, 상한 3.6h, run q8v5·ll8v5; `logs/cpu_test_fit_notebook.log`): q8v5 끝(0.12h) 뒤 `PLAN ll8v5: 3.33 h left, stage 1 1.000 epochs (0.04 h/epoch from q8v5 x 1.15), stage 2 about 0.08 h`가 찍혔고 ll8v5 6 / 6일이 done이었습니다. 맞춤 길(MEAS 속도 → epoch, stage 1 멈춤 시각)이 실제로 돕니다. 이 판의 비교 단계는 q8v5e2가 없어 돌리지 않았습니다.
- q8v5e2 init = `stage1/q8v5_s1.pt`(q8v5 stage 1에서 이어 감) PASS. ll8v5는 Llama(BOS 있음) 꼴로 A 경로 일치까지 확인했습니다.
- 첫 실행의 (a)는 FAIL이었습니다. 원인은 점검 코드였습니다. 폴더 목록에 원 `*_stage2.pt` 파일이 섞였습니다. 폴더만 세고 원 `.pt` 6개를 따로 세도록 점검 코드를 고친 뒤, 비교만 다시 돌려(`--skip-run`) PASS를 얻었습니다(R55 K0류: 코드 일치 탐침의 점검 고침, 첫 로그 `logs/cpu_test_run1.log`).

## 4. 데이터 병렬 일치 (design 7장 실패 기준, `dp_equiv_test.py` → `logs/dp_equiv_test.log`)
LoRA dropout 0, fp32, 같은 seed·같은 행(풀 360행, train 100행 점검)으로 비교했습니다.
| 비교 | stage 1 끝 최대 \|Δlog p\| | 점검 4번 전부 |
|---|---|---|
| gloo world 2 vs 칩 하나 + 누적 2(전역 30행) | **9.54e-07** | 9.54e-07 |
| gloo world 4 vs 칩 하나 + 누적 4(전역 60행) | **9.54e-07** | 9.54e-07 |
| 민감도: world 2 학습 전후 | 1.36 | |
| 민감도: world 2 vs world 4(전역 배치 다름) | 1.98 | |
→ **PASS**(문턱 1e-2). 병렬을 버리는 B 판("칩마다 다른 칸")은 쓰지 않습니다. 로그의 stage 1 loss 줄은 rank 0 조각만의 평균입니다(world 4 5.8397 vs 누적 5.8519). 표시만 그렇고 학습 기울기는 전 rank 평균입니다.

## 5. torch_xla 점검 (Kaggle CPU 커널 `ntl-v20-h12-xlacpu`, expq, 쿼터 0)
Kaggle CPU 이미지(Python 3.13)에서 torch 2.8.0 + **torch_xla 2.8.0**(Kaggle TPU 이미지의 torch 2.8.0과 같은 판)·transformers 5.12.1을 깔았습니다. 그다음 PJRT_DEVICE=CPU로 TPU2 노트북의 코드 길을 작은 Qwen3로 끝까지 돌렸습니다(QUICK, 풀 180행, train 50행). 출력은 `out/v20/H12/xlacpu_out/`(`xlacpu_report.json`, `main_all.log`)입니다.
- API: `torch_xla.launch`, `xm.reduce_gradients`, `xm.mesh_reduce`, `xm.collective_broadcast` 모두 있습니다.
- **`ntl_dp.py` backend xla**: `torch_xla.launch`로 떴고, `qwen3_8b on xla:0`, init broadcast = `collective_broadcast` 성공, `torch_xla.utils.checkpoint` + bf16 autocast를 썼습니다. 12 / 12 step, 점검 4번(rendezvous·rank 0 모음), 가중치 저장까지 됐습니다. 12 step에 컴파일 11번입니다(길이 통·점검 모양을 처음 볼 때). step 10(통 320, step 2에서 본 모양)에서는 새 컴파일이 없었습니다.
- **`ntl_tpu.py` stage 2 on XLA**: 6 / 6일 done이고, 공유 stage 1 적재 → A 꼴 폴더 6개 → 결과 셀 `oof.npz`까지 나왔습니다.
- 점검 7개 모두 PASS(`== XLACPU PASS`): exit 0, 작은 모델, stage 1 xla done, A 폴더, oof, xla 장치, Traceback 없음.
- 한계: PJRT CPU는 프로세스 1개(world 1)라 **rank 사이 all-reduce·mesh_reduce 짝 맞춤은 여기서 못 봤습니다**. 그 수학은 4장 gloo 시험으로 확인했고, 실제 8칩 짝은 TPU 실행이 첫 실측입니다. 칩 메모리 조회는 CPU에서 지원되지 않아 "n/a"로 나왔습니다(코드는 예외를 잡음).
- 첫 시도(v1)는 작은 모델 셀에서 실패했습니다. 이미지의 torchaudio(torch 2.11용)가 transformers import 때 깨졌기 때문입니다. 설치 셀에서 torchaudio·torchvision을 지우고 v2로 다시 냈습니다. 커널 시간 2h 26m, 쿼터 0입니다(XLA CPU 컴파일이 느림).
- 이 점검이 뒷받침하는 시간 셈: 가드 창(step 120 ~ 300)의 새 컴파일 문턱은 5입니다. 길이 띠는 8개이고 가장 드문 띠(384, 1.4 %)가 첫 120 step에 안 나올 확률은 약 18 %(추정)입니다. 그래서 창 안 새 컴파일은 0 ~ 2개로 예상합니다.

## 6. 시간 셈 (design 4장, 추정; tpul24 실측이 나오면 다시 셈, R50 덧붙임 고침)
| 단계 | 8 rows/s/칩 | 4 rows/s/칩 |
|---|---|---|
| 준비(복사 16GB·자르기·토큰화 158k·컴파일) | 0.5h | 0.5h |
| q8v5 stage 1 DP: 155,836행 = 1,299 step × 전역 120 | 0.68h | 1.35h |
| q8v5 stage 2 ×6 병렬 | 0.35h | 0.55h |
| ll8v5(남은 ≥ 3h, 1 epoch 맞춤) | 1.2h | 2.15h → 맞춤으로 줄어듦 |
| q8v5e2(남은 ≥ 1.5h, 최대 2 epoch 맞춤) | 1.75h | 남은 시간 맞춤 |
| 결과 | 0.15h | 0.15h |
| **합 / 세션 상한 8.3h** | **약 4.6h(55 %)** | **약 8.2h(99 %)** |
- 길이 띠 배치라 패딩이 tpul24(칩마다 15행 최댓값)보다 적습니다. 그래서 8 rows/s 쪽이 될 수 있습니다(추정).
- **R58 70 %를 못 채울 수 있는 까닭(8 rows/s)**: 칩 하나(16.9GB)에 드는 A의 L24 칸은 q8v5·ll8v5뿐입니다. q14v5 앞 24층은 bf16만 16.8GB라 2칩 나누기가 필요하고, 이는 TPU3 몫입니다. q8v5e2는 2 epoch 위로 늘리지 않았습니다. 근거 없는 손잡이이고 비교 후보가 늘기 때문입니다.
- 안전 멈춤: 시간 멈춤 `TIME_LIMIT_H`(push 때 min(8.3, 남은 TPU − 0.3)), stage 1 멈춤 = 끝 − (stage 2 추정 × 1.3 + 10분). run마다 끝나면 A 꼴 폴더와 OOF가 디스크에 남습니다.

## 7. push 준비 (이 T1은 push 안 함)
- TPU 칸: `ntl-v20-h11-tpul24`가 QUEUED(04:49 push, 10:26 확인)로 잡고 있습니다. R49에 따라 12-13 04:49 전에는 지우지 않습니다.
- S1이 tpul24 판정 뒤 design 6장 문턱이 맞으면 내는 한 줄(`TL` = min(8.3, `kaggle quota` TPU 남은 h − 0.3)):
```
python3 analysis_v20/H12_tpu2/build_kernel.py --time-limit-h $TL && .venv/bin/kaggle kernels push -p analysis_v20/H12_tpu2/kernel_tpu2
```
- 지금 커널 바이트: `kernel_tpu2/ntl-v20-h12-tpu2.ipynb` sha256 `c0073f9632dffff9…`(--time-limit-h 8.3).
- 끝난 뒤: `df -h .` 확인 → `kaggle kernels output blkbeansoymilk/ntl-v20-h12-tpu2 -p out/v20/H12/run`(약 4.4GB, 추정) → run마다 `.venv/bin/python -I analysis_v20/H12_tpu2/judge_h12.py q8v5 out/v20/H12/run/ntl_h12_tpu/q8v5/oof.npz --vs out/v20/H11/run/ntl_h11_tpu/qwen3_8b/oof.npz`(ll8v5·q8v5e2도) → "판정 입력" 줄. 문턱은 design 5장 그대로입니다.
- `judge_h12.py`: 기준 q8v5 = `q8v5_oof_B0.npz`(0.6142), ll8v5 = bank `m_ll8v5`(0.5968). 실제 TPU 출력으로는 아직 돌리지 않았습니다. 출력 꼴은 tpul24 `oof.npz`와 같은 키입니다(CPU 시험 `oof.npz`로 키만 확인).

## 8. 쓴 것·안 한 것
- GPU 0, TPU 0, 제출 0. CPU: 로컬 시험 약 1.2h(QUICK 3 run 0.45h + 비교 2번 약 0.3h + 시간 맞춤 판 0.22h + 일치 시험 4판 약 0.05h + 풀·업로드), Kaggle CPU 커널 2판(v1 약 0.05h 실패, v2 2h 26m; 쿼터 0).
- 로컬 CPU 시험은 expq 없이 직접 돌렸습니다(H11과 같음, 2 ~ 4코어 약 0.5h; PROTOCOL "1GB·5분·1코어" 기준보다 큼 — 기록만).
- 안 한 것: 실제 TPU에서의 다칩 all-reduce(TPU 칸이 tpul24에 묶임). 8B 실측 속도·메모리는 tpul24 결과가 첫 실측입니다.

## 삭제함
- CPU 시험 산출물 scratchpad `cpu1/`(130 MB), `cpu2/`(115 MB): 작은 모델·A 꼴 폴더·체크포인트. 로그는 `logs/`에 옮겨 둠.
- Kaggle CPU 점검 출력 중 작은 모델 A 꼴 폴더 `out/v20/H12/xlacpu_out/ntl_h12_weights/`(11 MB), `__pycache__`, 첫 시도 출력 `out/v20/H12/xlacpu_out_try1/`(168 KB). 남김: `xlacpu_out/` 보고·로그(약 0.5 MB), `out/v20/H12/ds/`(87 MB, 데이터셋 원본·다시 낼 때 씀).
