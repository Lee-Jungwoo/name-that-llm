# v20-H16 결과(빌드): TPU warm-start 묶음 — 공개 v5 어댑터에서 A 칸 q8v5 · ll8v5 · q14v5 × (f0..f4 + full), push 준비(push 안 함, S1이 R59대로)

작성: T1 "실험 v20-H16" (task_582a9984d286, 자기 dispatch ctx_6da8df8b1a3d), 2026-12-12 KST. design **c0f05d1**(결과 전), budget_5w 4장 **1f9b199**, 빌드 커밋 **23681b8**(src = S1이 04:22 push한 v1 바이트).
판정 제안: **빌드 PASS — CPU 시험 PASS(24일 · 음성 대조) · H10 식 일치 PASS(≤ 1.8e-6), TPU 커널은 S1이 04:22 push함(v1, 이 src 그대로)**. 학습 결과(OOF Δ)는 TPU 커널 + A 꼴 확인 커널이 돈 뒤에 나옵니다. 문턱은 design 6장 그대로입니다.

## 1. 지은 것
| 파일 | 하는 일 |
|---|---|
| `src/cl6_load.py` | H13 사본 + `read_public` · `load_public`(공개 LoRA A/B → LoRALinear, END 아래 공개 키가 남으면 raise, heads 20개 → norms · plain · centred) · `export_public_form`(공개 키 순서 · dtype · config 바이트 그대로, q14v5 24 ~ 26층 42개는 공개 바이트 그대로, 우리 메타는 `h16_meta.json`) |
| `src/ntl_ws.py` | 일꾼: 몸통 한 번 적재 → 일마다 공개 `<칸>_fk` 적재 → **K0 문**(업데이트 전 fold k 예측 vs 공개 OOF, cos 중앙값 ≥ 0.999 · argmax ≥ 0.98, 못 넘으면 그 일만 멈추고 내보내지 않음) → extra 단계(추가 행 × EXTRA_EPOCHS) → official 단계(B0 fold ≠ k 대회 행 × 1) → A 꼴 내보내기. backend `xla1`(칩 하나, 8B) / `spmd`(메시 4 × 2, q14v5, H13 주석) / `cpu`(시험). 손실 비유한이면 그 일 멈춤(H10 규칙). |
| `src/main_prep.py` · `main_queue.py` · `main_results.py` | 노트북 셀: 모델 shard만 복사(index 줄임), 토큰화, run json(우선순위 q8v5 → ll8v5 → q14v5 SPMD → q8v5x2 → ll8v5x2 → q14v5x2), 칩 큐(SPMD는 8칩이 다 빌 때만, 채우기 규칙 design 4.1), 결과(run마다 K0 · 곡선 · TPU 학습 꼴 OOF `oof.npz` · `summary.json`) |
| `build_kernel.py` → `kernel_tpuws/` | TPU 노트북 + `kernel-metadata.json`(slug `blkbeansoymilk/ntl-v20-h16-tpuws`, TpuV5E8, internet 켬, 비공개, 입력 = 대회 + `blkbeansoymilk/ntl-v20h16-data` + `dhruvtibarewal/nlm-l24-adapters-v5` + 모델 3개, `kernel_sources` 없음, docker 고정 없음). 모델 · 어댑터 입력이 A(Av20c) `kernel-metadata`의 것과 같은지 assert. `--k0 cell=cos,arg`(design 3.2 bf16 여유, 바닥 0.995 / 0.90)와 `--runs`를 노트북에 구워 넣을 수 있음 |
| `build_astyle.py` → `kernel_astyle/` + `astyle_h16.py` | GPU A 꼴 fp16 확인 커널(slug `ntl-v20-h16-astyle`, T4, internet 끔, `kernel_sources` = TPU 커널). 셀 1 = A 셀 11 `pipe.py` 바이트 그대로, 몸통 = H15 `probe_q14.py` `l24_probe`(= H7 `probe_v5`, 빌드가 바이트 같음 assert, A 셀 23 `l24_predict` 옮김), 고리 = (`<칸>_fk`, B0 fold k 행) 짝 + 칸마다 공개 `<칸>_f0` × fold 0(재현 참고). 스펙 = A 셀 26 칸 줄(keep · bs · dp를 빌드가 원문에서 assert; q14v5는 A대로 dp 없음, device_map auto) |
| `judge_h16.py` | 판정: astyle npz(주, R61) 또는 TPU `oof.npz`(1차 읽기)를 ntl_eval 라벨 순서로 바꿔 공개 B0 OOF 대비 단독 BA Δ(`Base.delta` 프롬프트 paired bootstrap), fold 0 줄(R60), R54 가드 값 3개, `--vs`(astyle ↔ TPU 일치) |
| `make_data.py` · `upload_data.sh` | 비공개 데이터셋 **`blkbeansoymilk/ntl-v20h16-data`**(12-12 02:44 ready, `logs/upload_data.log`): `pub_oof_B0.npz`(737,196 B, sha256 `5be35957…`, 세 칸 공개 OOF를 A LABELS 순서로 + ids; BA 0.6142 / 0.5968 / 0.6346 재현 assert), `fold_B0.csv`(`d975679e…`), `rows_nq8_p0.parquet`(`248589da…`, #4 · H15와 같은 바이트) |
| `cpu_test.py` · `equiv_h10.py` · `realchk.py` · `build_chk.py` | 점검(2장) |

## 2. 점검 (design 5장)
### 2.1 (c) CPU 시험 길 — `cpu_test.py --neg` → `logs/cpu_test.log`, `logs/cpu_test_result.json`
작은 Qwen3 26층 · 작은 Llama 26층 · 작은 Qwen3 30층(hidden 32, 진짜 토크나이저), 가짜 공개 어댑터(무작위 LoRA · 머리를 **진짜 공개 config 바이트**와 공개 키 꼴로 저장), 가짜 공개 OOF = A `l24_predict` 원문(fp32)으로 미리 셈. 노트북 셀 전부(QUICK: 대회 100행 = fold당 20, 추가 행 90, backend cpu, q14v5 = cpu 1 프로세스), **6 run × 6 일 = 36 일**(design은 x2 뺀 18 일 이상).
3회차(최종 src = push된 바이트의 src) run 4개 q8v5 · ll8v5 · q14v5 · q8v5x2 = **24일 done**(main 0.45h, 큐 끝 `failed []`), 노트북 로그 `logs/cpu_test_notebook.log`, 일 로그 `logs/cpu_test_work/`. ll8v5x2 · q14v5x2는 x2 코드 길이 q8v5x2와 같아 3회차에서 뺌(1회차에서 ll8v5x2 6일도 done).

| run | (a) 6일 done | (k) K0 PASS(cos 중앙값 최소 / argmax 최소) | (e) 파일 셋 · 키 순서 · shape · dtype · config 바이트 = 공개 | (e′) 24 ~ 26층 42개 바이트 그대로 | (b) A `l24_predict` fp32 최대 \|Δ\| (< 1e-3, argmax 같음) | (c) A 원문 fp16 (< 0.05) | (g) keep 24 대조 |
|---|---|---|---|---|---|---|---|
| q8v5 | PASS | PASS (1.000000 / 1.000) | PASS | 해당 없음(0개) | **1.19e-05** | 0.031 | — |
| ll8v5 | PASS | PASS (1.000000 / 1.000) | PASS | 해당 없음 | **1.14e-05** | 0.032 | — |
| q14v5 (A keep 27) | PASS | PASS (1.000000 / 1.000) | PASS | **PASS(42개)** | **1.43e-05** | 0.020 | **1.80**(다름 → keep 27 꼴이 맞음) |
| q8v5x2 | PASS | PASS (1.000000 / 1.000) | PASS | 해당 없음 | **1.24e-05** | 0.030 | — |
- (n) **음성 대조**(`input_neg`: 공개 OOF 라벨 열을 5칸 굴림, run q8v5): 6일 모두 `k0_fail`(f0 cos 중앙값 −0.137, argmax 0.000), full도 fold K0 0개 PASS로 멈춤, A 꼴 폴더 없음 → PASS.
- 학습된 텐서는 모두 움직였고(공개와 다름), extra 단계 micro 수 30(×1) / 60(×2) — x2 길 확인. 작은 몸통이라 BA 곡선은 뜻 없음(0.04 ~ 0.13).
- **판정: CPU 시험 PASS**(`logs/cpu_test_result.json`).

### 2.2 (b) H10 식 일치 — `equiv_h10.py` → `logs/equiv_h10.log`, `logs/equiv_h10.json`
fp32 · dropout 0(LoRA · 머리), 같은 seed · 같은 micro 순서. `ntl_ws.py`(backend cpu)의 extra 단계 첫 3 업데이트 뒤 LoRA · 머리 vs H10 식(micro 하나씩 CE(plain) 평균 + [≥ 2행] CE(centered) 평균, / 업데이트 micro 수, 6 micro 합 뒤 clip 1.0 · AdamW, warm-up → cosine)을 직접 돌린 값. 문턱 < 1e-4.

| 꼴 | 조각 | 최대 \|ΔLoRA\| | 최대 \|Δ머리\| | 움직인 양(대조) | 판정 |
|---|---|---|---|---|---|
| 8B 1차 | 3 micro = 9행 × 2 | 5.3e-07 | 1.8e-06 | 1.4e-03 | PASS |
| 8B 재시도 | 2 micro = 6행 × 3 | 6.7e-07 | 9.4e-07 | 1.4e-03 | PASS |
| SPMD 꼴(q14v5) | 6 micro = 18행 + 덧댐 2 = 20행 × 1 | 5.2e-07 | 1.8e-07 | 1.4e-03 | PASS |
손실도 세 업데이트 모두 1e-5 안에서 같습니다(예: 12.408991 vs 12.408989). micro 크기에 1행 · 2행 micro가 섞여 덧댐 칸(가중 0) · centered 끔(keep 0) 길도 지났습니다.

### 2.3 (x) XLA 길 · (r) 실가중치 적재 — Kaggle CPU 커널 `ntl-v20-h16-chk` v2 (S1 12-12 09:0x 읽음, `out/v20/H16/chk_out2/`)
- 커널은 `== H16CHK DONE`까지 돌았습니다(5.8h). expq는 `xla_cpu_test_result.json`이 없어 failed로 적었습니다.
- **(r) 실가중치 적재: 세 칸 모두 cell_ok**(`== REALCHK {"q8v5": true, "ll8v5": true, "q14v5": true}`, 32행씩).

| 칸 · 꼴 | cos 최소 | cos 중앙값 | argmax 일치 | 최대 \|Δlog p\| | K0 기본(0.999 / 0.98) |
|---|---|---|---|---|---|
| q8v5 fp32 | 0.999999 | 1.000000 | 1.000 | 0.021 | — |
| q8v5 bf16 | 0.99970 | 0.99999 | 1.000 | 0.135 | 넘음 |
| ll8v5 fp32 | 0.999996 | 1.000000 | 1.000 | 0.040 | — |
| ll8v5 bf16 | 0.99992 | 0.99999 | 1.000 | 0.253 | 넘음 |
| q14v5 bf16 | 0.99994 | 0.99999 | **0.969(31 / 32)** | 0.178 | **argmax 못 넘음** |

- q14v5는 cos는 넉넉하고 argmax만 32행 중 1행 다릅니다. 540행에서 0.98(10행 이하 다름)을 넘을지는 이 표본으로 가릴 수 없습니다(추정).
- **(x) XLA 길: 부분 PASS.** xla1(q8v5) 6일 중 f2 · f3 · f4 · full은 PJRT CPU에서 끝까지 돌았고, K0는 6일 모두 PASS(cos 1.000000, argmax 1.000)였습니다. f0 · f1은 두 번씩 학습 중간에 로그가 끊겼습니다. 그때 SUMMARY의 RAM free가 1 ~ 3 GB였으므로, CPU 커널(30 GB)에서 XLA CPU 프로세스 3개가 함께 돈 메모리 부족으로 봅니다(Traceback 없음, 추정). SPMD(q14v5)는 남은 시간 2.05h < 예상 1.9h로 큐가 건너뛰어 이번에 안 돌았습니다. 그 뒤 `cpu_test.py`가 `job_f0.json` 없음으로 멈춰 결과 json이 없습니다.
- **S1 판단: v1(04:22 push, QUEUED)을 그대로 둡니다.** 다시 내면 대기열을 처음부터 다시 섭니다. q8v5 · ll8v5는 bf16에서도 K0 기본을 넘었고, XLA 길 코드 버그 흔적은 없습니다. q14v5는 4.1 길을 따릅니다. TPU에서 q14v5 fold 일이 **모두 k0_fail**이고 cos 중앙값이 바닥(0.995) 위이면, `--runs q14v5 --k0 q14v5=0.997,0.94`(bf16 측정 − 0.002 / − 0.03)로 그 칸만 다시 냅니다(K0류).

### 2.4 A 꼴 확인 커널 · 판정 스크립트 점검 (로컬)
- `astyle_h16.py`를 로컬 CPU에서 작은 q8v5 run 출력(CPU 시험 1회차 A 꼴 폴더)에 돌림(이 서버엔 `accelerate`가 없어 시험 사본에서만 `device_map='auto'`를 뺌; Kaggle 이미지엔 있음) → `logs/astyle_local_cpu.log`. fold 0 · 1(각 540행) 끝난 뒤 학습 코드 끝 예측(fp32)과 같은 행 비교: **최대 |Δlog p| 0.018 / 0.035(< 0.05 = (c) fp16 문턱), argmax 일치 1.000** → `<칸>_fk` ↔ fold k 행 짝과 ids 순서가 맞음. astyle의 B0 규칙(`sorted prompt_id` → `RandomState(0).shuffle` → `i % 5`)은 `fold_B0.csv`와 2,699 / 2,699행 같음.
- `judge_h16.py`에 공개 OOF 자체를 "우리"로 넣으면 세 칸 기준이 정확히 나옴: 0.6142 / 0.5968 / 0.6346(fold 0: 0.6241 / 0.5870 / 0.6278), Δ +0.0000. `--kind tpu` · `--vs` 길도 돎.
- 시험 중 고친 것(결과 전, 코드 버그): ① `oof.npz` · astyle npz의 `ids`가 pandas 문자열이라 object 배열 → `allow_pickle=False`로 못 읽음 → `dtype='U'`로 고침. ② **큐 채우기가 사슬로 이어질 수 있음**(코드 읽기로 찾음): SPMD 차례가 기다리는 동안 채우기 일 각각이 "지금 도는 일의 가장 늦은 끝 + 0.35h"를 새로 늘릴 수 있어, x2 변형(보조, 우선순위 4 · 5)이 q14v5(주, 3)보다 먼저 다 돌 수 있었음 → TPU에서 시간이 모자라면 주 칸이 잘림. **ready인 SPMD 차례가 처음 기다린 때의 가장 늦은 끝으로 고정**하도록 고침(design 4.1 "지금 도는 일" 뜻대로). ③ CPU 시험 1 · 2회차에서 q14v5가 안 돈 진짜 까닭은 시험 쪽: `TIME_LIMIT_H` 2.0이라 큐가 q14v5(예상 1.5h × 1.2 + 0.1)를 시작 전에 **건너뜀**(설계대로의 시간 맞춤) → 시험 기본값을 6.0으로 고치고 3회차(최종 코드)로 다시 돎. TPU에선 8.3h라 해당 없음. 3회차에서도 q8v5x2가 q14v5보다 먼저 돈 것은 CPU 시험의 예상 배율 바닥(실측 / 예상 ≥ 0.5로 묶음; CPU 실측은 TPU 예상의 약 1/12) 때문에 고정 창이 x2 6일을 다 덮어서입니다 — 순서 규칙 자체는 로컬에서 재현 못 하고, TPU 예상(H11 실측 기준)에서만 뜻이 있습니다. ④ 진행 줄 `loss(last 10) nan`(H11과 같은 자리표시)을 `-`로.

## 3. 시간 셈 (design 4.2 그대로, 추정)
H11 실측 7.3 rows/s/칩(8B 24층, 9행 조각, checkpointing) 기준 q8v5 6일 약 0.6h · ll8v5 약 0.65h(칩 하나씩 병렬), q14v5 SPMD 6일 약 1.5h(반 속도 2.7h), x2 변형 +0.9 · +1.0 · +1.9h → **합 약 6.35h / 8.3h(77 %)**. 큐는 시작 전 남은 시간 < 예상 × 1.2 + 0.1h이면 그 차례를 건너뛰고(뒤 차례 = x2부터 잘림), 첫 끝난 일의 실측으로 예상을 다시 잽니다. 칩 메모리(추정): q8v5 12.09GB(H11 실측) · ll8v5 약 13.3GB / 15.75GB, q14v5 칩당 약 10.5GB. OOM이면 그 일만 작은 조각(8B 6행 × 3, SPMD 12행)으로 한 번 다시.

## 4. push 준비 (이 T1은 push 안 함, R59)
- TPU 커널 바이트: `kernel_tpuws/ntl-v20-h16-tpuws.ipynb` sha256 `2b9b44dc9403f117…`(--time-limit-h 8.3, baked 없음). **S1이 R62로 12-12 04:22 v1 push함**(이 바이트 그대로) — 아래 한 줄은 다시 낼 때만. S1이 내는 한 줄(`TL` = min(8.3, `kaggle quota` TPU 남은 h − 0.3); (r) 결과로 bf16 여유가 필요한 칸이 있으면 `--k0 <칸>=<cos>,<arg>`를 덧붙임, 4.1):
```
python3 analysis_v20/H16_tpuws/build_kernel.py --time-limit-h $TL && .venv/bin/kaggle kernels push -p analysis_v20/H16_tpuws/kernel_tpuws
```
- TPU 끝난 뒤: `df -h .` → `kaggle kernels output blkbeansoymilk/ntl-v20-h16-tpuws -p out/v20/H16/run`(A 꼴 폴더 약 5.1GB + npz, 추정; 30GB 남음이면 됨) → **1차 읽기**(run마다):
```
.venv/bin/python -I analysis_v20/H16_tpuws/judge_h16.py q8v5 out/v20/H16/run/ntl_h16_tpu/q8v5/oof.npz --kind tpu     # ll8v5 · q14v5 · *x2 같음
```
- 이어 GPU A 꼴 확인 커널(주 입력, R61; T4 약 0.5 ~ 0.9h, 추정; TPU COMPLETE 뒤 S1 push; run이 안 돈 칸은 스스로 건너뜀):
```
.venv/bin/python analysis_v20/H16_tpuws/build_astyle.py && .venv/bin/kaggle kernels push -p analysis_v20/H16_tpuws/kernel_astyle
```
  바이트 `kernel_astyle/ntl-v20-h16-astyle.ipynb` sha256 `2fd6fdae74c1aa4b…`. 끝나면 `kaggle kernels output blkbeansoymilk/ntl-v20-h16-astyle -p out/v20/H16/astyle` →
```
.venv/bin/python -I analysis_v20/H16_tpuws/judge_h16.py q8v5 out/v20/H16/astyle/astyle/astyle_q8v5.npz --vs out/v20/H16/run/ntl_h16_tpu/q8v5/oof.npz
```
  → "판정 입력" 줄(design 6장: Δ ≥ +0.010 · 구간 아래 > 0 = A 칸 바꾸기 후보, 0 < Δ < 0.010 묶음, Δ ≤ 0 FAIL; 1차 읽기와 갈리면 fp16이 이김). `pub_f0_<칸>.npz`는 공개 f0의 fp16 재현(참고: fold 0 행에서 공개 OOF와 같아야 함).
### 4.1 K0 문턱 (design 3.2, R55)
- 커널 안 K0 문턱은 design 기본값 **cos 중앙값 ≥ 0.999 · argmax ≥ 0.98**(세 칸 같음, baked 없음)으로 push됐습니다.
- design 3.2 bf16 여유(K0류, R55 허용)는 (r) 실가중치 점검에서 "fp32 cos 최소 ≥ 0.999인데 bf16만 문턱 아래"일 때만 씁니다(bf16 측정 − cos 0.002 / argmax 0.03, 바닥 0.995 / 0.90). v1은 이미 기본값으로 돌므로, 만약 TPU에서 어떤 칸의 fold 일이 **모두 k0_fail**이고 그 일의 K0 json에서 cos 중앙값이 바닥 위이면 → 그것은 bf16 차이일 수 있음 → (r) 결과로 확인한 뒤 그 칸만 `--runs <칸>` · `--k0 <칸>=<값>`로 다시 내는 것이 K0류 고침입니다(커밋에 "K0류" 적음). cos가 바닥 아래이면 길 문제(H11 판정에도 의심을 적음, design 6장).

## 5. 외부 가중치 · 자료 (카드 칸)
| 자산 | slug | 올린 이 | 라이선스 | 판 |
|---|---|---|---|---|
| 시작 가중치 | `dhruvtibarewal/nlm-l24-adapters-v5` | Dhruv Tibarewal | MIT | 2026-10-25 판(A가 붙이는 판) |
| 베이스 | `qwen-lm/qwen-3/Transformers/8b-base/1`, `qwen-lm/qwen-3/Transformers/14b-base/1` | Qwen | Apache 2.0 | 1 |
| 베이스 | `alexchilton/llama-3-1-8b-base/Transformers/default/1`(Meta Llama 3.1 8B) | alexchilton(재업로드), Meta | Llama 3.1 Community License | 1(A와 같음) |
| 추가 행 | Open Pool 판 20 → `rows_nq8_p0.parquet` | crtproduction | CC BY-SA 4.0 | 판 20 |
| 기준 OOF | `amanatar/ntl-pb115-depth512-and-multifamily-oof-bank` 유래 B0 OOF | amanatar | CC BY-SA 4.0 | 12-09 판 |
| 코드 바탕 | `aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public`(H11 ~ H13 경유) | aikhmelnytskyy | apache-2.0 | 12-08 판 |
8B · 14B 가중치는 이 서버에 받지 않았습니다(토크나이저 파일만 HF에서, CPU 시험용).

## 6. 쓴 것 · 안 한 것
- GPU 0, TPU 0, 제출 0. CPU: 로컬 약 2.3h(CPU 시험 3회(1 · 2회차는 코드 고침으로 중간에 멈춤) · 일치 시험 · astyle 로컬), Kaggle CPU 커널 1회차 5분 + 2회차 1.3h 넘게 RUNNING 중(쿼터 0, expq `v20_h16_chk` 실패 · `v20_h16_chk2`).
- 1회차 Kaggle 점검 `v20_h16_chk`는 5분 만에 실패: A 노트북 대역 셀에 JSON `null`을 파이썬으로 박음(내 빌드 버그) → 고쳐 `v20_h16_chk2`로 다시 냄.
- Kaggle 점검 커널(`chk2`)은 큐 채우기 고침(2.4 ②) · ids 고침 **전** 바이트입니다. 바뀐 곳은 큐 순서 · 결과 저장 꼴뿐이라 (x)가 보는 XLA 길(컴파일 · SPMD 주석 · mark_step · 내보내기 · `l24_predict` 일치)은 같습니다.
- (x)는 fp32(`H16_FP32=1`)로 돌렸습니다: design 5 (x)는 "작은 몸통 bf16"이라 적었지만, fp32여야 `l24_predict` 일치 문턱(1e-3)을 같은 커널에서 걸 수 있어서입니다. bf16 autocast(`'xla'`) 길은 H11 tpul24가 TPU에서 실제로 돈 같은 코드 꼴입니다.
- 이 서버는 aarch64라 torch_xla가 없어 XLA 길은 Kaggle CPU에서만 봤습니다.

## 7. hypotheses_v20 줄 제안 (S1이 고침)
`| v20-H16 | TPU warm-start 묶음(빌드 23681b8, design c0f05d1) | 빌드 PASS: CPU 시험 24일 · K0 · A l24_predict fp32 ≤ 1.4e-5 · 음성 대조, H10 식 일치 ≤ 1.8e-6. TPU v1 04:22 push(S1, R62) → 끝나면 judge_h16 1차 읽기(TPU oof) → astyle GPU 커널(0.5 ~ 0.9h) push → 칸마다 Δ vs 0.6142 / 0.5968 / 0.6346(≥ +0.010 · 구간 아래 > 0 = A 칸 후보) | 대기(TPU) |`

## 삭제함
- scratchpad 시험 산출물 약 156 MB: CPU 시험 3회차 폴더(작은 모델 3종 · 가짜 공개 어댑터 · A 꼴 폴더 36개 · 일 npz), 일치 시험 폴더(덤프 `.pt` 3개), astyle 로컬 시험 출력, 가짜 판정 npz 6개, CPU 시험용 토크나이저 파일(39 MB), 1회차 K0 · done 줄 메모. 로그는 `logs/`에 옮겨 둠(`cpu_test*.log`, `cpu_test_work/`, `equiv_h10.*`, `astyle_local_cpu.log`).
- 1 · 2회차 CPU 시험 폴더는 3회차 시작 때 지움(코드 고침으로 중간에 멈춘 것).
- 남김: Kaggle 점검 출력 `out/v20/H16/chk_out/`(1회차 실패 로그만), `out/v20/H16/ds/`(데이터셋 원본 3파일, 3.5 MB).
