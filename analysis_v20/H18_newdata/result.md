# v20-H18 결과(빌드): 새 데이터 warm-start 판(TPU) — q8v5 추가 행 5,004 → adisak 109,060행, 관문 G1 · G2 · G3 PASS, CPU 시험 PASS, push 준비(push 안 함, R59 고침)

작성: T1 "실험 v20-H18"(task_f65c146f1517, 자기 dispatch ctx_37dd80b63712), 2026-12-12 06:4x KST. design **9ce1e92**(결과 전, 관문 셈 · 빌드 전).
판정 제안: **빌드 PASS — G1 adisak AUC 0.8356 ≤ 0.9 · G2 표 · G3 세션 5.17h ≤ 7.47h(일 4.77h ≤ 6.5h) · CPU 시험 PASS(6일 · K0 · fp32 1.1e-5 · 음성 대조 · 행 출처)**. 학습 결과(OOF Δ)는 TPU 커널 + A 꼴 확인 커널 뒤. 장부 **E = 미정**(R59 고침: H16이 TPU warm-start 길을 먼저 잼). GPU · TPU 0, 제출 0.

## 1. 관문 (design 3장, 문턱은 결과 전 9ce1e92)

### G1 출처 닮음 — `g1_auc.py` → `logs/g1_auc.log` · `g1_auc.json` (CPU 20분)
train 2,699행(양성) vs 출처 행 min(n, 8,000)(음성, `RandomState(0)`), TF-IDF word 1-2gram + LR(balanced), `StratifiedGroupKFold(5)` 프롬프트 묶음.

| 출처 | 행 | 음성 표본 | 묶음 | **AUC word (판정)** | AUC char_wb (정보) | 규칙 |
|---|---|---|---|---|---|---|
| **adisak (H18 행, reroute 뺀 뒤)** | 109,060 | 8,000 | prompt | **0.8356** | 0.8317 | **씀 (≤ 0.9)** |
| alisheryusufov/name-that-llm-13k-api-responses-with-provenance | 13,091 | 8,000 | 행마다 | 0.9867 | 0.9871 | 뺌 |
| markbarney/ntl-matched-passages-five-models-1k | 12,912 | 8,000 | 행마다 | 0.8440 | 0.8296 | 씀 |
| nischaydnk/ntl-topic-synthetic-18llms | 4,064 | 4,064 | 행마다 | 0.9631 | 0.9607 | 뺌 |
| rushkiller/name-that-llm-v2-r22 | 1,265 | 1,265 | 행마다 | 0.7404 | 0.7157 | 씀 |
| ghazarosbarseghyan91/ntl-host-gpt56-siblings | 1,175 | 1,175 | 행마다 | 0.9559 | 0.9521 | 뺌 |
| leotang09/name-that-llm-fleet-corpus | 734 | 734 | 행마다 | 0.9965 | 0.9941 | 뺌 |
| shakshamkarkiii/ntl-own-matched-b1 | 689 | 689 | 행마다 | 0.9982 | 0.9978 | 뺌 |
| c0nn1e/ntl-qwen38-max-thinking-passages | 469 | 469 | 행마다 | 0.9271 | 0.9242 | 뺌 |
| (참고) rows_nq8_p0 = H16 추가 행, Open Pool 판 20 | 5,004 | 5,004 | prompt | 0.7289 | 0.7131 | 참고 |

- **G1 PASS**: adisak 0.8356 ≤ 0.9 → adisak로 지음. 다른 출처는 이 판에 넣지 않음(브리프 기본). 두 번째 판 재료 중 ≤ 0.9는 markbarney 12,912 + rushkiller 1,265 = 14,177행뿐입니다(나머지 6출처 20,222행은 > 0.9).
- 비교: H16 추가 행(판 20)은 0.729로 adisak보다 train에 더 닮았습니다. adisak는 0.9 문턱 안이지만 판 20보다 +0.107 더 갈립니다(766982 경고 쪽 위험 남음, 정보).
- 정보(판정 밖) **adisak 라벨별 AUC**(음성 = 한 라벨 행): 0.874(kimi-k3) ~ 0.972(gemini-3.1-pro-preview), 18개 중 15개 > 0.9. 이 값은 양성(train 18라벨)과 음성(1라벨)의 **라벨 차이까지** 갈라내므로 출처 차이만 재는 합친 AUC보다 높게 나옵니다(같은 셈을 판 20에 하지 않아 비교값 없음). 판정은 design대로 합친 AUC입니다.

### G2 라벨 분포 — `make_data.py` → `logs/make_data.log`
H18 행 = strict adisak 110,836 ∩ 원본(키 일치 110,836, 라벨 불일치 0) − reroute 표시 1,776(모두 gemini-3.7-flash) = **109,060행, 프롬프트 묶음 9,011**(묶음 중앙 13행). train · test 글 키 겹침 0(assert).

| 라벨 | H18 행 | % | train | | 라벨 | H18 행 | % | train |
|---|---|---|---|---|---|---|---|---|
| claude-fable-5 | 5,377 | 4.93 | 149 | | glm-5.3 | 3,952 | 3.62 | 150 |
| claude-opus-4-6 | 4,742 | 4.35 | 150 | | glm-5.3-flash | 9,201 | 8.44 | 150 |
| claude-opus-4-8 | 5,244 | 4.81 | 150 | | gpt-5.5 | 7,883 | 7.23 | 150 |
| claude-opus-5 | 5,352 | 4.91 | 150 | | gpt-5.6-luna | 8,966 | 8.22 | 150 |
| claude-sonnet-5 | 5,306 | 4.87 | 150 | | gpt-5.6-sol | 8,112 | 7.44 | 150 |
| gemini-3.1-pro-preview | 5,935 | 5.44 | 150 | | gpt-5.6-terra | 8,874 | 8.14 | 150 |
| gemini-3.6-flash | 6,133 | 5.62 | 150 | | gpt-6-astra | 8,122 | 7.45 | 150 |
| gemini-3.7-flash | **2,644** | 2.42 | 150 | | kimi-k3 | 6,930 | 6.35 | 150 |
| gemini-3.8-flash | **130** | 0.12 | 150 | | qwen3.8-max | 6,157 | 5.65 | 150 |
- 최대 / 최소 70.8배. gemini-3.8-flash 130행 · gemini-3.7-flash 2,644행(reroute 뺀 뒤)은 그대로 둡니다(대회 행 단계가 맞춤). **class weight 없음(H16 그대로).** 위험(추정): stage 1이 109k행 1 epoch라 머리가 gpt · glm-flash 쪽 사전 확률로 기울 수 있고, 대회 행 1 epoch(약 2,160행)가 다 못 되돌릴 수 있음 → 판정 때 R54 가드 (iii) 클래스 평균 확률 차와 3.7 / 3.8-flash 라벨 재현율을 함께 봅니다(정보).

### G3 시간 — `g3_time.py` → `logs/g3_time.log` · `g3_time.json`
- H16 셈 재현: rows_nq8_p0 5,004행 → **7,605칸**(H16 design 값과 같음).
- H18: 109,060행 → 추가 단계 **118,014칸**(micro 채움 92.4 %; 판 20은 66 % — 묶음이 커서 덧댐이 적음) + 대회 2,160칸(full 2,700) → 일마다 **4.77h**(full 4.75h), 7.3 rows/s/칩(H11 실측) 기준. 세션 = 준비 0.25 + 4.77 + 결과 0.15 = **5.17h / 8.3h**.
- (a) 5.17 ≤ 7.47 PASS, (b) 일 4.77 ≤ 6.5(큐 시작 규칙) PASS → **G3 PASS, 행 줄이지 않음**. 큐 `est_h` = 4.77을 구움.
- H17 설계안 6.6h보다 짧은 까닭: H17은 판 20의 칸 / 행 비(1.52)를 비례로 썼고, adisak는 프롬프트 묶음이 13행이라 비가 1.08입니다. 글 길이는 같은 꼴(adisak 평균 114.6단어, train 114.7, 판 20 115.0) → 칩 속도 7.3 그대로(추정).
- **R58 채움 62 % (< 70 %) 까닭**: 브리프가 q8v5 한 칸만 정함(데이터 효과를 한 칸에서 먼저 잼) · adisak 행을 이미 다 씀 · 칩 6개 동시라 일을 더해도 벽시계 그대로. 칩 2개와 약 3h가 빕니다. 채우는 안(이 판 밖, S1 결정): (i) 같은 세션에 ll8v5 같은 레시피 6일 중 2일(칩 2개) — 다른 칸이라 판정 한 줄 더, (ii) markbarney + rushkiller 14,177행 추가(AUC ≤ 0.9) — 바꾸는 요소가 둘이 됨. 둘 다 짓지 않았습니다.

## 2. 빌드 (design 5장)
| 파일 | 하는 일 |
|---|---|
| `make_data.py` | adisak 원본(sha256 `38013e04…`) ∩ H17 strict → reroute 뺌 → `out/v20/H18/ds/rows_h18_adisak.parquet`(109,060행, 62,761,527 B, sha256 `6cb36dfd25709672…`; 열 text · model · prompt_group · key · n_words) + G2 표. `--keep-frac`(G3 줄이기용, 안 씀) |
| `upload_data.sh` | 비공개 **`blkbeansoymilk/ntl-v20h18-data`**(12-12 06:13 ready, CC-BY-4.0, 파일 1개, `isPrivate` assert). 공개 데이터 글만, train 글 0 |
| `build_kernel.py` → `kernel_tpuws/` | H16 `src/*.py`를 읽어 바꿈 4곳(+ 결과 셀 문구 1곳)만 하고 노트북을 지음. **`cl6_load.py` · `ntl_ws.py` · `main_queue.py`는 H16 바이트 그대로**. 노트북 `ntl-v20-h18-tpunew.ipynb` sha256 **`3ed6c3f2dfee772f…`**(TL 8.3). metadata: slug `blkbeansoymilk/ntl-v20-h18-tpunew`, TpuV5E8, internet 켬, 비공개, 입력 = 대회 + `ntl-v20h16-data` + `ntl-v20h18-data` + `dhruvtibarewal/nlm-l24-adapters-v5` + `qwen-lm/qwen-3/Transformers/8b-base/1`, `kernel_sources` 없음, docker 고정 없음. 모델 · 어댑터 입력이 A(Av20c) 것의 부분집합인지 assert |
| `build_astyle.py` → `kernel_astyle/` | H16 빌드된 astyle 노트북(sha256 `2fd6fdae…`) 바이트에서 머리 주석 · `--runs q8v5`만 바꿈(셀 1 · 2 = A `pipe.py` · astyle 몸통 바이트 그대로). slug `blkbeansoymilk/ntl-v20-h18-astyle`, T4, internet 끔, `kernel_sources` = H18 TPU 커널. 노트북 sha256 `2261278e9588ff9a…` |
| `judge_h18.py` | H16 `judge_h16.py q8v5`를 그대로 불러 이름만 H18로 찍음(문턱 같음) + `--h16`이면 H18 vs H16 Δ(같은 `Base.delta`). 자기 시험: 공개 OOF를 넣으면 0.6142 / fold 0 0.6241, Δ +0.0000(`logs/judge_selftest.log`) |
| `cpu_test_h18.py` | H16 `cpu_test.py`를 import(복사 안 함), src = H18 바꾼 src, 입력 = 두 데이터셋 꼴(H16 파일 3개 + H18 parquet 실물), runs q8v5 + 음성 대조, (d) 행 출처 확인 덧붙임 |

**바뀐 바이트(H16 src 대비, `logs/src_diff.txt`, +/− 7줄)**:
```
main_prep.py
+os.environ.setdefault('H16_RUNS', 'q8v5')   # v20-H18: the q8v5 cell only (baked)
-    dict(name='q8v5', ..., mode='xla1', est_h=0.60),
+    dict(name='q8v5', ..., mode='xla1', est_h=4.77),   # v20-H18 G3
-EX = pd.read_parquet(one('rows_nq8_p0.parquet', 'blkbeansoymilk/ntl-v20h16-data'), columns=['text', 'model', 'prompt_group'])
+EX = pd.read_parquet(one('rows_h18_adisak.parquet', 'blkbeansoymilk/ntl-v20h18-data'), columns=['text', 'model', 'prompt_group'])   # v20-H18: new data ...
main_results.py
-... -> next: kernel ntl-v20-h16-astyle ...
+... -> next: kernel ntl-v20-h18-astyle ...
```
(`TIME_LIMIT_H` 줄은 `--time-limit-h` 값으로 바뀌는 자리, 기본 8.3이라 바이트 같음.) 출력 폴더 이름 `ntl_h16_tpu` · `ntl_h16_weights` · 메타 `h16_meta.json`은 H16 그대로입니다(다른 커널 출력이라 섞이지 않음).

### CPU 시험 길 — `cpu_test_h18.py` → `logs/cpu_test.log`, `cpu_test_result.json`, `cpu_test_main_{pos,neg}.log`, `cpu_test_work/`
작은 Qwen3 26층(진짜 Qwen3-8B-Base 토크나이저), 가짜 공개 어댑터(진짜 공개 config 바이트 · 키 꼴), 가짜 공개 OOF(A `l24_predict` 원문 fp32), 노트북 셀 전부(QUICK: 대회 100행, 추가 행 QUICK 부분, backend cpu, 슬롯 3). main 667 s + 음성 86 s.

| 확인 | 결과 |
|---|---|
| (a) q8v5 6일 done | PASS |
| (k) K0 PASS(cos 중앙값 최소 1.000000, argmax 1.000) · full go | PASS |
| (e) 파일 셋 · 키 순서 · shape · dtype · config 바이트 = 공개, 학습 텐서 모두 움직임 | PASS |
| (b) A `l24_predict` fp32 최대 \|Δlog p\| < 1e-3 · argmax 같음 | PASS (**1.14e-05**) |
| (c) A 원문 fp16 < 0.05 | PASS (0.026) |
| (n) 음성 대조(공개 OOF 라벨 5칸 굴림): 6일 k0_fail, 내보내기 없음 | PASS (f0 cos 중앙값 −0.137, argmax 0.000) |
| **(d) 추가 행이 H18 파일에서 옴**: 로그 `extra rows 87 \| prompt groups 18 \| per class min 2 max 5` = H18 parquet의 QUICK 부분(같은 코드), rows_nq8_p0였다면 `75 \| 17 \| 1 / 5`; 두 데이터셋 다 있음; 로그에 `est 4.77 h` | PASS |
- **판정: H18 CPU TEST PASS.** 학습 코드 길은 H16과 바이트가 같아 H10 식 일치(H16 2.2) · Kaggle CPU 점검(x) · (r)(H16 chk2)은 다시 하지 않았습니다(design 5장).

## 3. 판정 틀 (design 4장 그대로)
| 칸 | 기준(공개 B0 OOF 전체 / fold 0) | 후보 | 묶음 | FAIL |
|---|---|---|---|---|
| q8v5 | 0.6142 / 0.6241 | 5-fold 단독 BA Δ ≥ +0.010이고 paired bootstrap 95 % 구간 아래 > 0 | 0 < Δ < +0.010 | Δ ≤ 0 |
실행 판정 먼저(6일 중 ≥ 5 done). 주 입력 = A 꼴 fp16 OOF(astyle), 1차 읽기 = TPU `oof.npz`. 덧붙임: H16 q8v5 대비 Δ(데이터 양 효과), fold 0 줄, R54 가드 값, 라벨별 재현율(G2 위험).

## 4. push 준비 (이 T1은 push 안 함 — R59 고침)
- **조건**: S1이 H16(`ntl-v20-h16-tpuws`) 첫 결과(K0 · q8v5 1차 읽기)를 본 뒤. 그리고 `TL = min(8.3, kaggle TPU 남은 h − 0.3)` ≥ **6.3h**(큐 시작 규칙: TL − 준비 0.25 − 결과 0.15 ≥ 4.77 × 1.2 + 0.1 = 5.82 → TL ≥ 6.22). TL이 이보다 작으면 내지 않고 주 갱신 뒤에 냅니다(작은 TL로 내면 큐가 q8v5 6일을 모두 SKIP). S1 04:22 기록 TPU 남은 12.23h − H16 8.3h ≈ 3.9h라 이번 주에는 못 돎(추정).
- H16 결과가 이 판을 바꾸는 경우: H16 q8v5 **K0 FAIL**(TPU 길 문제) → 이 판도 같은 길이라 내지 않음(H16 고침 뒤 같은 바꿈으로 다시 빌드: `build_kernel.py`가 H16 src를 읽으므로 고친 src가 자동으로 들어감 → CPU 시험 다시). H16 q8v5 K0 PASS면 Δ와 상관없이 낼 수 있음(바꾸는 요소가 데이터라 H16 Δ는 전제가 아님; 다만 K0 bf16 여유 `--k0`를 H16에서 쓰게 되면 이 판에도 같은 값을 구움 — 지금 build_kernel에는 `--k0` 인자가 없으니 그때 H16 꼴로 덧붙임).
- push 한 줄(S1):
```
python3 analysis_v20/H18_newdata/build_kernel.py --time-limit-h $TL && .venv/bin/kaggle kernels push -p analysis_v20/H18_newdata/kernel_tpuws
```
- TPU 끝난 뒤: `df -h .` → `kaggle kernels output blkbeansoymilk/ntl-v20-h18-tpunew -p out/v20/H18/run`(A 꼴 폴더 121 MB × 6 + npz, 추정 약 0.8 GB) → 1차 읽기:
```
.venv/bin/python -I analysis_v20/H18_newdata/judge_h18.py out/v20/H18/run/ntl_h16_tpu/q8v5/oof.npz --kind tpu
```
- 이어 A 꼴 확인 커널(주 입력, R61; T4 약 0.3h 추정; TPU COMPLETE 뒤 S1 push):
```
python3 analysis_v20/H18_newdata/build_astyle.py && .venv/bin/kaggle kernels push -p analysis_v20/H18_newdata/kernel_astyle
```
  끝나면 `kaggle kernels output blkbeansoymilk/ntl-v20-h18-astyle -p out/v20/H18/astyle` →
```
.venv/bin/python -I analysis_v20/H18_newdata/judge_h18.py out/v20/H18/astyle/astyle/astyle_q8v5.npz --vs out/v20/H18/run/ntl_h16_tpu/q8v5/oof.npz \
    [--h16 out/v20/H16/astyle/astyle/astyle_q8v5.npz]     # H16 q8v5 A 꼴 OOF가 있으면(데이터 양 효과, 판정 밖)
```
  → "판정 입력" 줄(Δ ≥ +0.010 · 구간 아래 > 0 = A 칸 q8v5 바꾸기 후보, 0 < Δ < 0.010 묶음, Δ ≤ 0 FAIL; 1차 읽기와 갈리면 fp16이 이김).

## 5. 외부 자료 (카드 칸)
| 자산 | slug | 올린 이 | 라이선스 | 판 |
|---|---|---|---|---|
| 추가 행 | `adisak/name-that-llm-generated-passages-18-models` (`name_that_llm_generated_passages.parquet`) | adisak | CC BY 4.0 | 2026-12-03 16:05 UTC, sha256 `38013e04d8509fc2…` |
| 시작 가중치 | `dhruvtibarewal/nlm-l24-adapters-v5` | Dhruv Tibarewal | MIT | 2026-10-25 판 |
| 베이스 | `qwen-lm/qwen-3/Transformers/8b-base/1` | Qwen | Apache 2.0 | 1 |
| fold · 기준 OOF | `blkbeansoymilk/ntl-v20h16-data`(우리, 원 bank `amanatar/ntl-pb115-depth512-and-multifamily-oof-bank`) | 우리 / amanatar | CC BY-SA 4.0 | 12-12 02:44 / 12-09 판 |
| 코드 바탕 | v20-H16 src ← `aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public` | aikhmelnytskyy | apache-2.0 | 12-08 판 |
adisak 행은 올린 이가 API로 생성한 데이터입니다(우리 유료 API 사용 0). 토크나이저 파일(CPU 시험용)만 HF에서 받고 지웠습니다.

## 6. 쓴 것 · 안 한 것
- GPU 0, TPU 0, 제출 0. CPU: 로컬 약 0.6h(G1 20분, CPU 시험 13분, 나머지 몇 분). Kaggle: 데이터셋 받기 40 MB · 올리기 60 MB. Kaggle CPU 점검 커널 안 냄(H16 chk2가 같은 코드 길).
- R43: A 칸 q8v5 바꾸기 판으로만 감 → S10 · L24 · V1 시간 차 0, V1 덮개 A와 같음.
- 안 한 것: push(R59 고침), H10 식 일치 · XLA 점검 다시(코드 바이트 같음), 다른 출처 섞기(브리프 범위).

## 7. hypotheses_v20 줄 제안 (S1이 고침)
`| v20-H18 | 새 데이터 warm-start(q8v5, adisak 109,060행; 빌드, design 9ce1e92) | G1 AUC 0.836 ≤ 0.9 · G3 5.17h/8.3h · CPU 시험 PASS. H16 첫 결과 뒤 TL ≥ 6.3h면 push → judge_h18 1차 → astyle(0.3h) → Δ vs 0.6142(≥ +0.010 · 구간 아래 > 0 = A 칸 후보) | 대기(H16 · TPU 쿼터), E 미정 |`

## 삭제함
- scratchpad CPU 시험 폴더 214 MB(작은 모델 · 가짜 공개 어댑터 · A 꼴 폴더 6개 · 일 npz · stage src), 토크나이저 39 MB, judge 자기 시험 npz. 로그는 `logs/`로 옮김.
- 내가 import로 만든 `analysis_v20/H16_tpuws/__pycache__/`(32 KB, git 밖) 지움.
- 남김(git 밖): `out/v20/H18/ds/`(올린 parquet 60 MB + metadata), `out/v20/H18/src_adisak/`(원본 40 MB — design 7장대로 판정 입력 뒤 지움; B안 행 파일을 다시 만들 때 씀).
