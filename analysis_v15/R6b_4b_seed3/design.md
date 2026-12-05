# 재는 일 v15-R6b 설계: 4B 대조 LoRA Stage 2 셋째 시드 (seed 45)

T1 세션 "재는 일 v15-R6b" (dispatch ctx_d97f8c44f26a, 상위 S1 ctx_e33261833b1a). 2026-12-05 작성.
이 문서는 결과 로그보다 먼저 커밋합니다. 결과가 나온 뒤 아래 기준을 바꾸지 않습니다. 제출은 없습니다. 판정은 S1이 합니다.

## 1. 무엇을 재나

한 줄: 묶음 B3의 8B 몫을 **8B 세 시드 평균 대 4B 대조 세 시드 평균**으로 다시 뺍니다. 지금은 8B 셋 대 4B 둘이라 시드 수가 다릅니다.

| 항목 | 값 |
|---|---|
| 근거 숫자 (R6, 12-05) | B3(8Bavg3 + X4) − 대조(4B 두 시드 평균 + X4): 짝 Δ **+0.0067 [−0.0015, +0.0159], P 0.955**, fold 4/5, 고침 76 / 망침 58. 문턱(P ≥ 0.95)에 1,000회 중 5회 차이로 걸림 |
| 근거 숫자 (같은 시드 수) | X4에서 8B 두 시드 평균 − 4B 두 시드 평균: +0.0026 [−0.0048, +0.0108], P 0.758 |
| 빈칸 | 8B 쪽만 시드를 하나 더 평균했습니다. 평균하는 시드 수가 많을수록 더하기 값이 오를 수 있어, 대조도 셋째 시드를 만들어 같은 조건에서 뺍니다 |
| 바꾸는 요소 (하나) | v12-H4 s43·s44와 Stage 2 seed만 다른 셋째 시드: `lora_stage2_seed` **45** (Stage 2의 배치 순서와 dropout 난수) |
| 그대로인 것 | 베이스(Qwen3-4B-Base 앞 18층), Stage 1 어댑터(v9, 풀 전체), fold 분할(`CFG["seed"]` 42), Stage 2 설정(2 epoch, lr 5e-5, 헤드 lr 5배, 마이크로 배치 4 × 누적 2, label smoothing 0.05, max_len 384, echo 입력, fp16), 학습 노트북(`name_that_llm_v12_H4.ipynb`) |
| 쓰임 | B3k 제출의 LB가 "차이 없음" 띠 안일 때 OOF로 최종 구성을 고르는 근거. R6c(8B 넷째 시드)를 띄울지의 근거 |

## 2. 외부 가중치

외부 가중치: Qwen/Qwen3-4B-Base(공식 원본) + 우리 Stage 1 out/v9/ntl_lora_v9_stage1.pt (v12-H4가 쓴 것)

| 칸 | 값 |
|---|---|
| 베이스 사전학습 모델 | `Qwen/Qwen3-4B-Base` (Qwen 공식 원본, Hugging Face revision `906bfd4b4dc7f14ee4320094d8b41684abff8539` = v14-H13·H20이 쓴 커밋이고 지금 main). VM에서 받고 safetensors 3개의 sha256(HF가 적은 값)과 config·tokenizer의 git blob 해시를 비교합니다(다르면 멈춤) |
| 우리 가중치 | Stage 1 어댑터 `out/v9/ntl_lora_v9_stage1.pt` (md5 `8dc7e64718c355674cf5af37126e1fa7`, 25,081,889바이트). 읽기만 합니다 |
| 남이 학습한 가중치 | 없음 |

- v12-H4 s43·s44는 Kaggle 커널에서 Kaggle 모델 `qwen-lm/qwen-3/Transformers/4b-base/1`과 데이터셋 `blkbeansoymilk/ntl-lora-weights-v9-fullpool`의 Stage 1을 읽었습니다.
- Stage 1은 같습니다. 그 커널이 다시 저장한 사본(`out/v12/H4/kaggle_out/ntl_lora_v9_stage1.pt`)과 `out/v9/` 파일의 텐서 160개가 모두 같습니다(12-05 확인, md5는 저장된 cfg 두 칸 때문에 다름).
- 베이스가 같은지는 5.2의 재현 점검(REF43)으로 봅니다.

## 3. 데이터·예산

| 항목 | 값 |
|---|---|
| 데이터 | 대회 train 2,699행(프롬프트 150개). fold는 `analysis_v4/oof_v4.npz`의 `fold`(커널 분할) |
| 학습 | Stage 2만. fold 0~4, fold마다 540스텝 |
| 만들지 않는 것 | 전체 학습 모델(full)과 test 로짓 (`lora_test="folds"`. 노트북이 fold마다 견본 test 3행을 추론해 넣는 값은 쓰지 않습니다) |
| 저장 | fold 가중치 5개(각 약 25MB), OOF `out/v15/R6b/ntl_lora_v15r6b_s45_oof.npz` |
| 같은 예산 비교 대상 | v12-H4 s43(단독 OOF BA 0.6001)·s44(0.6042)·v9 원본 seed 42(0.6072). 예산이 같으므로 대조군을 새로 학습하지 않습니다 |

## 4. 코드

`analysis_v12/H4_lora_seed_avg/`의 실행 사본 도구(`colab/make_lora_run.py`, Kaggle 사본 `kernel_train/ntl-v12h4-lora-seeds.ipynb`를 만든 것)를 복사해 `make_r6b_run.py`로 둡니다. 학습 노트북과 H4 원본은 고치지 않습니다.

| 파일 | 내용 |
|---|---|
| `make_r6b_run.py` | 학습 노트북 `name_that_llm_v12_H4.ipynb` → Colab 실행 사본. 군 `S45`(seed 45, fold 0~4), `REF43`(재현 점검) |
| `colab/` | Colab 도구. H4 `colab/`과 같은 계열인 R6 `colab/`(멈춤 시각·체인·끝 표시가 있는 판)을 복사해 이름과 경로만 바꿉니다. 세션 `ntl-v15r6b`, 결과 `out/v15/R6b/` |
| `smoke_cpu.py`, `run_smoke.sh` | CPU smoke(작은 가짜 Qwen3) |
| `diff_check.py` | 실행 사본이 s43 사본과 seed만 다른지 줄 단위로 비교 |
| `run_eval.sh`, `seed_stats.py` | 6절의 평가. 평균은 R6 `avg3.py`, 짝 차이는 R6 `pair2.py`를 그대로 부릅니다(고치지 않음) |

### s43 실행 사본과 달라지는 줄 (미리 적음)

| 달라지는 곳 | s43 (Kaggle 사본) | s45 (이 실행 사본) | 학습 식에 닿는가 |
|---|---|---|---|
| Stage 2 seed | `lora_stage2_seed` 43 | **45** | 닿음(바꾸는 요소) |
| 파일 태그 | `v12h4_s43` | `v15r6b_s45` | 아니오(파일 이름) |
| 전체 학습 모델 | `lora_test` "full"(기본) | `"folds"`: full을 학습하지 않음 | 아니오. full은 fold 5개가 끝난 뒤에 돕니다. fold마다 Stage 2 시작에서 `torch.manual_seed`를 다시 부릅니다 |
| 자리 | Kaggle(입력 `/kaggle/input`, 베이스 Kaggle 모델) | Colab(입력 `/content/data`, 베이스 HF revision 고정, sha256 확인) | 베이스 값이 같아야 함 → REF43 |
| 한 사본의 시드 수 | 43 → 44 두 번 | 45 한 번 | 아니오 |
| fold 시작 조건 | 없음 | 멈춤 시각까지 20분보다 적게 남으면 fold를 시작하지 않고 멈춤(이어 하기) | 아니오(학습 전 판단) |
| 표시 줄 | `== SEED START ==` 등 | `== R6b START ==`, `== R6b TRAIN DONE … ==`, 실패·멈춤 표시(실행 셀을 try로 감쌈), 입력 md5 확인(T3) | 아니오 |

- `train_stage`(학습 식)는 S45 사본에서 한 글자도 바꾸지 않습니다. REF43 사본에만 "정한 스텝에서 멈춤" 세 줄을 넣습니다.
- `diff_check.py`가 (가) 같은 도구로 만든 seed 43 사본과 seed 45 사본의 차이가 seed·태그 줄뿐인지, (나) s43 Kaggle 사본과 이 도구의 사본에서 학습 함수 셀(`train_stage`, `make_batches`, `build_classifier`, `predict_logits` 등)의 차이가 위 표의 줄뿐인지 봅니다. 결과는 GPU 요청 전에 이 절 아래에 덧붙입니다(기준은 그대로).

### seed만 바뀌었는지 (12-05, GPU 실행 전, `logs/diff_check.log`. 위 기준은 그대로이고 결과만 덧붙임)

| 비교 | 결과 |
|---|---|
| (가) 같은 도구로 만든 seed 43 사본 ↔ seed 45 사본 | 다른 줄 5쌍. 군 이름·태그를 지우고 비교하면 남는 줄이 없습니다. `lora_stage2_seed`가 든 줄은 2개입니다(`_CFGX`, 시작 셀 assert) |
| (나) v12-H4 Kaggle 사본(md5 `a91f6933…`, s43·s44를 실제로 돌린 것) ↔ S45 사본, 학습 노트북에서 온 셀 6개 | 설정·데이터·fold·표본 함수 셀: 다른 줄 0개. LoRA 함수 셀: 더한 줄 5개(fold 시작 조건, `cv_after_stage1` 안), 뺀 줄 없음. LoRA 실행 셀: 1쌍("LoRA를 건너뜁니다" 출력 → 예외) |
| (나) 함수별 | `train_stage`, `make_batches`, `build_classifier`, `predict_logits`, `tokenize_all`, `collate`, `add_lora`, `load_lora`, `trainable_state`, `batch_order_hash`, 클래스 `LoRALinear`·`StyleClassifier`: 글자까지 같음 |
| (나) NTL_CFG | 차이 셋: `lora_stage2_seed` 43 → 45, `lora_file_tag`, `lora_test`(없음 = 기본 "full" → "folds") |
| (다) REF43 사본 ↔ S45 사본 | REF43은 fold 시작 조건 5줄이 없고 `train_stage`에 멈춤 4줄이 있습니다. 나머지 앞 셀은 같습니다 |

실행 사본 md5: REF43 `5042428c0c31e672b5e38c4c9d3b48a5`, S45 `fc7d7ac71d889ad9aaf3cf74d366e568` (학습 노트북 md5 `b4db05ac…`).

## 5. 점검과 실행

### 5.1 CPU smoke (expq, 작은 가짜 Qwen3, 약 8분)

| 단계 | 보는 것 |
|---|---|
| A | S45 첫 실행: fold 2개 뒤 멈춤 시각을 지금으로 바꿔 fold 2 앞에서 멈추는지(`== R6b STOP ==`), 남은 파일이 fold 0·1 가중치뿐인지 |
| B | S45 다시 실행: 저장된 fold 0·1을 쓰고 fold 2~4만 학습, 끝 표시, OOF 키·모양 [2,699 × 18]·ids·fold·y가 s43 OOF와 같은지, full 가중치가 없는지, fold 가중치 cfg(seed 45, 4 × 2, folds), 실행 seed 45의 배치 순서 해시가 seed 42·43 해시와 다른지 |
| C | 잘못된 Stage 1(md5 다름): 시작 셀에서 멈추는지 |
| D | REF43: 108스텝에서 멈추고 비교 줄을 내는지, 비교 규칙(같음·가까움·다름) |

이 서버(aarch64)의 배치 순서 해시는 원 로그(x86)와 같을 수 없습니다(R3·R6에서 확인한 정렬 동점 순서 차이). 원 로그와의 해시·손실 비교는 VM의 REF43이 합니다.

### 5.2 GPU 재현 점검 REF43 (본 학습 전, 약 6분)

Stage 2 fold 0을 **seed 43**으로 108스텝만 돌려 v12-H4 Kaggle 로그(`analysis_v12/H4_lora_seed_avg/logs/kaggle_train_v1.log`)와 비교합니다.

| 값 | 원 로그 (Kaggle T4, torch 2.11.0, transformers 5.20.2) |
|---|---|
| 배치 순서 해시 | seed 42 `036883cbd234` / 실행 seed 43 `e9879d16e55b` |
| 54/540 손실 | 1.405 |
| 108/540 손실 | 1.258 |

- **같음**(해시 같음, 손실 차이 ≤ 0.005)이나 **가까움**(해시 같음, 손실 차이 ≤ 0.05)이면 본 학습을 합니다.
- **다름**이면 멈추고 S1에 알립니다(Colab 베이스·라이브러리가 Kaggle 실행과 다른 것이므로 seed만 다른 비교가 아니게 됩니다).
- 가중치·OOF는 저장하지 않습니다.

### 5.3 실행 (Colab T4, VM 1개, R6 뒤 순차)

| 항목 | 값 |
|---|---|
| 경로 | S4(`ctx_ea59e09f0ee3`) + `out/orchestration/requests.md`. 세션 이름 `ntl-v15r6b`. `pgv4-*`와 모르는 세션은 건드리지 않습니다. 자리가 없으면 기다립니다(Kaggle로 옮기지 않음) |
| 체인 | `REF43,S45` |
| 시간 추정 | 준비·베이스 받기(약 8GB) 약 12분 + REF43 약 6분 + fold 5 × 약 17분(v12-H4 Kaggle T4: 학습 15.6~15.8분 + OOF 추론 약 0.9분) = **약 1.7시간**(추정) |
| GPU 승인 | Colab **3시간 안**. `STOP_H` **2.9**(VM 시작 + 2.9시간, ≤ 3.7). 그 안에 fold 하나(20분)가 못 끝나면 멈춥니다. VM이 일찍 사라져 합계가 3시간을 넘을 것 같으면 새 VM을 잡지 않고 "결정 요청"을 보냅니다 |
| 서버로 받기 | fold가 끝날 때마다(약 17분 간격, 30분 안) fold 가중치를 `out/v15/R6b/`로 받습니다(fetcher). 이어 하기 단위는 fold 가중치입니다 |
| CPU | smoke 약 8분, 평가 약 6분(둘 다 expq, 1코어) |
| 디스크 | 서버에 약 0.15GB 추가 |
| 중간 점검 | 54스텝마다 손실 10줄 × fold 5개, fold 끝 단독 BA 5개(v12-H4와 같은 코드 경로) |

학습 로그에서 보는 것: T1(fold가 커널 분할과 같음), T3(Stage 1 md5), "LoRA 층 72개, 학습 파라미터 6,256,658개", stage1 fold 0 BA 0.5611 ± 0.003, fold마다 540스텝·건너뜀 0회·"시간 예산 도달" 없음, seed 42 해시 5개가 원 로그(036883cbd234 / cd3d3ad9a86e / 5e75bb32e3ee / 6deceadb1f84 / 42c162270d50)와 같고 실행 seed 45 해시는 s43·s44 해시와 다름.

## 6. 평가 (모두 `tools/eval/ntl_eval.py`, 판정 값은 nested 줄)

```bash
E=".venv/bin/python -I -W ignore tools/eval/ntl_eval.py"; O=out/v15/R6b
S43=out/v12/H4/s43/ntl_lora_v12h4_s43_oof.npz; S44=out/v12/H4/s44/ntl_lora_v12h4_s44_oof.npz; S45=$O/ntl_lora_v15r6b_s45_oof.npz
# 0. 도구 점검: avg3.py로 s43·s44를 평균하면 out/v15/B3/ctl_4b_savg_oof.npz와 같아야 함
# 1. 대조 세 시드 평균 로짓 ctl_s_avg3 (원 로짓의 단순 평균, 두 시드 대조와 같은 식)
.venv/bin/python -I analysis_v15/R6_8b_seed3/avg3.py $O/ctl_4b_savg3_oof.npz s43=$S43 s44=$S44 s45=$S45
# 2. ① 대조(4B 세 시드 평균 + X4)
X=H22avg4=out/v15/R4/s_avg4/xenc_scores_avg4.parquet
$E --cand C4avg3=$O/ctl_4b_savg3_oof.npz --mode add --take lora --w 0.1,0.2,0.3,0.4 --xslot $X --save $O/p_c4avg3x4.npz
.venv/bin/python -I -W ignore analysis_v15/R6_8b_seed3/pair2.py avg3x4=out/v15/R6/p_avg3x4.npz:c4avg3x4=$O/p_c4avg3x4.npz
# 3. ② 시드별 단독 더하기 (s43·s44도 같은 도구 판으로 다시 계산)
$E --cand s45=$S45 --mode add --take lora --w 0.1,0.2,0.3 --save $O/p_s45.npz      # s43, s44, ctl_s_avg3도 같은 명령
```

- 짝 비교의 B3 쪽은 R6가 남긴 `out/v15/R6/p_avg3x4.npz`(8B s_avg3 + X4)입니다. 먼저 R6 저장분 둘로 R6 값("avg3x4 − c4x4 +0.0067 [−0.0015, +0.0159] P 0.955")이 그대로 나오는지 봅니다. 공용 도구 md5가 R6 때(`3606383a…`)와 다르면 B3 쪽도 같은 판으로 다시 계산해 짝을 맞춥니다.
- 짝 도구는 `analysis_v15/R6_8b_seed3/pair2.py`입니다(`analysis_v15/B3_bundle/pair.py`와 같은 계산: 공용 도구의 `Base.delta`, 프롬프트 150개 paired bootstrap 1,000회).

### 미리 적는 해석

| 번호 | 재는 값 | 미리 적는 문장 |
|---|---|---|
| ① | 짝 Δ = SK BA(8Bavg3 + X4) − SK BA(C4avg3 + X4), P = P(Δ > 0). 고침·망침·fold 수도 적음 | **P ≥ 0.95** → "8B 몫이 대조와 갈림". 아니면 → "못 가림"(B3의 이득은 X 슬롯 + 아무 LoRA 더하기로 적음) |
| ② | s45 단독 더하기의 nested SK Δ, 그리고 세 시드(s43, s44, s45) 단독 더하기 nested SK Δ의 평균과 표본 SD(n−1) | 숫자만 적습니다 |

- ①은 R6의 P 0.955(대조 두 시드)가 대조 세 시드에서도 P ≥ 0.95로 남는지를 봅니다.
- +0.007보다 작은 Δ에는 "잡음 안"이라고 적습니다.
- 보고만 하는 값(판정에 쓰지 않음): s45 단독 OOF BA와 fold별 값, 몫별 SK Δ, 대조(C4avg3 + X4)의 대 V11 값·고침·망침·f·작은 묶음 경로 Δ, 대조 세 시드 − 대조 두 시드의 짝 차이, ctl_s_avg3 단독 더하기, 시드 사이 1순위 불일치 비율, REF43 차이.
- 채택·기각·묶음 판정은 S1이 합니다. 이 세션은 ①의 문장과 ②의 숫자를 냅니다. 제출은 없습니다.

## 7. 삭제 (판정 입력이 나온 뒤)

| 지우는 것 | 남기는 것 |
|---|---|
| smoke 산출물 `out/v15/R6b/smoke/`, 작업 폴더 `out/v15/R6b/work/`(실행 사본·임시 파일. 안의 `logs/pings.log`는 `vmlogs/`로 옮김), fetcher 임시 폴더 `out/v15/R6b/.tmp/` | fold 가중치 5개, OOF(s45, ctl_s_avg3), `--save` npz, 로그(`S45.log`, `REF43.log`, `fetch.log`, `vmlogs/`), 실행된 노트북, result.md |

fold 중간 체크포인트는 없습니다(이어 하기 단위가 fold 가중치이고, 그것은 최종 가중치라 남깁니다). 지운 경로와 크기는 result.md "삭제함" 줄에 적습니다.
