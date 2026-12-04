# 재는 일 v15-R3 설계: 8B 예산 A LoRA Stage 2 시드 반복 (seed 1042)

T1 세션 "재는 일 v15-R3" (dispatch ctx_8e32f111c999, 상위 S1 ctx_e33261833b1a). 2026-12-04 작성.
이 문서는 결과 로그보다 먼저 커밋합니다. 결과가 나온 뒤 아래 기준을 바꾸지 않습니다. 제출은 없습니다.

## 1. 무엇을 재나

한 줄: v12-H6 8B 예산 A OOF를 v15 블렌드에 넷째 분기로 더했을 때의 이득(nested SK Δ +0.0063)이 **Stage 2 시드 하나의 운인지**를 잽니다.

| 항목 | 값 |
|---|---|
| 근거 숫자 | `analysis_v15/budget_ladder.md` 6절: seed 42 OOF 더하기 nested(w 0.3) SK Δ +0.0063 [−0.0007, +0.0134], P(Δ>0) 0.962, Δ>0 fold 5/5, 고침 55 / 망침 38, f 0.035 |
| 이 세션의 재현 (12-04, 지금 도구) | 같은 명령으로 다시 계산: SK 0.6509, Δ +0.0063 [−0.0007, +0.0134], P 0.962, fold 5/5, 고침 55 / 망침 38, f 0.0345, 작은 묶음 경로 Δ +0.0053 [−0.0003, +0.0110] P 0.969 |
| 바꾸는 요소 (하나) | Stage 2 seed 42 → **1042** (`lora_stage2_seed`: Stage 2의 배치 순서와 dropout 난수) |
| 그대로인 것 | 베이스, Stage 1 어댑터, fold 분할(`CFG["seed"]` 42), Stage 2 설정(2 epoch, lr 5e-5, 헤드 lr 5배, 마이크로 배치 1 × 누적 8, fp16), 풀링·입력(echo) |
| 주의 | v13-H1: 둘째 LoRA(v4 4B) 더하기는 SK +0.0033이었지만 LB −0.005였습니다. 그래서 숫자 하나로 넘기지 않고 시드 반복과 작은 묶음 경로를 같이 봅니다 |
| 쓰임 | 묶음 B2(R1 (다))의 8B 요소. 두 시드 평균 OOF(`s_avg`)는 B2에 그대로 쓸 수 있습니다 |

## 2. 외부 가중치

| 칸 | 값 |
|---|---|
| 외부 가중치 | 베이스 사전학습 모델 `Qwen/Qwen3-8B-Base` (Qwen 공식 원본, Hugging Face revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`). 남이 학습한 가중치·어댑터 없음 |
| 확인 | VM에서 받은 safetensors 5개의 sha256을 `out/v15/H3/s2_feas.json`의 값과 비교합니다(다르면 멈춤) |
| 우리 가중치 | Stage 1 어댑터 `out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1.pt` (md5 `07c0e300e5f1c48de18001b83bbb1ebe`), 탐침 결과 `out/v12/H6/stage1/probe.json` (md5 `5139f6ab6583592ec85252278bc67b74`, P2 = 마이크로 배치 1 × 누적 8, checkpointing 끔). 읽기만 합니다 |

## 3. 데이터·예산

| 항목 | 값 |
|---|---|
| 데이터 | 대회 train 2,699행(프롬프트 150개). fold는 `analysis_v4/oof_v4.npz`의 `fold`(커널 분할, 실행 사본에 2,699자리로 넣음) |
| 학습 | Stage 2만. fold 0~4, fold마다 540스텝(행 약 2,159개 × 2 epoch ÷ 실효 배치 8) |
| 만들지 않는 것 | 전체 학습 모델(full)과 그 test 로짓. `lora_test="folds"`, `lora_fold_subset=[0, 1, 2, 3, 4]`. (원 코드는 fold마다 공개 test.csv 3행을 추론해 조각에 넣습니다. 이 값은 쓰지 않습니다) |
| 저장 | fold 가중치 5개(각 약 33MB), fold별 OOF 조각 5개, 합친 OOF `out/v15/R3/ntl_lora_v15r3_s1042_oof.npz`(키는 v12-H6 OOF와 같음) |
| 같은 예산 비교 대상 | seed 42 실행 그 자체(`out/v12/H6/stage2/`, 단독 OOF BA 0.5834, fold별 0.5630 / 0.5907 / 0.6000 / 0.5837 / 0.5796). 예산이 같으므로 대조군을 새로 학습하지 않습니다 |

## 4. 코드

| 파일 | 내용 |
|---|---|
| `make_r3_run.py` | `analysis_v12/H6_qwen8b_lora/make_h6_run.py`의 stage2 모드를 복사해 Colab 한 장(프로세스 하나)용으로 고친 것. 학습 노트북 `name_that_llm_v12_H6.ipynb` → 실행 사본. 원본은 고치지 않습니다 |
| `colab/` | `analysis_v14/H48_recipe/colab/`(vm_chain·STOP_H·fetcher·daemon)을 복사해 경로·세션 이름(`ntl-v15r3`)만 바꾼 것 |
| `smoke_cpu.py`, `run_smoke.sh` | CPU 점검(작은 가짜 Qwen3) |
| `avg_seeds.py` | 두 시드 OOF 로짓의 단순 평균(`s_avg`) npz를 만듭니다. ids로 줄을 맞추고 y·fold가 같은지 확인합니다 |

실행 사본에서 학습 노트북과 다른 곳(모두 "실행 사본 전용" 주석):

1. 맨 앞 셀: Colab 경로, 베이스 받기(revision 고정)와 sha256 확인, `NTL_CFG`(seed·태그·fold 부분 실행).
2. fold 분할: 커널 분할을 그대로 씀(v12-H6 K2와 같은 줄).
3. Stage 1 파일 이름: 태그와 관계없이 `ntl_lora_v12h6_8b_stage1.pt`를 읽고, md5가 위 값인지 확인합니다.
4. fold를 시작하기 전에 `NTL_STOP_AT`까지 33분(fold 하나 약 32.3분)보다 적게 남았으면 멈춥니다("== R3 STOP =="). 다음 VM이 받아 둔 fold 가중치에서 이어 합니다. 끝난 fold는 다시 학습하지 않습니다(원 코드의 이어 하기).
5. 점검 군 REF42에서만: Stage 2 fold 0을 seed 42로 108스텝만 돌리고 멈춥니다(아래 5절).

학습 식(`train_stage`, 손실, 옵티마이저, 스케줄, 배치 만들기)은 고치지 않습니다.
fold 안 중간 BA 점검은 넣지 않습니다(seed 42 실행과 같은 코드 경로를 지키기 위해서입니다). 남는 중간 점검은 54스텝마다의 손실 10줄 × fold 5개와 fold 끝 단독 BA 5개입니다.

## 5. 점검

### 5.1 CPU smoke (서버, 작은 가짜 Qwen3, 직접 실행)

실제 8B(앞 18층 fp32 약 16GB)는 이 서버에서 돌릴 수 없습니다. 그래서 CPU에서는 손실이 아니라 **배치 순서**를 원 로그와 맞춥니다.

| 점검 | 통과 조건 |
|---|---|
| 배치 순서 해시 (seed 42) | 실행 사본이 찍는 "seed 42" 해시 5개가 원 로그(`out/v12/H6/stage2/ntl-v12h6-8b-stage2.log`)와 같음: fold 0 `57470f0cb9dc`, 1 `1a382f18d371`, 2 `a92fc7f5ff94`, 3 `724b5e4d4e8f`, 4 `fd058ca6321d` (토크나이저·데이터·fold·배치 코드가 같다는 뜻) |
| 실행 seed | "실행 seed 1042" 해시가 seed 42 해시와 다름(5 fold 모두) |
| Stage 1 | 다른 md5의 Stage 1 파일이면 멈춤. 탐침 결과(1 × 8)가 CFG에 들어감 |
| 산출물 | fold 가중치 5개, 조각 5개, 합친 OOF(2,699 × 18, 키·ids·fold·y가 `oof_v4`·`oof_v10`·seed 42 OOF와 같음). full·test_full 파일 없음. 끝 표시 "== R3 TRAIN DONE v15r3_s1042 ==" |
| 멈춤·이어 하기 | `NTL_STOP_AT`이 가까우면 "== R3 STOP ==", 다시 돌리면 저장된 fold를 쓰고 남은 fold만 학습 |
| REF42 | 108스텝에서 멈춤, 기대값과 비교하는 줄이 나옴. 같은 실행을 두 번 돌리면 손실이 같음(seed 42 경로가 결정적) |
| `avg_seeds.py` | 같은 OOF 두 개의 평균 = 그 OOF, 줄 순서를 섞어도 같음 |

**5.1 개정 (12-04 23시, GPU 실행 전, 결과 없음).** 위 표의 첫 줄(seed 42 해시 5개가 원 로그와 같음)은 이 서버에서 확인할 수 없습니다.

- 본 것: 실제 8B 토크나이저(공식 revision 49e3418f의 `tokenizer.json`, md5 `3f99a313…` = v15-H3 기록)로 센 train 지문의 토큰 수는 x86 PC의 기록(`out/v15/H3/s2_feas.json` `len_train`: 평균 146.80066691367173, 중앙값 130, 최대 381)과 끝자리까지 같습니다. 그런데 해시는 fold 0이 `5a192ea77327`로 원 로그 `57470f0cb9dc`와 다릅니다.
- 까닭(추정): 배치 만들기(`make_batches`)가 50개 묶음 안에서 `np.argsort`(안정 정렬 아님)로 길이순 정렬을 합니다. 길이가 같은 지문의 순서가 이 서버(aarch64)와 Kaggle·Colab(x86)에서 다릅니다. 이 서버에서 기본 argsort와 안정 정렬의 결과가 다른 것은 확인했습니다.
- 근거: 같은 4B 설정(배치 4)의 seed 42 fold 0 해시는 Kaggle(v12-H4)과 Colab(v14-H12 C0, v14-H48 C0_42, v14-H14)에서 모두 `036883cbd234`로 같고, 이 서버의 smoke 로그들만 다릅니다.
- 바꾼 것: CPU smoke는 (가) 토큰 수가 x86 기록과 같은지, (나) 해시가 fold마다 다르고 다시 계산해도 같은지, (다) seed 1042 해시가 seed 42 해시와 다른지를 봅니다. **원 로그와의 해시 비교는 VM에서 합니다**: REF42가 fold 0을 비교하고(다르면 멈춤, 5.2 그대로), S1042 로그가 fold마다 찍는 "seed 42" 해시 5개를 원 로그와 비교해 result.md에 적습니다(보고만: seed 1042 실행에는 맞춰야 할 순서가 없습니다).
- REF42의 "같은 실행을 두 번" 점검은 뺐습니다(1코어에서 한 번에 2.7분). 대신 비교 규칙(같음·가까움·다름)을 같은 로그에 기대값만 바꿔 점검합니다.
- smoke는 약 9분이라 직접 돌리지 않고 expq cpu 작업으로 냅니다(첫 시도는 직접 돌렸다가 5분을 넘겨 약 10분에서 멈췄습니다. 로그 `logs/smoke_cpu_try1_stopped.log`).
- 7절의 해석 ①②와 5.2절의 기준은 그대로입니다.

### 5.2 GPU 재현 점검 REF42 (VM에서 본 학습 전에, 약 8분)

Stage 2 fold 0을 **seed 42**로 108스텝만 돌려 원 로그와 비교합니다.

| 원 로그 값 (Kaggle T4, torch 2.11.0, transformers 5.20.2) | 값 |
|---|---|
| 첫 epoch 배치 순서 해시 | `57470f0cb9dc` |
| 첫 갱신 LoRA B grad norm | 2.710e+00 |
| 54/540 손실(지수 이동 평균) | 1.687 |
| 108/540 손실 | 1.476 |

| 결과 | 조건 | 다음 |
|---|---|---|
| 같음 | 해시 같음, grad norm 차이 ≤ 1%, 두 손실 차이 ≤ 0.005 | 본 학습 |
| 가까움 | 해시 같음, grad norm 차이 ≤ 10%, 두 손실 차이 ≤ 0.05 (라이브러리 판이 달라 생기는 fp16 차이로 봄, 추정) | 본 학습. 결과에 차이를 적음 |
| 다름 | 그 밖 | **멈춤**(체인 중단, "== R3 REF42 FAIL =="). S1에 status로 알림. 베이스나 어댑터가 다르게 읽혔다는 뜻입니다 |

## 6. 실행 (Colab T4)

| 항목 | 값 |
|---|---|
| 경로 | S4(`ctx_ea59e09f0ee3`)에 요청 + `out/orchestration/requests.md`. 세션 이름 `ntl-v15r3`. `pgv4-*`는 건드리지 않습니다. 자리가 없으면 기다립니다(Kaggle로 옮기지 않음) |
| 체인 | `REF42,S1042`. `STOP_H` 3.7 (VM 시작 + 3.7시간) |
| 시간 추정 | 준비·베이스 받기 약 15분 + REF42 약 8분 + 본 학습 5 × (학습 29.5분 + OOF 추론 2.7분) ≈ 161분. 합계 **약 3.1시간, VM 1개**. VM이 일찍 사라지면 VM 2에서 남은 fold만 |
| GPU 승인 | Colab 6시간 안. 넘을 것 같으면 멈추고 "결정 요청" |
| 서버로 받기 | fold가 끝날 때마다(약 32분 간격) fold 가중치와 OOF 조각을 `out/v15/R3/`로 받습니다(fetcher) |
| CPU | smoke(직접, 1코어) + 평가 2회(각 약 1분, 0.2GB, 직접) |
| 디스크 | 서버에 약 0.2GB 추가(fold 가중치 5 × 33MB + 로그) |

## 7. 평가와 미리 적는 해석

```bash
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand s1042=out/v15/R3/ntl_lora_v15r3_s1042_oof.npz --mode add --take lora --w 0.1,0.2,0.3
.venv/bin/python analysis_v15/R3_8b_seed/avg_seeds.py   # s42와 s1042 로짓의 단순 평균 -> out/v15/R3/ntl_lora_v15r3_savg_oof.npz
.venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand s_avg=out/v15/R3/ntl_lora_v15r3_savg_oof.npz --mode add --take lora --w 0.1,0.2,0.3
```

- 판정에 쓰는 값은 nested 줄(fold 밖 SK로 몫을 고름, 0 포함)입니다. `s_avg`는 두 시드의 원 로짓(온도 1)을 행마다 평균한 것입니다.
- 평가 도구의 판(`tools/eval/ntl_eval.py`의 md5)과 기준 재현 줄을 result.md에 적습니다.

| 번호 | 미리 적는 해석 |
|---|---|
| ① | **s1042 nested SK Δ > 0 이고 Δ>0 fold ≥ 4/5** → "8B 더하기 이득은 시드에 안정"으로 적습니다. 아니면 "시드 운 포함"으로 적고, B2에서 8B 요소의 몫을 그만큼 낮춰 봅니다 |
| ② | s_avg의 nested SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, 작은 묶음 경로 Δ를 **보고만** 합니다. S1이 B2(R1 (다)) 결과와 같이 묶음 판정에 씁니다 |

- +0.007보다 작은 Δ에는 "잡음 안"이라고 적습니다.
- 보고만 하는 값: s1042 단독 OOF BA와 fold별 값(seed 42 0.5834와의 차이), 두 시드의 1순위 불일치 비율, 몫 0.1·0.2·0.3 각각의 SK Δ, REF42 차이.
- 채택·기각·묶음 판정은 S1이 합니다. 이 세션은 ①의 문장과 ②의 숫자를 냅니다. 제출은 없습니다.

## 8. 삭제 (판정 입력이 나온 뒤)

| 지우는 것 | 남기는 것 |
|---|---|
| smoke 산출물 폴더 `out/v15/R3/smoke/`, 작업 폴더 `out/v15/R3/work/`(실행 사본·조각 임시 파일), fetcher 임시 폴더 `out/v15/R3/.tmp/` | fold 가중치 5개, OOF(조각·합친 것·s_avg), 로그(`S1042.log`, `REF42.log`, `vmlogs/`), 실행된 노트북, result.md |

이 실험에는 fold 중간 체크포인트가 없습니다(이어 하기 단위가 fold 가중치이고, 그것은 최종 가중치라 남깁니다).
지운 경로와 크기는 result.md "삭제함" 줄에 적습니다.
