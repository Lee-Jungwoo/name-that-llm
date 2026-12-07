# 실험 v18-H2 설계: (가) H11 가중 탐침 커널 + (나) Llama(v16-H5) 넣은 커널 틀

- T1 세션 "실험 v18-H2"(task_ef613aa5cd8f, dispatch ctx_e436c2c638c1). 상위 S1 "가설 제안"(ctx_e33261833b1a). **제출은 S1.**
- 근거: S8 반성 8회 `out/orchestration/reflection_20261207-2220.md` 3.1·3.2, R23·R24·R25.
- 이 문서는 결과 로그(커밋 실행·E1·짝 차이)보다 먼저 커밋합니다. "(추정)"이 붙은 숫자는 실측이 아닙니다.
- **외부 가중치**: Kaggle Models 공식 `qwen-lm/qwen-3/Transformers/8b-base`·`14b-base`(4b-base는 입력 목록에만 남음) + 우리 비공개 데이터셋(우리가 학습한 어댑터·교차 인코더, (나)는 더해서 **Meta 공식 Llama-3.1-8B base 바이트 그대로 사본 `blkbeansoymilk/ntl-llama31-8b-base`**, Built with Llama, LICENSE 동봉, v18-K2). 남이 학습한 가중치 없음. `kernel_sources` 없음. docker_image 고정 없음, 새 슬러그.
- **v18 기준 구성**(R18, 판정 시점 기준): v16-H7 = H9 0.4 + H11 0.6, 게이트 입력 mix, + clean3 X. 커널 `blkbeansoymilk/ntl-v16-h7-s` v1, LB 0.655. OOF SK 0.677594(고르기 편향), 정직한 nested 0.6724.

---

## 가. H11 가중 탐침 (오늘 밤, Kaggle 커밋 실행 → S1 제출)

### 가.1 물음 (결과 전)

H7은 OOF nested +0.0108이 LB +0.034(약 3.1배)가 됐습니다. 이것이 "14B(H11) 가중이 OOF 최적보다 높아야 LB가 오른다"는 뜻인지 값 하나로 묻습니다(R25: Kaggle 빔, 결과 전 값 하나, 다시 내지 않음).

### 가.2 바꾸는 요소 하나

`ntl-v16-h7-s` v1과 **같은 코드**, 판독기 가중만 **4B 0 / H3m 0 / H9 0.2 / H11 0.8**(v16-H7: 0 / 0 / 0.4 / 0.6).

- 바뀌는 줄은 스크립트 설정 넷(`h3s_cfgs`·`h3s_mix`·`b3_x_T`·`h3s_expect`)과 주석뿐입니다. 설정 안에서 바뀌는 것은 H9·H11을 둘 다 쓰는 구성(`ii_h9_h14`·`i_h9_h14`)의 mix·X 슬롯 전체 OOF T_p·OOF 기대값·설명 글뿐입니다. H11만(`*_h14`, H11 1.0)과 14B 없는 넷((b″) 상수)은 v16-H7과 같습니다.
- 상수(T_p·기대값)는 `select_w08.py`가 v16-H7 `select_h7.py`와 같은 식(`tools/eval/ntl_eval.py` 클래스)으로 냅니다. E1 가중 고르기는 하지 않습니다(값 고정).
- 생성: `make_w08.py`가 push한 `analysis_v16/H7_ens14b/kernel_h7_s/ntl-v16-h7-s.py`(읽기만)의 설정 넷 줄만 바꿔 `kernel_w08_s/ntl-v18-h2-w08-s.py`를 씁니다. 메타는 v16-H7 메타에서 id·title·code_file만 바꿉니다.
- `check_real.py`: (1) v16-H7 스크립트와 줄 수가 같고 설정 넷 줄·주석 말고 다른 줄 0, (2) 메타 = v16-H7 메타 + id·title·code_file만 다름(docker_image 없음, 데이터셋 우리 계정, 모델 qwen-lm/qwen-3 공식, kernel_sources 없음), (3) 설정의 `ii_h9_h14` mix = H9 0.2 / H11 0.8, 그 밖 구성 일곱 가운데 `*_h14`·(b″) 여섯은 v16-H7과 같음, (4) 기대값 SK가 select 계산과 같음.

### 가.3 실행·점검

- expq `kaggle_kernel` 커밋 실행 1회(새 슬러그 `blkbeansoymilk/ntl-v18-h2-w08-s`, T4 × 2). 예상 약 50분(v16-H7 실측 50분 28초, 같은 코드).
- 끝나면 status: 커널 안 OOF 점검(blend·gate·sk_nox·gate_x·sk vs 기대, 허용 0.0005), 14B 검증 일치(≥ 0.98), 넘침, 시간, 고른 구성(`ii_h9_h14`이어야 함).
- 고른 구성이 `ii_h9_h14`가 아니면(14B·H9 못 씀) 탐침이 아니므로 "제출하지 말 것"으로 보고합니다.

### 가.4 해석 띠 (결과 전 고정, 다시 내지 않음)

| Public LB | 뜻 | 다음 |
|---|---|---|
| **≥ 0.662** (0.655 + 1 SD) | 큰 판독기 가중을 OOF 최적보다 올리는 편이 LB에 낫다 | **R24를 (나) 커널에 결과 전에 둠**: 가장 큰 판독기(H11) 가중 = E1 고른 가중 + 0.2(상한 1.0), 나머지는 비율대로 줄여 합 1 |
| 0.651 ~ 0.662 | 차이 없음 | 기록만. (나)는 E1 가중 그대로 |
| **< 0.651** | 0.6 → 0.8은 LB에 나쁨 | R24 버림. (나)는 E1 가중 그대로 |

- 기대 LB −0.004 ~ +0.008(반성 3.2, 추정). LB 1회 SD는 v16-H7 대비 고침·망침으로 `mde.py`가 냅니다(커밋 실행 뒤 OOF 짝 계산으로 result.md에, LB 전).
- 띠 안의 값으로 가설·계열을 닫지 않습니다. 이 탐침은 OOF로 고른 값이 아니므로 R18 주 입력 대신 이 장을 "결과 전 고정"으로 씁니다.
- OOF 참고(판정에 안 씀): 탐침 구성 − v18 기준 짝 차이(pair2, 고침·망침). OOF에서는 0.6 쪽이 고르기 편향으로 높을 것(추정)이라 음수여도 띠는 그대로입니다.

### 가.5 예산

Kaggle GPU 약 0.85시간(커밋 실행 1회). CPU: select 약 5분(1코어, 직접), 짝 차이 약 10분(expq).

---

## 나. Llama(v16-H5) 넣은 커널 (결과 전 준비 → H5 OOF가 오면 E1 → push)

### 나.1 가설 한 줄

v18 기준(H9 0.4 + H11 0.6 + X)에 **v16-H5 Llama-3.1-8B base 앞 24층 nf4 판독기**(PC 3060 nf4·bf16 학습, fold 5)를 셋째 판독기로 더하면 nested SK가 오르고, Kaggle T4 두 장 nf4(계산 fp16)로 9시간 안에 재현됩니다. 기대 LB +0.003 ~ +0.015(반성 3.1, 추정). v16-H6 Mistral 기각(같은 데이터·레시피면 계열보다 데이터가 오류를 정함)과 다른 점: H5는 75% 곡선 BA 0.5574로 H11 같은 점 0.5593과 같은 "H11급"(R23)입니다.

### 나.2 바꾸는 요소 (v17-H3 틀 대비)

| 항목 | v17-H3 (`ntl-v17-h3-s`, Mistral) | **v18-H2 (나)** |
|---|---|---|
| 셋째 판독기 | H6 Mistral-7B-v0.3 앞 24층, bf16 학습, **fp16 몸통** GPU마다 하나 | **H5 Llama-3.1-8B 앞 24층 L24A-Llama, PC nf4·bf16 학습 → nf4 double quant, 계산 fp16** GPU마다 하나(H3m과 같은 길) |
| 몸통 입력 | `ntl-mistral-7b-v03-base` | **`ntl-llama31-8b-base`**(v18-K2, 바이트 수·sha256 표) |
| 어댑터 | `ntl-v16-h6-weights` | **`ntl-v16-h5-weights`**(H5 끝난 뒤 올림, 비공개) |
| 토큰 | BOS 1 + 지문 383 + "\n\n" + 지문, 패딩 2 | **BOS 128000 + 지문 383 + "\n\n" + 지문, 패딩 128001**(H5 train_h5.py와 같음), 두 번째 사본만 풀링 |
| 구조 점검 | mistral, hidden 4096, 원래 32층, 남김 24, LoRA 96, 학습 10,878,994 | **llama, hidden 4096, 원래 32층, 남김 24, Linear4bit 168, LoRA 96, 학습 10,878,994** |
| 4B·H3m 추론 | 뺌 | 그대로 뺌 |
| 구성 | r_<판독기들> 일곱 + r(실패) | 그대로(MI 자리 → LL) |
| 시간 규칙 | R22(14B fold 3 몫 먼저 뺌) | 그대로 + **Llama 몸통 첫 읽기 약 1.2시간**은 경과 시간에 들어감(읽기가 시간 규칙 앞) |

- 계산 dtype: 기본 `nf4-fp16`(T4에서 bf16보다 약 8배 빠름, H3s 실측). **단위마다 검증 일치 ≥ 0.98이고 비정상 0이 아니면** 그 판을 버리고 `nf4-bf16`으로 한 번 다시 올려 검증합니다(H3m의 fp16 → bf16 길). 둘 다 못 미치면 Llama 없이(`r_h9_h14` = v18 기준 구성).
- 바뀌는 코드: `make_h2.py`(v17-H3 `make_h3.py` 사본, MI → LL), `h2_cell_ll.py`(v17-H3 `h3_cell_mi.py` 사본에 nf4 몸통·Llama 토크나이저·파일 표), `select_h2.py`, `smoke_h2.py`, `check_real_ll.py`, `upload_h5_ds.sh`, `after_h5.sh`, `run_pair_ll.sh`. 원본(v17-H3·v16-H7·v16-H5 파일)은 고치지 않습니다.

### 나.3 E1·가중 고르기 (결과 전 고정)

- E1(서버 expq, 1코어): `run_e1.sh next`는 4B·H3m2를 늘 넣고 H11·H5 자리가 없어 v17-H3처럼 `one`으로 판독기 셋만 잽니다(E1 스크립트는 고치지 않음):
  - `run_e1.sh one v18h2_H9_H11_H5_x "H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof,H11=out/v15/H11/oof.npz:oof,H5=out/v16/H5/oof.npz:oof" x mix` (가중 고르기 입력)
  - 같은 것 X 없는 판(참고).
- **고르는 규칙**(v16-H7·v17-H3과 같음): X 판 nested SK > 같은 가중 1/3 SK + 0.001이면 nested(fold 5개가 고른 가중 중 가장 많은 것, 같은 수면 OOF 전체 SK가 높은 것), 아니면 같은 가중 1/3.
- **R24**: (가) LB ≥ 0.662이면 고른 가중에서 H11 가중 + 0.2(상한 1.0), H9·H5는 같은 비율로 줄여 합 1. (가) LB가 push 때까지 없으면 R24 없이 push하고, 그 뒤 LB ≥ 0.662가 나오면 설정 넷 줄만 바꿔 다시 push(R16′과 같은 식).
- **실패 기준(결과 전, R23)**: **H5 단독 OOF BA < 0.6276 이고 nested < 0** 이면 커널에 넣지 않고 push하지 않습니다. 여기서 nested = E1 X 판 nested SK(H9+H11+H5) − v18 기준 구성 SK 0.677594(v16-H6 판정과 같은 정의).
- 고른 가중에서 **H5 몫이 0**이면 그 구성은 v18 기준과 같으므로 push하지 않고 보고만 합니다.

### 나.4 판정 틀 (R18 주 입력)

**판정 입력(주) = 커널 구성(H9 / H11 / H5 고른 가중(R24 포함), X 판) − v18 기준 구성(H9 0.4 / H11 0.6 + X) 짝 차이 SK Δ**(`pair2.py`, 프롬프트 150개 paired bootstrap).

| 판정 | 기준 |
|---|---|
| 채택 후보 | Δ ≥ +0.007 그리고 95% 구간 아래 끝 > 0 |
| 묶음 후보 | 0 < Δ < +0.007 (잡음 안) |
| 기각 | Δ ≤ 0, 또는 나.3 실패 기준 |

- 함께 적는 것(판정에 안 씀): nested·같은 가중 1/3 SK(대 V11), H5 단독 OOF BA(대 H9 0.6227·H11 0.6376·H6 0.6205), 1순위가 H9·H11과 다른 비율, 작은 묶음 경로 Δ, 고침·망침, f.
- U2: H5 단독 ≥ 0.60이면 주 분기 강화 후보라 S1이 제출을 정합니다(LB 한 번으로 기각 안 함). 제출 전 띠는 `mde.py --fix --broke`로 내어 push 전에 이 문서에 덧붙입니다(반성 3.1: LB < 0.648이면 nf4 → fp16 경로를 먼저 의심).

### 나.5 커널 안 점검 (커밋 실행, 공개 test 3행)

| 점검 | 기준 | 못 미치면 |
|---|---|---|
| Llama 몸통 파일 | safetensors 4개 바이트 수 + config·tokenizer·tokenizer_config md5 = K2 표 | Llama 없이 |
| Llama 토크나이저 | `"\n\n"`·`"Hello world"` id = 서버에서 미리 잰 값, BOS 128000 `<\|begin_of_text\|>`, 128001 `<\|end_of_text\|>`, 어휘 128,256 | Llama 없이 |
| Llama 검증 행 1순위 일치 (PC nf4·bf16 OOF 대비) | 단위마다 ≥ 0.98, 비정상 로짓 0, 풀링 은닉 NaN·inf 0 (fp16 → 못 미치면 bf16 한 번) | Llama 없이 (`r_h9_h14`) |
| 14B·H9 | v16-H7과 같음 | 그 판독기 없이 |
| 커널 안 OOF 재현 | select 기대값과 차이 ≤ 0.0005 | 보고 |
| 시간 | 숨은 test 6,000행 예상 < 9시간 | 시간 규칙(R22) |

### 나.6 예상 시간 (숨은 test, 추정)

| 구간 | 4,000행 | 6,000행 | 근거 |
|---|---|---|---|
| n-gram + DeBERTa·X | 0.77 | 0.77 | (b″) 실측 |
| H9 fold 5 | 0.46 | 0.69 | H7 커밋 실측 |
| **Llama 몸통 첫 읽기** | **1.2** | **1.2** | v17-H3 Mistral 14.5GB 73.6분 (추정: Llama 16GB) |
| Llama nf4-fp16 fold 5 (두 장, 장마다 최대 3) | 0.6 | 0.9 | H3m L18A nf4-fp16 0.12~0.13초/행 × 24/18층 ≈ 0.17초/행 (추정) |
| H11 14B fold 5 + 읽기·검증 | 1.85 | 2.74 | H7 커밋 실측 |
| 여유 | 0.2 | 0.2 | |
| **합** | **약 5.1시간** | **약 6.5시간** | 9시간 안. 넘치면 R22(14B fold 3) |

- nf4-bf16로 떨어지면 Llama가 약 8배 느려(추정) 시간 규칙이 Llama fold를 줄입니다(판독기는 남김, `ll_min_folds` 1).

### 나.7 CPU smoke (`smoke_h2.py`, expq, 가짜 작은 Llama + 진짜 토크나이저)

작은 무작위 Llama 32층(hidden 32, 머리 4 / KV 2, seed 0, 이 점검이 만듦) + 진짜 Llama-3.1-8B 토크나이저 파일(가중치 없음, PC 원본에서 `tokenizer.json`·`tokenizer_config.json`·`special_tokens_map.json`·`config.json`만 복사)을 H5 자리에, v17-H3 smoke의 작은 18층(H9)·40층(14B)을 그대로. CPU 장치 둘(nf4 대신 fp32 = "cpu" 판, 경로만 봄). 가짜 H5 어댑터 5개·가짜 OOF(바탕 진짜 H9 OOF, fold 0·1 행만 그 어댑터로 계산), 진짜 데이터.

| 경우 | 기대 |
|---|---|
| A 전체 | 끝 표시, 구간 순서(… h9 → ll_start → ll_ready → ll → h14 …), 4B·H3m 몸통 안 읽음, Llama 검증 일치 1.0, fold 5개 test = 따로 계산한 값, 구성 `r_h9_ll_h14`, 제출 파일 |
| TK 토크나이저 어긋남 | Llama 없이 `r_h9_h14` |
| R 일치 미달 | (두 dtype 모두 미달) Llama 없이 `r_h9_h14` |
| T 시간 규칙 | Llama k = 2, 14B 몫 뺀 뒤 |
| E 어댑터 없음 / 몸통 없음 | Llama 없이 |
| Z test 비정상 fold | 그 fold 뺌 |
| F 단위 1 실패 | 이어 돌림 |
| H·X·N·0 | `r_ll_h14`·`r_h9_ll`·`r_h9`·커널 실패 |
| D 채점 재실행 길 | 끝까지 |

로그 `logs/smoke_h2_<판>.log`, 끝 `== SMOKE H2 끝 ==`. 산출 `out/v18/H2/smoke_<판>/`(판정 입력 뒤 지움). nf4 경로 자체(bitsandbytes·dtype)는 CPU에서 못 보므로 H3m 커널 경로(`h3k_build` nf4 분기, Kaggle 실측)를 그대로 따릅니다.

### 나.8 예산

- Kaggle GPU: 커밋 실행 1회 약 2.0 ~ 2.5시간(v17-H3 1.89시간: Mistral 첫 읽기 73.6분 포함, 추정). R24로 다시 push하면 1회 더. (가)와 합해 약 3 ~ 3.5시간 — S1 지시의 두 커널이라 그대로 진행하고, 셋째 실행이 필요하면 status "결정 요청"(기본값: 하지 않음).
- CPU(expq): smoke 약 50분, 데이터셋 올리기 약 10분, E1 두 판 각 약 22분, select·pair 약 15분 → 약 2시간(추정).

## 보고·지우기

- design 커밋 뒤 (가) 커밋 실행 끝, (나) smoke 끝·push 때 S1에 status. 결과는 `result.md`(로그 숫자 그대로), `EXPERIMENTS.md` "실험 18-H2". 끝나면 worker_done.
- 지움(판정 입력 뒤): `out/v18/H2/smoke_*`, 데이터셋 하드 링크 폴더 `out/v18/H2/h5ds/`. 남김: 커널 출력, 평가 npz, 로그.
