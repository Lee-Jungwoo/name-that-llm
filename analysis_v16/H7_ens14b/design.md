# 실험 v16-H7 설계: 4B + 8B(H3m2·H9) + 14B(H11) 판독기 앙상블 제출 커널

- 요청: S1 "가설 제안"(dispatch ctx_e33261833b1a), 이 세션 task_462030ae11ab / dispatch ctx_f238a1a2f222. 등급 T1(새 학습 없음, 커널·평가). **제출은 S1.**
- 근거: spec_v16 S1 규칙 (5)("48시간 안에 4B + 8B + 14B 판독기 fold 평균 앙상블 제출"), S8 반성 3·4회 3.3(b)(기대 LB +0.003 ~ +0.015), U2(주 분기 강화 후보는 문턱과 별개로 제출 후보).
- 이 문서는 결과 로그보다 먼저 커밋합니다. "(추정)"이 붙은 숫자는 실측이 아닙니다.

## 1. 가설 한 줄

(b″)(4B / H3m 두 시드 / H9 같은 가중 1/3 + clean3 X, 커널 `ntl-v15-h3s-b3`, OOF SK 0.6616)의 LoRA 자리에 **v15-H11(Qwen3-14B-Base 앞 27층 L27A, Colab bf16, fold 5개)** 판독기를 넷째 구성원으로 더하면 nested SK가 (b″)보다 오르고, 이것이 커널 안에서(T4 두 장, 9시간 안) 재현된다.

## 2. 바꾸는 요소 하나

LoRA 자리 판독기 앙상블에 **14B(H11) 판독기 하나를 더함**. 블렌드 0.2 / 0.6 / 0.2, 회사 게이트, G2 중심화, Sinkhorn, clean3 X 슬롯, 4B·H3m·H9 추론은 (b″) 그대로입니다.

| 항목 | (b″) | v16-H7 |
|---|---|---|
| 판독기 | 4B, H3m2(fold 10), H9(fold 5) | + **H11(14B L27A, fold 5)** |
| 가중 | 같은 가중 1/3 | 3장 규칙으로 고름(같은 가중 1/4 또는 nested) |
| 14B 몸통 | – | 4.2장(기본 fp16 두 장 나누기, H2 결과로 정함) |
| 커널 바탕 | `kernel_b2` 노트북 + 바꾼 셀 | `kernel_b3` 노트북(md5 대조) + 바꾼 셀(4장) |

## 3. 가중 고르기 (결과 전 고정)

평가는 `tools/eval/ntl_eval.py`의 판독기 앙상블 모드만 씁니다(E1과 같은 식, 게이트 입력 mix, clean3 X).

1. `run_e1.sh`의 `next`에는 H11 자리가 없습니다(H8·H9·H7만). 그래서 같은 판독기 문자열로 `run_e1.sh one`을 씁니다(H11 design 10.6 V2와 같음, E1 파일은 고치지 않음):
   - `bash analysis_v15/E1_reader_ensemble/run_e1.sh one next_4B_H3m2_H9_H11 "4B=…,H3m2=…,H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof,H11=<H11 oof npz>:oof" - mix`
   - 같은 것에 `x`(clean3 X) 판. 판독기 넷이라 0.1 격자(286개)이고, 로그에 nested 줄과 "같은 가중 1/4" 줄이 함께 나옵니다.
2. **고르는 규칙**(X 판 기준): 같은 가중 1/4의 SK를 Seq, nested SK를 Snest라 합니다.
   - Snest > Seq + 0.001이면 nested를 씁니다. 커널 가중 = fold 5개가 고른 가중 가운데 가장 많이 나온 것(같은 수면 OOF 전체 SK가 높은 것, select_h3s_b3.py와 같은 규칙).
   - 그 밖에는 **같은 가중 1/4**(고르기 편향 없음 우선).
   - 0.001은 BA 한두 행 크기의 흔들림을 넘는 차이만 nested로 보겠다는 뜻입니다.
3. 짝 차이(pair2, 프롬프트 150개 paired bootstrap, 고침/망침): 고른 H7 구성 − (b″) 같은 가중 1/3, H7 − V11. 두 구성 모두 `--readers-w` 고정입니다(`run_pair_h7.sh`).
4. 대체 구성(커널이 실행 중 고름, 4장): 14B를 못 쓰면 (b″) 구성 그대로(상수는 `h3s_b3_config.json` 원문). H9를 못 쓰고 14B를 쓰면 H9 몫을 빼고 남은 가중을 다시 정규화합니다. H3m fp16 미달(seed 42 5개)도 같은 가중을 씁니다. 대체 구성 넷의 X T·OOF 기대값은 `select_h7.py`가 냅니다.

## 4. 커널 (`make_h7.py` → `kernel_h7/ntl-v16-h7.ipynb`)

- 바탕: `analysis_v15/H3s_kernel/kernel_b3/ntl-v15-h3s-b3.ipynb`(push·제출한 판, md5 `fd956e59…` 대조, 읽기만). 바꾸는 곳은 모두 문자열 치환 한 번씩이고, 나머지 셀은 한 글자도 같음을 assert합니다.
- 셀 0 머리말, 셀 8 설정(구성 여덟, 가중 dict에 H14 자리, 14B 설정, 4B 베이스 찾기 고침), 새 셀 둘(마크다운, 14B 실행) = H9 실행 셀 뒤, 섞기 셀(판독기 넷), 요약 셀 끝 14B 기록, 메타데이터(id, H11 데이터셋, 14B 모델).
- **4B 베이스 찾기 고침**: v15 셀은 `base_preference=["4b-base", …]`를 경로의 부분 문자열로 찾습니다. 14B 입력 경로(`…/14b-base/1`)에도 "4b-base"가 들어 있어, 4B 자리에 14B가 잡힐 수 있습니다. 그래서 `"/4b-base/"`처럼 경로 조각 경계를 넣습니다(다른 셀은 안 바꿈).

### 4.1 14B 판독기 셀 (H9 셀과 같은 틀)

1. H11 fold 어댑터 5개·OOF(bf16, Colab)를 데이터셋 `blkbeansoymilk/ntl-v15-h11-weights`(비공개, 우리가 학습)에서 찾습니다. OOF의 ids·y·라벨·fold가 H3m OOF와 같아야 합니다.
2. 몸통: Kaggle 공식 `qwen-lm/qwen-3/Transformers/14b-base/1`, 앞 27층, 깊이 [2, 4, 6, 8, 12, 16, 20, 27], LoRA q·k·v·o r 16 α 32(108개), 학습 파라미터 14,974,994개, 마지막 norm 빼기(H11 `train_h11_run.py`와 같은 구조). 어댑터의 cfg(struct L27A, keep_layers, depths, echo, max_len, lora_pool_mode "full" 등)·라벨·seed 42·fold·키 집합을 대조합니다.
3. 검증 행 점검: 단위마다 첫 fold 어댑터로 그 fold 검증 행(540행 안팎)을 계산해 H11 OOF(bf16)와 1순위 일치, BA, 로짓 최대 차이, NaN·inf 로짓 행, 풀링 깊이 은닉 상태의 NaN·inf 수와 최대 |h|를 잽니다.
4. **쓰는 조건**: 단위마다 일치 ≥ 0.98, 비정상 로짓 행 0, 은닉 상태 NaN·inf 0. 못 미치면 14B 없이 (b″) 구성으로 갑니다(알림 기록, 멈추지 않음).
5. **시간 규칙(fold 수 줄이기)**: 검증 행 속도 s(초/행, 단위마다)로 fold 하나의 test 시간 = test 행 x s를 셉니다. 남은 시간 = 8.0시간(`h3s_budget_h`) − 경과 − 0.25시간(`h14_rest_h`, 블렌드·게이트·X·제출)입니다. 단위마다 들어가는 fold 수의 합을 k라 하고, **k = min(5, 그 합)** 개 fold(0번부터)만 test 추론합니다. k < 1이면 14B를 쓰지 않습니다. 추론 중에도 "경과 + 그 단위의 fold 평균 시간 > 8.0 − 0.25"면 다음 fold를 건너뜁니다.
6. test 로짓에 비정상 행이 있는 fold는 평균에서 뺍니다(기록). 14B test = 남은 fold 로짓 평균, 14B OOF = H11 OOF 파일입니다. 구성 = (그때 구성)_h14.
7. 한 단위 스레드가 실패하면 남은 fold를 다른 단위에서 이어 돌립니다(nf4 판). 모두 실패하면 이미 끝난 fold만 쓰고, 끝난 fold가 없으면 14B 없이 갑니다.

### 4.2 14B 몸통 방식 (v16-H2 결과로 정함)

| H2 결론 | 커널 `h14.mode` | 단위 |
|---|---|---|
| F(fp16 두 장 나누기, 기본) | `fp16-split` | 하나(GPU 0 = 임베딩 + 층 0~12, GPU 1 = 층 13~26 + LayerNorm·머리; `device_map`) |
| N(nf4-fp16) | `nf4-fp16` | GPU마다 하나(fold 둘 동시) |
| 경로 없음 / H2 안 나옴 | `fp16-split` 그대로 | H11 design 10.5 추정 0.38초/행·fold로 셈. 커널 안 시간 규칙(4.1의 5)이 fold 수를 줄임 |

- H2 결과(ctx_2f341de2b1b9)는 커밋 실행 전에 이 표대로 설정 한 줄만 바꿉니다. 판정 기준과는 무관합니다.

### 4.3 커널 안 점검 (커밋 실행, 공개 test 3행)

| 점검 | 기준 | 못 미치면 |
|---|---|---|
| 14B 검증 행 1순위 일치(H11 bf16 OOF 대비) | ≥ 0.98 (단위마다) | 14B 없이 (b″) 구성 |
| fp16 넘침 | 검증·test 로짓 NaN·inf 행 0, 풀링 은닉 상태 NaN·inf 0 | 14B 없이 (검증) / 그 fold 뺌 (test) |
| 커널 안 OOF 재현 | 블렌드·게이트·SK(X 없이)·X 뒤·SK 차이 ≤ 0.0005(`select_h7.py` 기대값) | 보고(제출은 S1 판단) |
| 시간 | 숨은 test 4,000·6,000행 예상 끝 < 9시간(4B·H3m·H9 (b″) 실측 + 14B 검증 행 속도 x fold 수) | fold 수 줄이기(4.1의 5) |
| H3m·H9 검증 일치 | (b″)와 같음(0.98) | (b″)와 같은 대체 |

### 4.4 예상 시간 (숨은 test, 추정)

| 구간 | 4,000행 | 6,000행 | 근거 |
|---|---|---|---|
| (b″) 전체 | 2.6시간 | 3.5시간 | H3s result.md (b″) 커널 측정 |
| 14B 몸통 읽기·검증 540행 | 약 0.2시간 | 약 0.2시간 | 추정(18GB 읽기 + 540 x 0.38초) |
| 14B fold 5개 | 2.1시간 | 3.2시간 | 0.38초/행·fold(H11 10.5 추정, H2가 실측) |
| **합** | **약 4.9시간** | **약 6.9시간** | 9시간 안. 0.5초/행 넘으면 6,000행에서 fold 수가 줄어듦 |

## 5. 판정 틀 (T1 공통, 숫자 고정)

판정 입력 = **H7 구성 − (b″) 짝 차이 SK Δ**(X 판, 프롬프트 150개 paired bootstrap).

- **채택 후보**: Δ ≥ +0.007이고 95% 구간 아래 끝 > 0
- **묶음 후보**: 0 < Δ < +0.007 (잡음 안)
- **기각**: Δ ≤ 0
- 참고로만: V11 대비 Δ, 작은 묶음 경로 Δ(m3·m2·m1 평균), 고른 가중, 14B 단독 OOF BA(H3m 0.6164·H9 0.6227과 나란히).
- U2·S1 규칙 (5)에 따라 **커밋 실행은 Δ 부호와 관계없이 합니다**(4B + 8B + 14B 제출은 S1 결정). Δ ≤ 0이면 보고 맨 앞에 적습니다.
- 제출 전 띠: 고침·망침이 나오면 `tools/workflow/mde.py --fix --broke`로 예상 SD를 내 이 문서 7장에 적고 커밋합니다(LB 전). 기준 LB는 (b′) 0.619(R3).

## 6. 데이터·예산·실행

- 외부 가중치: Kaggle Models 공식 범용 베이스 `qwen-lm/qwen-3/Transformers/4b-base`·`8b-base`·`14b-base`(Qwen 공식) + 우리 데이터셋(우리가 학습한 어댑터·교차 인코더). 남이 학습한 가중치 없음. `kernel_sources` 없음. 생성기가 dataset_sources는 우리 계정, model_sources는 `qwen-lm/qwen-3/Transformers/`만인지 assert합니다. **docker_image 고정 없음**(12-06 고정 이미지 QUEUED).
- 새 데이터셋 `blkbeansoymilk/ntl-v15-h11-weights`(비공개): `ntl_lora_v15h11_fold{0..4}_s42.pt` + `ntl_lora_v15h11_oof.npz`(= `out/v15/H11/oof.npz`). 올리기 전 키·cfg·라벨·seed·fold·OOF 행 대조(`upload_h11_ds.sh`, expq).
- Kaggle GPU: 커밋 실행 1번 약 1시간(추정: (b″) 39분 + 14B 읽기·검증 약 15분). 실패하면 고쳐 1번 더. **T1 GPU 3시간 안.** R4대로 이 커널이 Kaggle 줄 앞.
- CPU(expq): CPU smoke 약 25분, E1 one 두 판 약 40분, select·pair 약 15분, 데이터셋 올리기 약 20분. **CPU 2시간 안**(추정).
- 커널 출력 `out/v16/H7/kernel_out/`, 평가 `out/v16/H7/`.

## 7. CPU smoke (`smoke_h7.py`, 가짜 14B 작은 모델, expq)

작은 무작위 Qwen3 40층(hidden 32, seed 0, 외부 가중치 없음)을 14B 자리에, (b″) smoke와 같은 작은 18층을 8B 자리에 씁니다. 장치는 CPU 둘(`h3s_devices=["cpu","cpu"]`). 가짜 H11 어댑터 5개와 가짜 H11 OOF(바탕 진짜 H9 OOF, fold 0·1 행만 그 어댑터로 계산), 진짜 데이터는 그대로.

| 경우 | 기대 |
|---|---|
| A 전체(fp16-split 자리 = 단위 하나) | 끝 표시, 구간 순서(… h9 → h14_start → h14_ready → h14 → gate …), 14B 검증 일치 1.0, fold 5개 test = 따로 계산한 값, LoRA 자리 = lsm(Σ w · 판독기 넷), 구성 ii_h9_h14의 가중·X T·기대값이 CFG에 들어감, 제출 파일 |
| N 단위 둘(nf4 자리) | 나누기 0·2·4 / 1·3, fold 5개, A와 같은 14B test |
| R 일치 미달 | 14B 없이 구성 ii_h9 = (b″) 상수 그대로, 끝까지 |
| T 시간 규칙 | 남은 시간을 fold 2개분으로 두면 k = 2(fold 0·1만), 14B test = 두 fold 평균 |
| T0 시간 없음 | k < 1 → 14B 없이 ii_h9 |
| E 어댑터 없음 / 몸통 실패 | 14B 없이 ii_h9, 알림 |
| Z test 비정상 행 | 그 fold를 빼고 평균 |
| H9 없음 + 14B | 구성 ii_h14 |
| B 4B 베이스 찾기 | 입력에 `…/14b-base/1`과 `…/4b-base/1`이 함께 있으면 4B 자리 = 4b-base |
| D 채점 재실행 길(test 240행, 장치 하나) | 끝까지 감, 14B fold 5개, 제출 파일 240행 |

## 8. 보고·지우기

- `result.md`(로그 숫자 그대로), `EXPERIMENTS.md` "실험 16-H7". 상태 보고는 status, 결정은 "결정 요청: …"(첫 줄 기본값). ask 안 씀.
- 끝나면 worker_done(`--to dispatch:ctx_e33261833b1a`, taskId 포함): 판정 제안 → 핵심 숫자 → design·결과 커밋 해시 → 판정 입력 줄 → 삭제함 줄.
- 지움(판정 입력 뒤): `out/v16/H7/smoke/`, 데이터셋 하드 링크 폴더 `out/v16/H7/h11ds/`. 남김: 커널 출력, 평가 npz, 로그.
