# 실험 v17-H3 설계: H9 + H11(14B) + H6(Mistral) 판독기 앙상블 제출 커널 (4B·H3m 뺌)

- T1 세션 "실험 v17-H3"(task_a432e02c159d, dispatch ctx_de323ece03e8). 상위 S1 "가설 제안"(ctx_e33261833b1a). **제출은 S1.**
- 이 문서는 결과 로그보다 먼저 커밋합니다. "(추정)"이 붙은 숫자는 실측이 아닙니다.
- 지금 범위: 틀·생성기·CPU smoke(가짜 작은 Mistral). **Kaggle GPU는 v16-H6이 끝날 때까지 쓰지 않습니다.**

## 1. 가설 한 줄

v16-H7 커널(LoRA 자리 = H9 0.4 + H11 0.6, 가중 0인 4B·H3m은 추론만 함)에 **Qwen이 아닌 계열 판독기 v16-H6(Mistral-7B-v0.3 base 앞 24층, bf16 학습, fold 5개)** 을 셋째 판독기로 더하면, 판독기 오류가 덜 겹쳐 nested SK가 오르고, 이것이 커널 안에서(T4 두 장, 9시간 안) 재현됩니다. 기대 LB +0.001 ~ +0.006(S1 카드, 근거 약함: 공개 앙상블의 다른 계열 몫 추정).

## 2. 바꾸는 요소

주 요소는 **H6 판독기 더하기**입니다. 시간 몫을 내려고 가중 0인 4B·H3m 추론을 함께 뺍니다(v16-H7 design.md 10장, 결과 전). 4B·H3m은 H7 nested 가중이 0이라 OOF 예측에는 영향이 없습니다(대체 구성만 바뀜, 3.3).

| 항목 | v16-H7 커널 (`kernel_h7`, 제출 59468641) | **v17-H3** |
|---|---|---|
| 판독기 추론 | 4B(6모델) · H3m(fold 10) · H9(fold 5) · H11 14B(fold 5) | **H9(fold 5) · H6 Mistral(fold 5) · H11 14B(fold 5)** |
| 가중 | 0 / 0 / 0.4 / 0.6 (E1 nested) | 3장 규칙(먼저 같은 가중 1/3, E1 뒤 nested 또는 1/3) |
| 대체 구성 | 14B 없으면 (b″), H9 없으면 4B+H3m+14B | **남은 판독기만 가중 다시 정규화**(7개 구성, 3.3). 셋 다 없으면 커널 실패 |
| 돌리는 순서 / 줄이는 순서 | H3m → H9 → 14B | **H9 → H6 → H11**, 시간 규칙은 H6·H11 fold 수에 걸림(4.3) |
| 블렌드·게이트·G2·Sinkhorn·clean3 X | v15 그대로 | 그대로 |
| 커널 | 노트북 + 스크립트 판 `ntl-v16-h7-s` | 스크립트 판 **새 슬러그 `ntl-v17-h3-s`**(docker_image 없음) |

## 3. 가중 고르기와 대체 구성 (결과 전 고정)

평가는 `tools/eval/ntl_eval.py` 판독기 앙상블 모드(게이트 입력 mix, clean3 X)만 씁니다.

### 3.1 R16′: 먼저 같은 가중으로 push, 그다음 고른 가중으로 다시 push

1. H6 어댑터 5개·OOF가 서버에 오면(아래 6장 점검) **같은 가중 1/3(H9 / H6 / H11)** 으로 `select_h3.py --equal` → `make_h3.py` → `check_real.py` → expq 커밋 실행 push. 동시에 E1 두 판을 expq에 냅니다.
2. E1: `run_e1.sh next`에는 H11·H6 자리가 없고 4B·H3m2가 늘 들어가므로(커널에서 뺀 판독기), H7과 같이 `run_e1.sh one`으로 판독기 셋만 잽니다. 0.1 격자 66개 + 같은 가중 1/3.
   - `run_e1.sh one v17h3_H9_H11_H6 "H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof,H11=out/v15/H11/oof.npz:oof,H6=out/v16/H6/ntl_lora_v16h6_oof.npz:oof" - mix`
   - 같은 것의 `x` 판(clean3 X). **가중은 X 판으로 고릅니다.**
3. **고르는 규칙**(H7 3장과 같음): Snest = X 판 nested SK, Seq = 같은 가중 1/3 SK. Snest > Seq + 0.001이면 nested(fold 5개가 고른 가중 가운데 가장 많이 나온 것, 같은 수면 OOF 전체 SK가 높은 것), 아니면 같은 가중 1/3.
4. 고른 가중이 1/3이 아니면 같은 커널의 **설정 넷 줄(h3s_cfgs·h3s_mix·b3_x_T·h3s_expect)만** 바꿔 다시 push합니다(`check_real.py`가 그 차이만 있는지 봄). 고른 가중에서 **H6 몫이 0이면 다시 push하지 않습니다**(그 구성은 v16-H7 구성과 같음) — S1에 그대로 보고.

### 3.2 커널 구성 (판독기 키 4B·H3m·H9·MI·H14, 4B·H3m 몫은 늘 0)

| 태그 | 판독기 | 쓰는 때 |
|---|---|---|
| `r_h9_mi_h14` (기본) | H9 / H6 / H11 고른 가중 | 셋 다 검증 통과 |
| `r_h9_h14` | H9 / H11 (H6 몫 빼고 다시 정규화) | H6 못 씀 |
| `r_h9_mi` | H9 / H6 | 14B 못 씀 |
| `r_mi_h14` | H6 / H11 | H9 못 씀 |
| `r_h9`, `r_mi`, `r_h14` | 하나만 (몫 1) | 둘 못 씀 |
| `r` | 없음 | **커널 실패**(`== H3S FAIL ==`, 제출 파일 없음) |

- 구성마다 X 슬롯 전체 OOF T_p·OOF 기대값(블렌드·게이트·X 없는 SK·X 뒤·SK)을 `select_h3.py`가 `ntl_eval` 클래스로 냅니다(H7 select_h7.py와 같은 식).
- 같은 가중 1/3에서 `r_h9_h14`는 H9 0.5 / H11 0.5입니다(v16-H7 구성 0.4 / 0.6과 다름). nested를 고르면 그 가중에서 H6 몫을 뺀 값입니다. 대체 구성의 가중을 따로 다시 고르지 않습니다(고르기 한 번).
- 4B 자리(`lora_oof`)에는 4B를 돌리지 않으므로 모양만 같은 0 행렬을 둡니다(몫 0이라 섞기에서 빠짐. 게이트·X 셀이 보는 "LoRA 있음" 조건을 그대로 두려는 자리 표시). `oof_v10.npz`의 `lora_logits`는 이 0 행렬입니다(기록용 파일, 제출과 무관).

### 3.3 v16-H7 대비 잃는 대체

H7 커널은 14B를 못 쓰면 (b″)(4B + H3m + H9)로 갔습니다. v17-H3은 4B·H3m을 돌리지 않으므로 14B·H6을 모두 못 쓰면 **H9 단독 + X**(`r_h9`)로 갑니다(OOF 기대값은 select가 냄, (b″)보다 낮을 수 있음). 숨은 test에서 14B가 fp16으로 넘칠 위험(H7 최대 |h| 한계의 74%)은 H6가 있으면 `r_h9_mi`로 받습니다.

## 4. 커널 (`make_h3.py` → `kernel_h3_s/ntl-v17-h3-s.py`)

- 바탕: `analysis_v16/H7_ens14b/kernel_h7/ntl-v16-h7.ipynb`(제출한 `ntl-v16-h7-s`의 노트북 판, md5 `105b69a1f6b2e32009687d368aadcd25`, 읽기만). 바꾸는 곳은 문자열 치환·셀 바꿈이고, 나머지 셀은 한 글자도 같음을 assert합니다.
- 바꾸는 셀:
  1. 셀 0 머리말.
  2. 셀 8 설정: 구성 일곱(3.2), 가중 dict에 MI 자리, `mi` 설정(아래), `mi_rest_h`·`mi_min_folds`.
  3. 셀 19(4B 실행) → **짧은 셀**: `holdout_idx`, `device`, `base_dir`, `run_lora=False`, `lora_oof`·`lora_test` = 0 자리 표시. 4B 몸통·어댑터를 읽지 않습니다.
  4. 셀 25(H3m 실행) → **앞쪽 정의(함수 여덟·토큰화 잠금)는 원문 그대로 두고 실행 부분만** 바꿈: 장치(`devs`), 8B 몸통 경로(`base_dir8`, H9이 씀), fold 표(`_fold_pc` = H3m OOF 파일의 fold, H9·H6·14B 대조용), 환경 기록, `H3["pick"] = r`, `h3m_oof = h3m_test = None`. H3m 몸통·어댑터를 읽지 않습니다.
  5. **새 셀 둘(마크다운, H6 실행) = H9 실행 셀 뒤, 14B 앞.** 셀 코드는 `h3_cell_mi.py`.
  6. 셀 31(블렌드) 판독기 섞기: H3m이 None이면 빼고, MI 더함, 판독기가 하나도 없으면 실패.
  7. 요약 셀: H6 기록 줄, 숨은 test 판독기 합 예상(H9 + H6 + 14B).
  8. 메타데이터: 새 슬러그, 데이터셋 둘 더함(`blkbeansoymilk/ntl-mistral-7b-v03-base` 이미 올림 12개 파일, `blkbeansoymilk/ntl-v16-h6-weights` H6 끝난 뒤 올림).

### 4.1 H6 Mistral 판독기 셀 (14B 셀과 같은 틀, 단위 = GPU마다 하나)

1. 입력: `ntl-v16-h6-weights`의 `ntl_lora_v16h6_fold{0..4}_s42.pt`, `ntl_lora_v16h6_oof.npz`. OOF의 ids·y·라벨·fold가 train·H3m OOF와 같아야 합니다.
2. 몸통: 우리 비공개 데이터셋 `ntl-mistral-7b-v03-base`(HF `mistralai/Mistral-7B-v0.3` revision caa1feb0, Apache-2.0, 바이트 그대로). config.json에 `model_type: mistral`인 폴더. safetensors 세 개의 **바이트 수**와 config·tokenizer md5를 v16-H6 design.md 2.1 표와 대조합니다(sha256은 14.5GB라 커널에서 다시 재지 않음, 업로드 전에 서버에서 대조함).
3. 구조: 앞 24층(`num_hidden_layers=24`), 깊이 [2, 4, 6, 8, 12, 16, 20, 24], LoRA q·k·v·o r16 α32(96개), 학습 파라미터 10,878,994개, 마지막 norm 빼기, 누락 키 0, 남는 키 = 층 24~31·lm_head(73개). **fp16 몸통을 GPU마다 하나**(device_map 그 장치, 약 10GiB) — H6 design.md 6장 R9 기본값.
4. 토크나이저(T5b, H6 학습과 같음): `"\n\n"` → [29473, 781, 781], `"Hello world"` → [23325, 2294], id 1 = `<s>`, id 2 = `</s>`, 어휘 32,768. 다르면 H6 없이(알림).
5. 입력: 접두 BOS 1 + 지문(383토큰에서 자름) + "\n\n" + 지문, 오른쪽 패딩 2, 두 번째 사본만 풀링. **이 셀 전용 토큰화 함수와 캐시**(전역 `tokenize_all`은 Qwen 접두 151643·패딩 151643이고 캐시 키에 토크나이저가 없으므로 같이 쓰지 않음).
6. 검증: 단위마다 첫 fold 어댑터로 그 fold 검증 행(540행 안팎)을 계산해 H6 OOF(bf16)와 1순위 일치, BA, 로짓 최대 차이, 비정상 로짓 행, 풀링 깊이 은닉 상태 NaN·inf 수·최대 |h|를 잽니다. **쓰는 조건: 단위마다 일치 ≥ 0.98(`h3s_fp16_min_agree`), 비정상 행 0, 은닉 NaN·inf 0.** 못 미치면 H6 없이(알림, 멈추지 않음).
7. 배치: 길이순 16행, 폭 × 행 수 > 16 × 512 = 8,192토큰이면 반으로 쪼갬, 그래도 OOM이면 그 배치만 반으로 다시(14B 셀과 같은 식).
8. 시간 규칙: 남은 시간 = 8.0(`h3s_budget_h`) − 경과 − 0.25(`mi_rest_h`). 단위마다 들어가는 fold 수 합 k = min(5, 합). k < 1이면 H6 없이. 추론 중에도 "경과 + 그 단위의 fold 평균 > 8.0 − 0.25"면 다음 fold를 건너뜀. 실패한 단위의 fold는 다른 단위에서 이어 돌림. test 로짓·은닉에 비정상이 있는 fold는 평균에서 뺌.
9. 결과: H6 test = 남은 fold 평균, H6 OOF = H6 OOF 파일, 구성 = (그때 구성)_mi.

### 4.2 커널 안 점검 (커밋 실행, 공개 test 3행)

| 점검 | 기준 | 못 미치면 |
|---|---|---|
| H6 검증 행 1순위 일치(bf16 OOF 대비) | ≥ 0.98 (단위마다) | H6 없이 (`r_h9_h14`) |
| H6 fp16 넘침 | 검증 로짓 비정상 행 0, 풀링 은닉 NaN·inf 0 | H6 없이 |
| 14B·H9 | v16-H7과 같음 | 그 판독기 없이 |
| 커널 안 OOF 재현 | 블렌드·게이트·SK(X 없이)·X 뒤·SK 차이 ≤ 0.0005 (select 기대값) | 보고(제출은 S1) |
| 시간 | 숨은 test 4,000·6,000행 예상 끝 < 9시간 (검증 행 속도 × fold 수 + 구간 실측) | 시간 규칙(4.1의 8) |

### 4.3 예상 시간 (숨은 test, 추정; v16-H7 design.md 10장 + H7 커밋 실행 실측)

| 구간 | 4,000행 | 6,000행 | 근거 |
|---|---|---|---|
| n-gram + DeBERTa·X | 0.77 | 0.77 | (b″) 실측 |
| H9 fold 5개 (두 장 동시) | 0.46 | 0.69 | H7 커밋 0.121·0.136초/행 |
| H6 Mistral fold 5개 (두 장 동시, 장마다 최대 3개) + 읽기·검증 | 0.57 ~ 0.83 | 0.80 ~ 1.20 | H6 design 6장 0.14 ~ 0.22초/행 (추정) |
| H11 14B fold 5개 + 읽기·검증 | 1.85 | 2.74 | H7 커밋 0.3219초/행 |
| 여유 | 0.2 | 0.2 | |
| **합** | **약 3.9 ~ 4.1시간** | **약 5.2 ~ 5.6시간** | 9시간 안 |

- 커밋 실행(test 3행)의 H6 검증 속도로 이 표를 다시 셉니다(result.md). 0.4초/행이 넘으면 6,000행 합이 약 6.4시간(추정)이라 그래도 9시간 안입니다.

## 5. 판정 틀 (T1 공통, 숫자 고정, R18)

**판정 입력(주) = 커널 구성(고른 가중, X 판) − '판정 시점의 v 기준 구성' 짝 차이 SK Δ**(프롬프트 150개 paired bootstrap, `pair2.py`).
- 지금 v 기준 구성은 **v17 = (b″)**(4B / H3m2 / H9 같은 가중 1/3 + clean3 X, OOF SK 0.6616).
- v16-H7(ref 59468641)의 LB가 0.621을 넘어 기준이 바뀌면 결과를 보기 전에 그 구성(H9 0.4 / H11 0.6 + X, OOF SK 0.6776 고르기 편향)을 이 문서에 덧붙여 커밋하고 그것을 주 입력으로 씁니다.

| 판정 | 기준 |
|---|---|
| 채택 후보 | Δ ≥ +0.007 그리고 95% 구간 아래 끝 > 0 |
| 묶음 후보 | 0 < Δ < +0.007 (잡음 안) |
| 기각 | Δ ≤ 0 |

- 함께 적는 것(판정에 안 씀): **커널 구성 − v16-H7 구성(H9 0.4 / H11 0.6)** 짝 차이(= 계열 다양성 몫), nested SK와 같은 가중 1/3 SK(대 V11), 작은 묶음 경로 Δ(m3·m2·m1 평균), 고침·망침, f, H6 단독 OOF BA(대 H9 0.6227·H11 0.6376), 고른 가중, H6 1순위가 H9·H11과 다른 비율.
- U2(주 분기 강화 후보: 단독 0.60 이상 판독기 앙상블): **같은 가중 커밋 실행은 Δ 부호와 관계없이 합니다**(R16′). H6 단독 OOF가 0.60 아래이거나 고른 가중에서 H6 몫이 0이면 보고 맨 앞에 적습니다(제출 여부는 S1).
- 제출 전 띠: 고침·망침이 나오면 `tools/workflow/mde.py --fix --broke`로 예상 SD를 내 이 문서에 적고 커밋합니다(LB 전).

## 6. 데이터·예산·실행

- **외부 가중치**: Kaggle Models 공식 `qwen-lm/qwen-3/Transformers/8b-base`·`14b-base`(Qwen 공식 범용 베이스; 4b-base도 입력 목록에 남지만 읽지 않음) + 우리 비공개 데이터셋(우리가 학습한 어댑터·교차 인코더, **공식 Mistral-7B-v0.3 base 사본 `blkbeansoymilk/ntl-mistral-7b-v03-base`**, Apache-2.0, LICENSE·NOTICE 포함). 남이 학습한 가중치 없음. `kernel_sources` 없음. 생성기가 dataset_sources는 우리 계정, model_sources는 `qwen-lm/qwen-3/Transformers/`만인지 assert합니다. docker_image 고정 없음.
- **새 데이터셋 `blkbeansoymilk/ntl-v16-h6-weights`**(비공개, `upload_h6_ds.sh`, expq): fold 어댑터 5개 + `ntl_lora_v16h6_oof.npz`. 올리기 전 키(LoRA A·B 96쌍, 깊이 8 × 2, 머리 2)·학습 파라미터 10,878,994·cfg(L24A·깊이·echo·bos 1·pad 2·full)·라벨·seed 42·fold·유한, OOF 행·fold·라벨 = H3m OOF를 대조합니다. 하드 링크 폴더 `out/v17/H3/h6ds`.
- H6 산출 경로(기본): 어댑터 `out/v16/H6/run_main/ntl_lora_v16h6_fold{k}_s42.pt`, OOF `out/v16/H6/ntl_lora_v16h6_oof.npz`(다르면 `H6_DIR`로 넘김).
- **Kaggle GPU**: 커밋 실행 2번(같은 가중, 고른 가중) 각 약 1시간(H7 50분 − 4B·H3m 몫 + H6 읽기·검증 약 10분, 추정) → 약 2시간. 실패해 다시 하면 1번 더. **T1 GPU 3시간 안.**
- **CPU(expq)**: smoke 약 50분, 데이터셋 올리기 약 10분, E1 두 판 각 약 25분(66개 격자, 추정), select·pair 약 15분 → 약 2시간(추정, T1 CPU 2시간 안).
- 출력: 커널 출력 `out/v17/H3/kernel_out/`(두 번째 push는 `kernel_out2/`), 평가 `out/v17/H3/`.

## 7. CPU smoke (`smoke_h3.py`, expq, 가짜 작은 Mistral)

작은 무작위 Mistral 32층(hidden 32, 머리 4 / KV 2, seed 0, 이 점검이 만듦, 외부 가중치 없음) + 진짜 Mistral-7B-v0.3 토크나이저(`out/v16/H6/tok_mistral`, 가중치 없음)를 H6 자리에, (b″)·H7 smoke와 같은 작은 18층을 8B(H9) 자리에, 작은 40층을 14B 자리에 씁니다. 장치 CPU 둘. 가짜 H6 어댑터 5개와 가짜 H6 OOF(바탕 진짜 H9 OOF, fold 0·1 행만 그 어댑터로 계산), 진짜 데이터. 틀 설정 `h3_config_standin.json`(가짜 H6 OOF, 같은 가중 1/3).

| 경우 | 기대 |
|---|---|
| A 전체 | 끝 표시, 구간 순서(… deberta → h3s_start → h9_start → h9_ready → h9 → mi_start → mi_ready → mi → h14_start → … → end), **4B·H3m 몸통을 읽지 않음**, H6 검증 일치 1.0, H6 fold 5개 test = 따로 계산한 값, 계획 {0: [0, 2, 4], 1: [1, 3]}, LoRA 자리 = lsm(Σ w · H9·H6·14B), 구성 `r_h9_mi_h14` 상수가 CFG에, 제출 파일 |
| W 진짜 파일 | H6 어댑터가 있으면 키 = 커널 H6 판독기 이름, 10,878,994, cfg·seed·fold (없으면 건너뜀) |
| TK 토크나이저 | id 점검 통과 기록; 가짜로 어긋나게 하면 H6 없이 `r_h9_h14` |
| R 일치 미달 | H6 없이 `r_h9_h14`, 끝까지 |
| T 시간 규칙 | 남은 시간 fold 2개분 → H6 k = 2(fold 0·1), 그 뒤 14B는 시간 없음 → `r_h9_mi` |
| E 어댑터 없음 / 몸통 실패 | H6 없이 `r_h9_h14`, 알림 |
| Z test 비정상 | 그 H6 fold를 빼고 평균 |
| F 단위 1 실패 | fold 1·3을 단위 0에서 이어 돌림 |
| S 예산·OOM 쪼갬 | 같은 로짓(1e-4), OOM 알림 |
| H H9 없음 | `r_mi_h14` |
| X 14B 없음 | `r_h9_mi` |
| N H6·14B 없음 | `r_h9` |
| 0 셋 다 없음 | 커널 실패(`== H3S FAIL ==`, 판독기 없음) |
| D 채점 재실행 길(test 240행, 장치 하나) | 끝까지, H6 단위 하나 fold 5개, 14B fold 5개, 제출 240행 |

로그 `logs/smoke_h3_<판>.log`, 끝 `== SMOKE H3 끝 ==`, 실패 `== SMOKE H3 실패 ==`. 산출 `out/v17/H3/smoke_<판>/`(판정 입력 뒤 지움).

## 8. 보고·지우기

- 준비 끝·커밋 실행 끝에 S1에 status. `result.md`(로그 숫자 그대로), `EXPERIMENTS.md` "실험 17-H3". 결정은 status "결정 요청: …"(첫 줄 기본값), ask 안 씀.
- 끝나면 worker_done(`--to dispatch:ctx_e33261833b1a`, taskId 포함): 판정 제안 → 핵심 숫자 → design·결과 커밋 해시 → 판정 입력 줄 → 삭제함 줄.
- 지움(판정 입력 뒤): `out/v17/H3/smoke_*`, 데이터셋 하드 링크 폴더 `out/v17/H3/h6ds/`. 남김: 커널 출력, 평가 npz, 로그.
