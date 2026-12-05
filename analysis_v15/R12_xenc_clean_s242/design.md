# 재는 일 v15-R12 설계: R8 clean 교차 인코더의 셋째 시드 (seed 242), "H3m + X" 구성용

작성: T1 "재는 일 v15-R12" (dispatch ctx_604e64972c53, task_826a3c09eb14, 상위 S1 ctx_e33261833b1a), 2026-12-05 19시.
**결과 전에 커밋합니다.** clean seed 242 모델은 아직 학습하지 않았고, R11(clean seed 142)도 아직 Colab에서 도는 중이라 그 점수도 보지 않은 상태에서 적었습니다. 결과가 나온 뒤 바꾸지 않습니다.
가설이 아니라 **재는 일**입니다. 제출은 없습니다. 판정은 S1이 합니다.

## 1. 무엇을 왜 재는가

- R8(12-05): 대리 6,295행과 본문이 겹친 짝 225개(0.99%)만 빼고 seed 42로 다시 학습한 clean 교차 인코더가 OOF X 슬롯 SK Δ **+0.0082** [+0.0022, +0.0141](고침 43 / 망침 21)로, 원 seed 42의 +0.0052(31 / 17)보다 **+0.0030** 높습니다(`analysis_v15/R8_xenc_clean/logs/ntl_eval_clean.log`). 원 네 시드 단독 SK Δ의 표본 SD는 0.0012(`analysis_v15/R4_xenc_seed3/result.md` 4장)라 2.5 SD입니다. 짝 1%를 뺀 것으로 이만큼 오를 까닭은 약합니다(학습 잡음일 수 있음).
- R11이 같은 clean 짝으로 seed 142를 돌리는 중입니다(`analysis_v15/R11_xenc_clean_s142/`). R12는 **seed 242**를 더해 clean 세 시드(42·142·242) 평균 표를 만들고, 그 평균을 "H3m 두 시드 평균 교체 + X 슬롯" 구성(제출 후보)의 X 자리에 넣어 잽니다.
- 원 seed 242(R4, 짝 빼기 없음)는 +0.0052 [−0.0004, +0.0115](36 / 22)입니다. clean seed 242와 견줍니다.

| 항목 | 값 |
|---|---|
| 바꾸는 요소 (하나) | R11 실행의 seed 142 → **242** (R8 실행 대비로는 seed 42 → 242) |
| 그대로인 것 | 노트북 `name_that_llm_v14_H22.ipynb`, 시작 가중치, 짝 파일 5개와 glm-5.3 low 목록, **R8·R11과 같은 clean 짝**(대리 6,295행 sha1 목록 `out/v15/R8/inputs/r8_cand_sha1.parquet`으로 같은 225짝을 뺌, 남은 22,445짝, 학습 21,242짝 1,328스텝, 쌍별 수는 `r8_expect.json` 그대로), 검증 짝 나누기(crc32 % 20), 1 epoch, lr 1e-5·머리 × 20, label smoothing 0.05, max_length 640, 마이크로 배치 4 × 누적 4, OOF 추론 순서쌍 14,344개, 대리 순서쌍 목록(R8이 만든 `r8_px_h41.parquet` 448개, `r8_px_r7.parquet` 920개) |
| 비교 대상 | 원 seed 242(`out/v15/R4/s242/xenc_scores_s242.parquet`, R4, 같은 노트북·같은 seed, 짝 22,670개). 원 세 시드 평균(`out/v15/R4/s_avg3/xenc_scores_avg3.parquet`, 42·142·242). clean seed 42(R8), clean seed 142(R11) |
| 제출 | 없음 |

## 2. 외부 가중치

| 칸 | 값 |
|---|---|
| 외부 가중치 | **없음.** 남이 학습한 가중치·어댑터·임베딩 없음 |
| 시작 가중치 | 우리 v11-H4 DeBERTa Stage 1b `out/v11/H4/ntl_deb_v11h4_stage1.pt`(md5 `7e8c71a25a23d3d0ec04957bab563d6c`). 베이스 `microsoft/deberta-v3-large`(공식 원본)를 우리 풀로 학습한 것. H22·R4·R8·R11과 같은 파일 |
| VM에 올리는 것 | 위 가중치, `out/v11/H4/kaggle_ds/ntl_deb_base/`의 config·토크나이저 3개, 대회 파일, 짝 파일, R8이 만든 대리 sha1 목록·대리 행 본문·순서쌍 목록. 사전학습 가중치는 받지 않습니다 |
| ② 구성의 H3m | 우리 v15-H3 Qwen3-8B LoRA 두 시드(42·1042) OOF 로짓 평균 `out/v15/H3/s1042/oof_mean2.npz`(md5 `2cc4d44e…`). 베이스 `Qwen/Qwen3-8B-Base`(공식). 이미 있는 파일을 읽기만 합니다 |

## 3. 코드

`analysis_v15/R11_xenc_clean_s142/`를 **복사**해 `analysis_v15/R12_xenc_clean_s242/`에 둡니다. R11·R8·R4 폴더와 `out/v15/R8/`·`out/v15/R11/`·`out/v15/R4/`는 읽기만 합니다. 산출은 `out/v15/R12/`에만 씁니다.

| 파일 | R11 것과 다른 점 |
|---|---|
| `colab/make_deb_run.py` | `h22_seed` 142 → 242, 꼬리표 `clean_s142` → `clean_s242`, 저장 위치 `out/v15/R12/`. 실행 사본 `out/v15/R12/run/clean_s242.ipynb`. 둘째 diff의 견줄 사본을 원 seed 242 실행 사본 `out/v15/R4/run/s242.ipynb`로 |
| `colab/` 나머지 | 저장 위치(`out/v15/R12/`), 세션 이름(`ntl-v15r12`, 추론만 `ntl-v15r12p`), 파일 이름(seed 242) |
| `r8_expect.json`, `r8lib.py` | 그대로 |
| `smoke_cpu.py`, `run_smoke.sh` | 견주는 원 사본·기록을 H22 s142 → R4 s242(`out/v15/R4/run/s242.ipynb`, `out/v15/R4/s242/`) |
| `check_recv.py` | 견주는 표를 원 s242·R8 clean으로, seed 242 |
| `r12_proxy_eval.py` | `r11_proxy_eval.py` 사본. 저장 위치와 끝 표시만(R12) |
| `run_eval.sh` | 5장의 명령(세 시드 평균, H3m 두 시드 평균 교체) |

### 실행 사본의 차이 (도구가 diff를 찍고 줄 수를 확인)

- **R8 실행 사본 `out/v15/R8/run/clean.ipynb` 대비: 두 줄뿐.** `NTL_CFG`의 `"h22_seed": 42` → `242`, `H22_TAG = "clean"` → `"clean_s242"`. 가중치 이름은 같은 식이 `xenc_clean_seed242.pt`를 냅니다.
- 원 seed 242 실행 사본 `out/v15/R4/run/s242.ipynb`(H22 s142 사본과 seed 한 줄만 다름) 대비: R8이 s42 사본에 더한 네 가지와 같습니다(꼬리표·가중치 이름, T4 뒤 T4c, 끝의 대리 순서쌍 점수, `NTL_CFG`의 `r8_expect`).
- 짝 순서와 동전은 `np.random.default_rng(242)`를 짝 21,242개에 맞춰 다시 뽑으므로 원 seed 242(21,447짝)와 배치 구성이 다릅니다(R8·R11과 같은 사정).

## 4. 실행과 자원

| 항목 | 값 |
|---|---|
| 경로 | S4(`ctx_ea59e09f0ee3`) 요청 + `out/orchestration/requests.md`. 세션 `ntl-v15r12`. **R11(`ntl-v15r11`)이 끝난 뒤**(약 21시, 추정). `pgv4-*`와 모르는 세션은 건드리지 않음 |
| VM 시간 (추정) | 준비 약 10분 + 노트북 약 96 ~ 105분(R8 clean 실측 95.5분, 원 s242 실측은 R4 기록) ≈ **VM 1.75 ~ 1.95시간** |
| 멈춤 | `STOP_H` **2.5** (스펙 한도 3.7 안), 2.6시간이면 세션 종료 |
| GPU 승인 | **Colab T4, VM 1개, 합계 2.5시간 안**(스펙). bootstrap 실패로 VM을 다시 잡으면 쓴 시간을 빼고 `STOP_H = 2.5 − 쓴 시간 − 0.05`로 한 번만(2.0 미만이면 다시 하지 않음). 넘을 것 같으면 멈추고 S1에 "결정 요청"(기본값: 다시 돌리지 않음) |
| VM이 사라지면 | 가중치가 서버에 받아져 있으면 추론만 다시(`RESTORE=1`, 또는 MODE=px). 없으면 합계 2.5시간 안일 때만 처음부터 한 번 |
| CPU | smoke 약 5분(1코어, 1.7GB라 expq), 평가(평균 표 + `ntl_eval.py` 약 8회, H3m 교체 3회, 대리 평가 2회) 합 약 10분, 1코어 0.5GB |
| 디스크 | 서버에 약 0.9GB 추가(가중치 0.87GB). 남은 공간 29GB |

중간 점검: 검증 짝 1,203개의 대칭화 정확도·손실을 132스텝마다 11번 로그에 남깁니다(쌍 분류기라 18라벨 단독 BA는 없음. R8·R11과 같음).

## 5. 평가와 미리 적는 해석

평가 식은 `tools/eval/ntl_eval.py`(OOF)와 `tools/eval/proxy_boot.py` + 커널 셀 원문(`r8lib.py`, 대리)만 씁니다. 숫자는 도구 출력의 "판정 입력" 줄(소수 넷째 자리)을 그대로 옮깁니다. +0.007보다 작은 Δ에는 "잡음 안"이라고 적습니다.

표 이름:
- **clean avg3** = (R8 clean s42 + R11 clean s142 + R12 clean s242) / 3, 행별 단순 평균 → `out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet`. 도구는 R4의 `analysis_v15/R4_xenc_seed3/avg3.py --tables … --out …`(키·id·needed·true_pair가 같은지 확인하고 점수 열만 평균).
- **clean avg2** = (R8 clean s42 + R12 clean s242) / 2 → `out/v15/R12/s_avg2/xenc_scores_clean_avg2.parquet`. R11에 기대지 않는 두 시드 평균입니다. 보고만 하고, R11 결과가 없을 때의 대체 표입니다(아래 5.4).

### 5.1 ① clean 세 시드 X 슬롯 (OOF 2,699행)

```bash
.venv/bin/python -I tools/eval/ntl_eval.py --xslot clean3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet   # ① 주 값
.venv/bin/python -I tools/eval/ntl_eval.py --xslot clean_s242=out/v15/R12/clean/xenc_scores_clean_s242.parquet
.venv/bin/python -I tools/eval/ntl_eval.py --xslot h22s242=out/v15/R4/s242/xenc_scores_s242.parquet           # 원 seed 242, 같은 도구 판으로 다시
.venv/bin/python -I tools/eval/ntl_eval.py --xslot h22avg3=out/v15/R4/s_avg3/xenc_scores_avg3.parquet         # 원 세 시드 평균(R4 +0.0052)
.venv/bin/python -I tools/eval/ntl_eval.py --xslot clean_s42=…R8 표 / clean_s142=…R11 표 / clean_avg2=…       # 단독 값 다시, 보고
```

적는 값: clean avg3의 SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, 작은 묶음 경로 Δ, 도구의 "규칙 적용" 줄. clean 시드 단독 셋(42·142·242)의 SK Δ와 그 평균·표본 SD(n − 1), 원 세 시드(42 +0.0052, 142 +0.0078, 242 +0.0052, 평균 +0.0061, SD 0.0015)와 나란히.

미리 적는 읽기(문턱은 R8·R11과 같은 **+0.0020** = 원 네 시드 단독 SD 0.0012의 약 1.7배):

| 값 | 조건 | 적는 말 |
|---|---|---|
| 차이₂₄₂ = clean s242 SK Δ − 원 s242 SK Δ(출력값끼리) | ≥ +0.0020 | "seed 242에서도 짝 빼기가 OOF X 이득을 올림" |
| | < +0.0020 | "seed 242에서는 학습 잡음 몫" |
| 세 시드 차이 평균 d̄ = mean(차이₄₂ +0.0030, 차이₁₄₂(R11), 차이₂₄₂) | d̄ ≥ +0.0020이고 세 차이 중 둘 이상이 ≥ +0.0020 | **"짝 빼기가 OOF X 이득을 올림(세 시드)"** |
| | d̄ ≥ +0.0020이지만 ≥ +0.0020인 차이가 하나뿐 | **"한 시드 몫(세 시드로 못 가림)"** |
| | d̄ < +0.0020 | **"R8의 +0.0030은 학습 잡음 몫(세 시드)"** |

- clean avg3 X 슬롯 자체는 도구의 "규칙 적용" 줄(채택 후보: SK Δ ≥ +0.007이고 구간 아래 끝 > 0 / 묶음 후보: 0 < Δ / 기각: Δ ≤ 0)을 옮깁니다. 묶음 목록의 "쌍 교차 인코더 분기" 줄을 고칠지는 S1이 정합니다.
- **읽을 때의 한계(미리 적음)**: 차이에는 "짝 225개 빼기", "학습 잡음(배치 구성이 달라짐)", "라이브러리 판"이 함께 들어 있고 이 실험으로 가르지 못합니다. 원 seed 242는 R4에서 transformers 5.24.0으로 학습했습니다. R12도 그때 Colab에 깔린 판으로 돕니다. 실행의 판은 result.md에 적습니다.

### 5.2 ② H3m 두 시드 평균 교체 + clean avg3 X (제출 후보 구성)

```bash
.venv/bin/python -I tools/eval/ntl_eval.py --cand H3m2=out/v15/H3/s1042/oof_mean2.npz:oof --mode replace --slot lora --xslot clean3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet   # ② 주 값
.venv/bin/python -I tools/eval/ntl_eval.py --cand H3m2=out/v15/H3/s1042/oof_mean2.npz:oof --mode replace --slot lora --xslot h22avg4=out/v15/R4/s_avg4/xenc_scores_avg4.parquet          # 견줄 값(12-05 서버 기록 +0.0071, 152 / 133, 경로 +0.0124)
.venv/bin/python -I tools/eval/ntl_eval.py --cand H3m2=out/v15/H3/s1042/oof_mean2.npz:oof --mode replace --slot lora --xslot h22avg3=out/v15/R4/s_avg3/xenc_scores_avg3.parquet          # 견줄 값: 원 세 시드(같은 시드 수)
```

- 견줄 값 하나 더: X 없는 H3m2 교체만 +0.0041 [−0.0089, +0.0160](138 / 127, 경로 +0.0122, `analysis_v15/H3m_server/replace_mean2.log`). 다시 계산하지 않고 옮깁니다.
- **spec_v15.md "판정" 규칙을 그대로 적용한 문장**(도구의 "규칙 적용" 줄과 같아야 함):

| ② 주 값 | 적는 문장 |
|---|---|
| SK Δ ≥ +0.007이고 95% 구간 아래 끝 > 0 | **"H3m2 교체 + clean3 X = 채택 후보"**. 작은 묶음 경로 Δ > 0이면 "LB 확인 조건(경로 Δ > 0) 충족", 아니면 "경로 Δ ≤ 0이라 LB 확인 조건 미충족" |
| 0 < SK Δ, 위 조건이 아님(Δ < +0.007, 또는 구간이 0을 포함) | **"H3m2 교체 + clean3 X = 묶음 후보(잡음 안)"** |
| SK Δ ≤ 0 | **"기각"** |

- 함께 적는 값: clean3 X와 원 avg4 X·원 avg3 X의 같은 구성 차이(출력값끼리), 도구의 "표에 있는 것" 수와 ※ 줄(H3m 교체 뒤 X 슬롯이 달라져 점수 표에 없는 순서쌍이 생김. 12-05 기록: 필요한 580개 중 424개).
- 판정과 제출은 S1이 합니다. 이 세션은 제출하지 않습니다.

### 5.3 ③ 넓힌 대리 표본 B에서 점수가 더한 몫 (보고만)

**(v15 + X[clean avg3]) − (v15 + X[점수 0])의 ΔBA_path**, R7 표본 B(H41 2,700행 + 새 행 3,595행 = 6,295행) 전체. R8 설계 6.3·R11 설계 5.3과 같은 정의·같은 bootstrap입니다(R8 clean s42 값 +0.0037 [+0.0016, +0.0058] P 1.000, 34 / 11).

- 경로: 커널이 저장한 v15 게이트 뒤 값 G3 → X 슬롯 재분배(β 0.5) → G2 중심화 → Sinkhorn → 1순위. 함수는 커널 노트북 셀 원문(`r8lib.py`).
- 점수: 대리 순서쌍 점수의 세 시드 평균 = (R8 clean s42의 `out/v15/R8/clean/r8_pxs_h41` + `out/v15/R8/px/r8_pxs_r7`, R11 clean s142의 `out/v15/R11/clean/r8_pxs_*`, R12 clean s242의 `out/v15/R12/clean/r8_pxs_*`) / 3, (id_i, id_j)별.
- T: clean avg3 OOF 표로 고른 전체 OOF T(`h22lib.nested_T`가 돌려주는 값, R8과 같은 규칙).
- bootstrap: `tools/eval/proxy_boot.py`의 `paired_group_boot`(프롬프트 단위 paired, 2,000회, R7의 고친 프롬프트 키).
- 재현 점검 V1 ~ V3(R8 설계 6.2)이 통과해야 값을 냅니다.
- 함께 보고: clean seed 242 단독의 같은 몫, 원 값 (v15 + X[clean avg3]) − v15, 대조 (v15 + X[점수 0]) − v15, 겹친 212행을 뺀 값, H41·새 행 부분, B3k 상수 T 민감도.
- 문턱은 두지 않습니다(보고만). R8이 쓴 말을 견줄 수 있게 적습니다: P ≥ 0.90 "전이 있음" / P ≤ 0.60 "안 넘어감(추정)" / 그 사이 "못 가림".

### 5.4 R11 결과가 없을 때 (미리 적음)

R12 평가 때 R11의 `out/v15/R11/clean/xenc_scores_clean_s142.parquet`(또는 `r8_pxs_*`)이 없거나 R11이 실패했으면, ①②③의 주 값을 **clean avg2(42 + 242)** 로 계산하고 "clean 세 시드 평균은 R11 뒤"라고 적습니다. 세 시드 차이 평균 d̄은 두 시드(42·242)로 적고 같은 문턱을 씁니다. R11이 끝나면 같은 명령(`run_eval.sh oof|h3m|proxy`)으로 다시 계산해 result.md에 더합니다. R11 실행은 R11 세션의 일이라 R12가 대신 돌리지 않습니다.

## 6. 점검

| 때 | 점검 |
|---|---|
| CPU smoke (작은 무작위 DeBERTa) | 실행 사본 diff(3장), T4(빼기 전 짝 수 = 원 s242 기록), T4c(쌍별 수 = `r8_expect.json`, 남은 짝에 대리 행 0), T7(순서쌍 목록 = 원 s242 기록), 학습 전 점수 `s_s1h`가 s242 사본과 같음(기대 0), 대리 순서쌍 표 둘(h41 448행, r7 920행, 두 순서 모두), 추론만 실행 값 = 학습 실행 값(≤ 1e-5), 산출 이름·가중치 안 seed 242 |
| GPU 실행 중 | 노트북의 T1 ~ T7, T4c, 시간 멈춤(스텝 5 ~ 55가 7.5초/스텝 초과). 어긋나면 "== H22 FAIL ==" |
| 받은 뒤 (`check_recv.py`) | `xenc_scores_clean_s242.parquet` 14,344행의 키·id·needed·true_pair가 원 s242 표·R8 clean 표와 같음, `s_s1h` 최대 차이(기대 0), `times_clean_s242.json`의 seed 242·T4c·가중치 md5, 끝 표시, Traceback 없음, 서버 md5 = VM md5. 평가 도구의 기준 재현 줄(블렌드 0.6342, 게이트 뒤 0.6420, SK 0.6446) |

## 7. 삭제 (보고 전)

| 지우는 것 | 남기는 것 |
|---|---|
| smoke 산출물 `out/v15/R12/smoke/`, 작업 폴더 `out/v15/R12/work_*/`(업로드 조각·ping 로그), fetcher 임시 폴더 `out/v15/R12/*/.tmp/` | 최종 가중치 `out/v15/R12/weights/xenc_clean_seed242.pt`, 점수 표(OOF·대리·평균), 학습 전 점수 npz, 곡선, times json, 로그, 실행된 노트북, 평가 로그, result.md |

학습 중간 체크포인트는 없습니다. 지운 경로와 크기는 result.md "삭제함" 줄에 적습니다. R4·R8·R11의 파일은 지우지 않습니다.

## 8. 결과 칸

(비어 있음. 결과는 `result.md`에 적습니다.)
