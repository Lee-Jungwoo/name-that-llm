# 재는 일 v15-R11 설계: R8 clean 교차 인코더의 시드 반복 (seed 142)

작성: T1 "재는 일 v15-R11" (dispatch ctx_b09281b70dc1, task_99d61ce0d2d4, 상위 S1 ctx_e33261833b1a), 2026-12-05 14시.
**결과 전에 커밋합니다.** clean seed 142 모델의 점수를 하나도 계산하지 않은 상태에서 적었고, 결과가 나온 뒤 바꾸지 않습니다.
가설이 아니라 **재는 일**입니다. 제출은 없습니다. 판정은 S1이 합니다.

## 1. 무엇을 왜 재는가

- R8(12-05)은 대리 6,295행과 본문이 겹친 짝 225개(0.99%)를 빼고 seed 42로 교차 인코더를 다시 학습했습니다. OOF X 슬롯 SK Δ가 **+0.0082** [+0.0022, +0.0141](고침 43 / 망침 21)로, 원 seed 42의 +0.0052(31 / 17)보다 **+0.0030** 높습니다(`analysis_v15/R8_xenc_clean/logs/ntl_eval_clean.log`, `ntl_eval_h22s42.log`).
- 원 네 시드 단독 SK Δ의 표본 SD는 0.0012입니다(`analysis_v15/R4_xenc_seed3/result.md`). +0.0030은 그 2.5배입니다. 짝을 1% 뺀 것으로 이만큼 오를 까닭은 약하므로 학습 잡음일 수 있습니다.
- 같은 clean 짝으로 **seed 142**를 한 번 더 학습해 원 seed 142(+0.0078 [+0.0022, +0.0137], 41 / 20)와 견줍니다. clean 두 시드 평균은 H3m 묶음(교체 + X 슬롯)에 바로 쓸 수 있습니다.

| 항목 | 값 |
|---|---|
| 바꾸는 요소 (하나) | R8 실행의 seed 42 → **142** |
| 그대로인 것 | 노트북 `name_that_llm_v14_H22.ipynb`(md5 `8688ec6b…`), 시작 가중치, 짝 파일 5개와 glm-5.3 low 목록, **R8과 같은 clean 짝**(대리 6,295행 sha1 목록 `out/v15/R8/inputs/r8_cand_sha1.parquet`으로 같은 225짝을 뺌, 남은 22,445짝, 학습 21,242짝 1,328스텝), 검증 짝 나누기(crc32 % 20), 1 epoch, lr 1e-5·머리 × 20, label smoothing 0.05, max_length 640, 마이크로 배치 4 × 누적 4, OOF 추론 순서쌍 14,344개 |
| 비교 대상 | 원 seed 142(`out/v14/H22/s142/xenc_scores_s142.parquet`, 같은 노트북·같은 seed, 짝 22,670개). R8 clean seed 42(`out/v15/R8/clean/xenc_scores_clean.parquet`) |
| 제출 | 없음 |

## 2. 외부 가중치

| 칸 | 값 |
|---|---|
| 외부 가중치 | **없음.** 남이 학습한 가중치·어댑터·임베딩 없음 |
| 시작 가중치 | 우리 v11-H4 DeBERTa Stage 1b `out/v11/H4/ntl_deb_v11h4_stage1.pt`(md5 `7e8c71a25a23d3d0ec04957bab563d6c`). 베이스 `microsoft/deberta-v3-large`(공식 원본)를 우리 풀로 학습한 것. H22·H51·R4·R8과 같은 파일 |
| VM에 올리는 것 | 위 가중치, `out/v11/H4/kaggle_ds/ntl_deb_base/`의 config·토크나이저 3개, 대회 파일, 짝 파일, R8이 만든 대리 sha1 목록·대리 행 본문·순서쌍 목록. 사전학습 가중치는 받지 않습니다 |

## 3. 코드

`analysis_v15/R8_xenc_clean/`를 **복사**해 `analysis_v15/R11_xenc_clean_s142/`에 둡니다. R8 폴더와 `out/v15/R8/`은 읽기만 합니다. 산출은 `out/v15/R11/`에만 씁니다.

| 파일 | R8 것과 다른 점 |
|---|---|
| `colab/make_deb_run.py` | `h22_seed` 42 → 142, 산출 꼬리표 `clean` → `clean_s142`. 실행 사본 `out/v15/R11/run/clean_s142.ipynb` |
| `colab/` 나머지 | 저장 위치(`out/v15/R11/`), 세션 이름(`ntl-v15r11`, 추론만 `ntl-v15r11p`), 파일 이름. 입력 목록은 `out/v15/R8/inputs/`에서 읽음 |
| `r8_expect.json`, `r8lib.py` | 그대로(같은 clean 짝, 같은 커널 함수 원문) |
| `smoke_cpu.py`, `run_smoke.sh` | 견주는 H22 사본·기록을 s42 → s142로, 대리 순서쌍 목록 둘(h41, r7) |
| `r11_proxy_eval.py` | 점수 표를 인자로(두 시드 평균 / seed 142 단독), 줄 이름. 경로 계산·bootstrap은 그대로(`r8lib`, `tools/eval/proxy_boot.py`) |
| `run_eval.sh` | 5장의 명령 |

### 실행 사본의 차이 (도구가 diff를 찍고 줄 수를 확인)

- **R8 실행 사본 `out/v15/R8/run/clean.ipynb` 대비: 두 줄뿐.** `NTL_CFG`의 `"h22_seed": 42` → `142`, 꼬리표 `H22_TAG = "clean"` → `"clean_s142"`. 가중치 이름은 같은 식 `xenc_clean_seed{H22_SEED}.pt`가 `xenc_clean_seed142.pt`를 냅니다.
- 원 seed 142 실행 사본 `out/v14/H22/run/s142.ipynb` 대비: R8이 s42 사본에 더한 네 가지와 같습니다(꼬리표, T4 뒤 T4c, 끝의 대리 순서쌍 점수, `NTL_CFG`의 `r8_expect`).
- 짝 순서와 동전은 `np.random.default_rng(142)`를 짝 21,242개에 맞춰 다시 뽑으므로 원 seed 142(21,447짝)와 배치 구성이 다릅니다. R8과 같은 사정입니다(같은 seed의 다른 실행).

### 대리 순서쌍 점수

R8이 만든 목록을 그대로 씁니다: `out/v15/R8/inputs/r8_px_h41.parquet`(448개, md5 `ac786971…`)과 `r8_px_r7.parquet`(920개, md5 `5709478e…`, R7 표본 A·B). R7 목록이 이미 있으므로 **학습 실행의 끝에서 둘 다 계산**합니다. 추론만 하는 둘째 실행은 VM이 사라졌을 때만 씁니다.

## 4. 실행과 자원

| 항목 | 값 |
|---|---|
| 경로 | S4(`ctx_ea59e09f0ee3`) 요청 + `out/orchestration/requests.md`. 세션 `ntl-v15r11`. **R10(`ntl-v15r10`)이 끝난 뒤**(약 21시, 추정). `pgv4-*`와 모르는 세션은 건드리지 않음 |
| VM 시간 (추정) | 준비 약 10분 + 노트북 약 96 ~ 105분(R8 clean 실측 95.5분, 원 s142 104.4분) ≈ **VM 1.75 ~ 1.95시간** |
| 멈춤 | `STOP_H` **2.5** (스펙 한도 3.7 안) |
| GPU 승인 | **Colab T4, VM 1개, 합계 2.5시간 안**(스펙). bootstrap 실패로 VM을 다시 잡으면 쓴 시간을 빼고 `STOP_H`를 줄여 합계 2.5시간 안에서 한 번만. 넘을 것 같으면 멈추고 S1에 "결정 요청"(기본값: 다시 돌리지 않음) |
| VM이 사라지면 | 가중치가 서버에 받아져 있으면 추론만 다시(`RESTORE=1`, 또는 MODE=px). 없으면 합계 2.5시간 안일 때만 처음부터 한 번 |
| CPU | smoke 약 5분(1코어, 1.7GB라 expq), 평가(평균 표 + `ntl_eval.py` 5회 약 1분, H3m 교체 2회 약 3.5분, 대리 평가 2회 약 2분) |
| 디스크 | 서버에 약 0.9GB 추가(가중치 0.87GB). 남은 공간 29GB |

중간 점검: 검증 짝 1,203개의 대칭화 정확도·손실을 132스텝마다 11번 로그에 남깁니다(쌍 분류기라 18라벨 단독 BA는 없음. R8과 같음).

## 5. 평가와 미리 적는 해석

평가 식은 `tools/eval/ntl_eval.py`(OOF)와 `tools/eval/proxy_boot.py` + 커널 셀 원문(대리)만 씁니다. 숫자는 도구 출력의 "판정 입력" 줄(소수 넷째 자리)을 그대로 옮깁니다. +0.007보다 작은 Δ에는 "잡음 안"이라고 적습니다.

### 5.1 ① 짝 빼기의 몫이 시드를 바꿔도 남는가 (OOF 2,699행)

```bash
.venv/bin/python -I tools/eval/ntl_eval.py --xslot clean_s142=out/v15/R11/clean/xenc_scores_clean_s142.parquet
.venv/bin/python -I tools/eval/ntl_eval.py --xslot h22s142=out/v14/H22/s142/xenc_scores_s142.parquet     # 원 seed 142, 같은 도구 판으로 다시
```

**차이₁₄₂ = (clean seed 142의 SK Δ) − (원 seed 142의 SK Δ)**, 출력값(소수 넷째 자리)끼리 뺍니다. R8의 같은 차이는 +0.0030입니다.

| 차이₁₄₂ | 적는 말 |
|---|---|
| ≥ +0.0020 (R8의 +0.0030과 같은 부호) | **"짝 빼기가 OOF X 이득을 올림(두 시드)"** |
| < +0.0020 | **"R8의 +0.0030은 학습 잡음 몫"** |

- 0.0020은 R8 설계 6.1의 문턱과 같습니다(원 네 시드 단독 SK Δ의 표본 SD 0.0012의 약 1.7배).
- 함께 적는 값: clean seed 142의 SK Δ·95% 구간·P·고침·망침·f·작은 묶음 경로 Δ, 쌍별 재분배 슬롯 수와 nested T, 검증 짝 대칭화 정확도(학습 전 → 후), 진짜 짝 정확도(`analysis_v14/H22_pair_xenc/p0_eval.py`), clean 두 시드 단독 값의 평균과 원 두 시드 단독 값의 평균.
- **읽을 때의 한계(미리 적음)**: 원 seed 42·142는 transformers 5.23.0에서, R8 clean은 5.24.0에서 학습했습니다(torch는 같음). R11도 그때 Colab에 깔린 판으로 돕니다. 그래서 차이에는 "짝 225개 빼기", "학습 잡음(배치 구성이 달라짐)", "라이브러리 판"이 함께 들어 있고 이 실험으로 가르지 못합니다. R4의 seed 242·342(5.24.0, 짝 빼기 없음)는 +0.0056·+0.0052였습니다. 실행의 판은 result.md에 적습니다.
- clean seed 142 단독으로 채택·묶음 판정을 하지 않습니다.

### 5.2 ② clean 두 시드 평균 (보고)

평균 표 `out/v15/R11/s_avg2/xenc_scores_clean_avg2.parquet` = (R8 clean seed 42 + R11 clean seed 142) / 2, 행별 단순 평균. 도구는 R4의 `analysis_v15/R4_xenc_seed3/avg3.py --tables … --out …`(키·id·needed·true_pair가 같은지 확인하고 점수 열만 평균)를 그대로 부릅니다.

```bash
.venv/bin/python -I tools/eval/ntl_eval.py --xslot clean_avg2=out/v15/R11/s_avg2/xenc_scores_clean_avg2.parquet
.venv/bin/python -I tools/eval/ntl_eval.py --xslot h22avg2=out/v14/H22/s_avg/xenc_scores_avg.parquet       # 원 두 시드 평균(+0.0059, 37 / 21), 같은 도구 판으로 다시
.venv/bin/python -I tools/eval/ntl_eval.py --cand H3m=out/v15/H3/oof.npz --mode replace --slot lora --xslot clean_avg2=…   # 보고만
.venv/bin/python -I tools/eval/ntl_eval.py --cand H3m=out/v15/H3/oof.npz --mode replace --slot lora --xslot h22avg2=…      # 견줄 값(12-05 기록 +0.0104, 154 / 126, 경로 +0.0122)
```

- 적는 값: clean avg2 X 슬롯의 SK Δ, 95% 구간, P, 고침·망침, f, 작은 묶음 경로 Δ, 규칙 적용 줄. H3m 교체 + clean avg2 X는 같은 칸을 **보고만** 합니다.
- H3m 교체와 함께 쓰면 X 슬롯이 달라져 점수 표에 없는 짝이 생깁니다(원 평균 표로는 필요한 순서쌍 580개 중 424개가 있었음). 도구의 "표에 있는 것" 수와 ※ 줄을 함께 적습니다.
- 채택 틀(SK Δ ≥ +0.007이고 구간 아래 끝 > 0)에 해당하는지는 도구의 "규칙 적용" 줄을 옮기기만 합니다. 묶음에 쓸지는 S1이 정합니다.

### 5.3 ③ 대리 표본 B에서 점수가 더한 몫 (보고만)

**(v15 + X[clean avg2]) − (v15 + X[점수 0])의 ΔBA_path**, R7 표본 B(H41 2,700행 + 새 행 3,595행 = 6,295행) 전체. R8 설계 6.3의 주 값과 같은 정의·같은 bootstrap입니다.

- 경로: 커널이 저장한 v15 구성 게이트 뒤 값 G3 → X 슬롯 재분배(β 0.5) → G2 중심화 → Sinkhorn → 1순위. 함수는 커널 노트북 셀 원문(`r8lib.py`).
- 점수: 대리 순서쌍 점수의 두 시드 평균 = (R8 clean seed 42의 `r8_pxs_h41`·`r8_pxs_r7` + R11 clean seed 142의 같은 표) / 2, (id_i, id_j)별. 대칭화 c가 s에 선형이라 시드별 c의 평균과 같습니다.
- T: clean avg2 OOF 표로 고른 전체 OOF T(쌍마다 하나, `h22lib.nested_T`가 돌려주는 값. R8과 같은 규칙).
- bootstrap: `tools/eval/proxy_boot.py`의 `paired_group_boot`(프롬프트 단위 paired, 2,000회, R7의 고친 프롬프트 키).
- 재현 점검 V1 ~ V3(R8 설계 6.2)이 통과해야 값을 냅니다.
- 함께 보고: seed 142 단독의 같은 몫, 원 값 (v15 + X[clean avg2]) − v15, 대조 (v15 + X[점수 0]) − v15, 표본 A(새 행만)·H41 부분·겹친 212행을 뺀 값, B3k 상수 T 민감도, 8B 더하기 구성의 같은 몫.
- 문턱은 두지 않습니다(스펙: 보고만). R8이 자기 ②에 쓰는 말(P ≥ 0.90 "전이 있음" / ≤ 0.60 "안 넘어감(추정)" / 그 사이 "못 가림")을 견줄 수 있게 P를 적습니다.

**R8 seed 42의 R7 순서쌍 점수가 아직 없을 때(미리 적음).** `out/v15/R8/px/r8_pxs_r7.parquet`은 R8의 추론만 실행(S4 큐, R10 VM 사이나 뒤)이 냅니다. R11 평가 때 그 표가 없으면: ③은 **seed 142 단독으로 표본 B**, **두 시드 평균으로 H41 2,700행**을 적고 "두 시드 평균의 표본 B 값은 R8 추론 실행 뒤"라고 적습니다. 그 실행은 R8 세션의 일이라 R11이 대신 돌리지 않습니다. 표가 오면 같은 명령으로 다시 계산해 result.md에 더합니다.

## 6. 점검

| 때 | 점검 |
|---|---|
| CPU smoke (작은 무작위 DeBERTa) | 실행 사본 diff(3장), T4(빼기 전 짝 수 = 원 s142 기록), T4c(쌍별 수 = `r8_expect.json`, 남은 짝에 대리 행 0), T7(순서쌍 목록 = 원 s142 기록), 학습 전 점수 `s_s1h`가 s142 사본과 같음(기대 0), 대리 순서쌍 표 둘(h41 448행, r7 920행, 두 순서 모두), 추론만 실행 값 = 학습 실행 값(≤ 1e-5), 산출 이름·가중치 안 seed 142 |
| GPU 실행 중 | 노트북의 T1 ~ T7, T4c, 시간 멈춤(스텝 5 ~ 55가 7.5초/스텝 초과). 어긋나면 "== H22 FAIL ==" |
| 받은 뒤 | `xenc_scores_clean_s142.parquet` 14,344행의 키·id·needed·true_pair가 원 s142 표·R8 clean 표와 같음, `s_s1h` 최대 차이(기대 0), `times_clean_s142.json`의 seed 142·T4c·가중치 md5, 끝 표시, Traceback 없음, 서버 md5 = VM md5. 평가 도구의 기준 재현 줄(블렌드 0.6342, 게이트 뒤 0.6420, SK 0.6446) |

## 7. 삭제 (보고 전)

| 지우는 것 | 남기는 것 |
|---|---|
| smoke 산출물 `out/v15/R11/smoke/`, 작업 폴더 `out/v15/R11/work_*/`(업로드 조각·ping 로그), fetcher 임시 폴더 `out/v15/R11/*/.tmp/` | 최종 가중치 `out/v15/R11/weights/xenc_clean_seed142.pt`, 점수 표(OOF·대리·평균), 학습 전 점수 npz, 곡선, times json, 로그, 실행된 노트북, 평가 로그, result.md |

학습 중간 체크포인트는 없습니다. 지운 경로와 크기는 result.md "삭제함" 줄에 적습니다. R8의 파일은 지우지 않습니다.

## 8. 결과 칸

(비어 있음. 결과는 `result.md`에 적습니다.)
