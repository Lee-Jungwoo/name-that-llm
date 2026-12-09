# v19-H6 A′+D″ = Apack + 27B(0.25h, 여백 작은 비GLM 행 몫 0.15) — 설계 (결과 전)

- 세션: T1 실험 v19-H6 (task_1e514a98ee30, dispatch ctx_a23e10c29e5f). 상위 S1(ctx_e33261833b1a).
- 근거: A′ = v19-H5(`analysis_v19/H5_apack`, 제출 59595056), D″ = v19-H2 Dv20pr(`analysis_v19/H2_D` 14절, 제출 59594702).
- 외부 가중치: **D″(Dv20pr)와 같음**(입력 48개: A의 공개 입력 + 우리 27B 묶음 사본 `blkbeansoymilk/ntl-27b-run6a-bundle`, 12-09 14:2x 사용자 완전 허용). 새로 더하는 입력 없음.

## 1. 가설 한 줄
D″의 V1을 `--pack`으로 돌리면(H5와 같은 바꿈) 2×T4 경합으로 깨지던 test 토큰이 없어지고 V1이 약 1.4배 빨라진다. 그 위에서 27B(0.25h)를 V1 앞에 돌린 D″ 효과를 얹는다.

## 2. 바꾸는 요소 (코드 근거)
- **ApackD(카드 그대로, 주 커널)**: `kernel_Dv20pr` **셀 31** 한 줄(Av20c의 셀 28; D″가 그 앞에 셀 셋 d27b.py·d_blend.py·27B 단계를 넣어 번호가 3 밀림): `V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False` → **`True, 1, 8, False`**. H5와 같은 줄. 슬러그 `blkbeansoymilk/ntl-v19-h6-apackd`.
- **ApackDc(대안, S1 선택용)**: ApackD + 같은 셀 `V1_COST` 줄의 행 비용 둘(row_s_flash 0.01172 → 0.009728, row_s_glm53 0.019489 → 0.016176, ×0.83). 고정 비용은 그대로. 슬러그 `blkbeansoymilk/ntl-v19-h6-apackdc`.
- 점검: `make_apackd.py` → `logs/make_apackd.log` **== MAKE APACKD PASS (27/27) ==**. Dv20pr 대비 바뀐 곳은 셀 31의 그 줄(들) + 메타 id/title/code_file뿐, docker_image 없음, 비공개, 입력 48(≤ 50), 27B 셀 28 ~ 30(D27_BUDGET_H 0.25)·섞기 셀 37 바이트 같음, `--pack` 흐름(셀 34 → 단계 셀 32 → payload run_pipeline.py, sha 고정 8e955eb2ef80) 이어짐, expq.validate 오류 없음.

### 2.1 카드 가정과 다른 점 (결과 전에 적음) — ApackD는 V1 덮개를 되찾지 못함
- V1 단계(셀 32 `prefix_variant_stage.py`)는 **시작할 때 한 번** `fits = 1.1 × (고정 + (row_s_flash + row_s_glm53) × 누적 row) ≤ left()`로 글 수를 정하고, 뒤의 다시 계획(`glm53_shrunk`)은 **줄이기만** 함. `V1_COST`가 그대로면 V1은 `--pack`의 속도를 모르고, 27B가 먹은 0.25h만큼 창이 줄어든 채로 D″와 **같은 수**를 고름. 빨라진 몫은 마감 전 빈 시간으로 남음.
- 그래서 카드의 "ApackD 약 980글"은 한 줄 바꿈으로는 나오지 않음(ApackD ≈ D″ 덮개). 980글을 원하면 V1이 고르는 식에 속도를 알려야 함 → **ApackDc**(행 비용 ×0.83).
- ApackDc의 위험: `--pack`이면 run_pipeline.py 안 shrink가 꺼짐(`can_shrink = … and not a.pack`). 실제 속도가 계획보다 느려 GLM-5.3이 예산을 넘으면 exit 3 → `fallback_s10`(그 실행은 V1 전부 잃음, A 스택 그대로; V1 몫 약 +0.03 OOF). 넘치지 않을 조건은 `--pack` 속도 ≥ **약 1.05배**(아래 셈). 저자 측정은 1.4배(첫 segment 작은 시험), A′ LB로는 속도를 알 수 없음.
- 27B 행 고르기(d_blend `V1_SEL`, 옛 V1_COST 사본, "V1이 지금 시작한다면")는 두 커널 모두 그대로 → 27B는 GLM 순위 위쪽 약 987글을 뺌. ApackDc에서는 V1이 실제 고르는 약 984글과 거의 같음(D″·ApackD에서는 818 ~ 987위 약 170글이 V1도 27B도 안 받음, D″와 같음).

## 3. V1 덮개 셈 (추정; H2 14.2·H5 3과 같은 가정: 시험 4,000글, 글당 154행, S10 6.7h, V1 마감 8.8h, 예비 180초, 고정 1,964초)
| | V1 창(left) | 계획 글당 | 고르는 글 | 덮개 | 실제 V1 시간 1.0배 / 1.4배 | 남는 시간(1.4배) |
|---|---|---|---|---|---|---|
| A(Av20c) | 7,380 s | 4.81 s | 약 987 | 24.7% | 6,708 / 5,352 s | — |
| A′(Apack) | 7,380 s | 4.81 s | 약 987 | 24.7% | — / 5,352 s | 2,028 s(약 0.56h; H5 "0.37h"는 1.0배 대비 줄어든 몫) |
| D″(Dv20pr) | 6,480 s | 4.81 s | 약 817 | 20.4% | 5,891 s / — | — |
| **ApackD** | 6,480 s | 4.81 s | **약 817** | **20.4%** | — / 4,769 s | 1,711 s(쓰이지 않음) |
| **ApackDc** | 6,480 s | 3.99 s | **약 984** | **24.6%** | **6,693 s(213 s 넘침 → fallback 위험)** / 5,342 s | 1,138 s |
- 카드 숫자와 비교: 카드는 D″ 약 880글, ApackD 약 980글. 이 셈으로는 D″ 약 817(H2 설계 약 810), ApackD 약 817, ApackDc 약 984.
- 넘침 손익 분기: 1,964 + 984 × 4.81 / s ≤ 6,480 → s ≥ 1.047.

## 4. 기대 (추정)
- ApackD − D″ = pack 효과(H5 기대 +0.000 ~ +0.004).
- ApackD − A′ = D″ − A 와 같은 꼴: 27B 몫 − V1 덮개 987 → 817 손실. 대리(H2 14.4) 순 −0.0014(G_V1 0.010) ~ −0.0027(G_V1 0.030).
- ApackDc − A′ = 27B 몫만(덮개 손실 없음): 대리 −0.0007, 실제는 27B가 여백 작은 행에서 A보다 얼마나 나은지에 달림. 단 속도 < 1.05배면 V1 전부 잃음(−, 크기 V1 몫만큼).
- 종합: max(A′, Av20c) 위 기대 −0.003 ~ +0.005(추정). 양수는 27B가 대리보다 확실히 나을 때만.

## 5. 비교 대상과 판정 (결과 전 고정)
- 주 비교: **LB(ApackD 또는 ApackDc) − 기준 LB**. 기준은 A′(59595056)·D″(59594702)·Av20c LB 셋이 나온 뒤 S1이 고름. **기본: max(LB(A′), LB(Av20c))**. OOF가 없어 `ntl_eval.py` 입력 없음(LB만).
- R18 기준 구성: v19 기준 = H9 0.3 / V17H1 0.7 + clean3 X(LB 0.659). 판정 시점에 A 계열이 기준이면 위 기본을 주 비교로 씀.
- **띠**: Δ ≥ **+0.005** → 채택 후보, Δ ≤ **−0.004** → 닫음(원인 후보: 27B 몫 손해, ApackDc면 fallback), 그 사이 → 차이 없음(다시 내지 않음).
- 보조 읽기: ApackD − D″ ≈ pack 효과(H5 띠와 함께 S1이 봄).
- 어느 커널을 낼지(ApackD = 카드, ApackDc = 덮개 되찾기)는 S1이 정함. 이 세션의 기본값은 카드대로 ApackD를 주 커널로 하고, ApackDc는 커밋 실행까지만 해 둠.

## 6. 예산·시간
- CPU: 빌드·점검 1분 안(직접). GPU 학습 0.
- Kaggle: 커밋 실행 FAST_COMMIT 짧은 길 둘 × 약 5분. 채점 약 7.5h(쿼터 밖). QUEUED 20분이면 같은 바이트 새 슬러그로 나란히, 먼저 도는 쪽만 남김.
- 제출은 S1(12-10 UTC 하루 몫). 이 세션은 제출하지 않음.

## 7. 파일
- `make_apackd.py`(두 변형 빌드 + Dv20pr 대비 diff 점검 + expq.validate), `logs/make_apackd.log`
- `kernel_ApackD/`(입력 48), `kernel_ApackDc/`(입력 48), `req/commit_ApackD.json`·`req/commit_ApackDc.json`(requester T1 v19-H6 ctx_a23e10c29e5f)
