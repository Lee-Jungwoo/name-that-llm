# v20-H4 설계: AN8 확신도 분포 가드 + calibration 온도 규칙 (R54, CPU만, GPU 0)

작성: T1 "실험 v20-H4" (task_27f82431725c, dispatch ctx_0759f74d88b5), 2026-12-10 16:3x KST. 상위 S1(ctx_e33261833b1a).
비교 기준 줄: v20 = Av20c(`ntl-v19-h3-av20c` v1, LB 0.729).
외부 가중치(이 카드): 학습 없음. 공개 native 폴더 `lightningv08/ntl-olmo2-native24-final-inference-assets` 안 `ntl-native-q8-multidepth-fivefold-0679`
(올린 사람 lightningv08, 라이선스는 H3 기록 그대로, 판 = manifest `file_hashes` sha256)에서 `oof_reference.npz`·`calibration/fold{k}.json`(H3가 받아 둔 작은 파일)과
fold 가중치의 `centered.bias`(18개 × 5 fold)만 읽음. 가중치는 bias를 뽑은 뒤 지움.
H2·H3 파일은 읽기만. 고치는 것은 H3 `build_an8_ds.py`에 부르는 한 줄뿐(diff는 result.md).

## 1. 가설·바꾸는 것
- 가설: AN8(native Q8을 추가 5,004행 + label smoothing 0.05로 다시 학습)은 구조(check_swap)가 같아도 logit 크기·클래스 치우침이 공개 판과 달라질 수 있고,
  A의 뒤쪽 층(PB-115·LGB·형제 게이팅·Sinkhorn)은 공개 분포에 맞춰져 있음. 결과(P0, 12-12 11:30 무렵) 전에 점검과 문턱을 고정함.
- 바꾸는 요소 하나: AN8 데이터셋의 `calibration/fold{k}.json` 중 `models.qwen8.plain_scale`·`centered_scale` 두 값(온도가 필요할 때만, 각 1개 곱).
  그 밖(몫 0.40, `selected_centered_weight`, 다른 모델 키, 다른 칸, 후처리)은 그대로.

## 2. 잴 것 (fold k마다, 결과 전 고정)
- 행: 공개 `fold{k}/split.json`의 `validation_rows`(539·540행). 우리 쪽 = nq8train.py fold 모드 출력 `oof_fold{k}.npz`(rows, plain, centered, centered_bias),
  공개 쪽 = `oof_reference.npz`의 같은 행. 우리 rows 집합이 split과 다르면 ERROR(= FAIL).
- 클래스 열 순서는 둘 다 manifest `classes`(nq8train이 manifest에서 읽음) — 열 바꾸기 없음.
- 두 분포(A의 `native_q8.calibrate`와 같은 식, 공개 calibration fold k 값):
  - **plain**: `P = softmax(plain × plain_scale_k)`.
  - **centered**: `Q = softmax(relative × centered_scale_k)`, `relative = centered − (같은 prompt 묶음 평균) + bias_k`.
    묶음 = train.csv `prompt_id`(검증 fold 안에서 prompt마다 18행 → A 규칙 2 ≤ 크기 ≤ 18에 모두 듦).
    bias_k: 우리 = `oof_fold{k}.npz['centered_bias']`, 공개 = 공개 fold k 가중치 `centered.bias`(sha256을 manifest와 맞춰 본 뒤 `pub_centered_bias.npz`로 남김).
- 통계(분포마다): 최대 확률 평균 `m`, top1−top2 확률 차의 25·50·75 분위 `g25·g50·g75`, 클래스별 평균 확률 `c[18]`.
  (참고 열로 단독 BA도 적음 — 판정에 쓰지 않음. `tools/eval/ntl_eval.py`의 `lsm`·`wba`를 가져다 씀.)

## 3. 판정 기준 (결과 전 고정, R54·R55)
- **문턱**(plain·centered 각각, 모두 통과해야 함):
  1. 최대 확률 평균 차 `|m_ours − m_pub| ≤ 0.03`
  2. 차 분위 비 `g_q,ours / g_q,pub`: **g25 ∈ [0.80, 1.25]**, g50·g75 ∈ [0.85, 1.18]
  3. 클래스 평균 확률 최대 차 `max_j |c_ours[j] − c_pub[j]| ≤ 0.025`
  - **결과 전 S1 고침(12-10 17시, noise_ref 근거)**: 처음 문턱(763cbc3)은 g25·g50·g75 모두 [0.85, 1.18], 클래스 평균 최대 차 ≤ 0.02였음.
    공개 OOF prompt 묶음 bootstrap(`noise_ref.py`)에서 g25 비 2.5 ~ 97.5%가 0.83 ~ 1.24, 클래스 평균 최대 차 p95가 0.0209까지 가서 잡음만으로 넘을 수 있어 넓힘.
    P0 출력(우리 OOF)이 나오기 전 고침이며 |Δm| ≤ 0.03, g50·g75 [0.85, 1.18], 온도 규칙은 그대로.
- **PASS**: 두 분포 다 통과 → 공개 calibration 그대로.
- **TEMP**: 하나라도 넘으면, 넘은 분포마다 그 scale에 곱할 온도 `t` 하나만 맞춤(넘지 않은 분포는 t = 1).
  맞춤 = 우리 fold OOF에서 `m_ours(t) = m_pub`가 되는 t를 [0.5, 2.0] 안에서 이분 탐색(m은 t에 단조, CPU). 다시 세 문턱을 잼.
  다 통과 → TEMP(t_plain, t_centered), AN8용 `calibration/fold{k}.json` 사본을 씀(이름·꼴 공개와 같음, 두 값만 `× t`, indent 2).
  [0.5, 2.0]에서 m을 맞출 수 없거나 맞춘 뒤에도 넘으면 → **FAIL**("AN8 내지 않음, S1에 올림").
- AN8 전체: fold 0~4가 다 PASS/TEMP여야 올림. 한 fold라도 FAIL → AN8 내지 않음.
- 성능 문턱(P0 Δ, LB 띠)은 이 카드가 정하지 않음(H2·H3 그대로). 위 숫자는 결과 뒤 고치지 않음(R55).

## 4. 이 카드의 판정 (자기 대조, 결과 전 고정)
- (a) 공개 fold 0 OOF를 "우리 것"으로 넣으면 **PASS**(fold 1~4도 같은 방식으로 돌려 PASS인지 적음).
- (b) 공개 fold 0의 plain·centered·bias를 모두 **× 0.7** 한 사본 → 온도 맞춤 전 **FAIL**, 맞춘 뒤 **TEMP**(t ≈ 1/0.7 ≈ 1.43).
- (c) 같은 방식 **× 1.4** 사본 → 맞춤 전 FAIL, 맞춘 뒤 TEMP(t ≈ 0.71).
- (d) (FAIL 길 점검, 참고) 공개 fold 0의 클래스 한 개(열 0) plain·centered logit에 +1.0 → 온도로 못 고치므로 최종 **FAIL** 기대.
- (e) (꼴 점검, 판정용 아님) H2 K0 nq8probe는 logit을 저장하지 않았으므로, 같은 24행인 공개 `fold0/numeric_probes.npz`의 plain(K0 parity 기준값)을
  "우리 것"으로 넣어 24행 입력이 도는지만 봄(centered 없음 → plain만).
- **카드 PASS** = (a) PASS, (b)·(c) FAIL→TEMP 복구, design·코드·결과 커밋. 아니면 고친 뒤 다시(문턱 숫자는 그대로), 끝내 안 되면 FAIL로 보고.

## 5. build_an8_ds 연결 (설계)
- `build_an8_ds.py`에서 check_swap PASS 바로 다음에 한 줄: `dist_guard.an8_hook(PUB, tgt, src, simulate)`.
  - fold 0~4 모두 `src[k]`(= `…/nq8/fold{k}/trainables.safetensors`) 옆 `…/nq8/oof_fold{k}.npz`로 가드를 돌림(--simulate면 공개 OOF를 우리 것으로 = 경로 시험).
  - TEMP fold는 조립 폴더의 `calibration/fold{k}.json` 하드 링크를 먼저 끊고(공개 파일 보호) TEMP 사본을 씀 → check_swap을 다시 돌려 PASS 확인.
  - 하나라도 FAIL 또는 OOF 없음 → False → `sys.exit(1)`(올리지 않음). 판정 줄을 `logs/`에 남기도록 표준 출력.
- 순서: 조립 → check_swap → **dist_guard(fold 0~4)** → (TEMP면 json 바꿔 넣고 check_swap 다시) → `--upload`.

## 6. 데이터·예산
- CPU만(서버 4코어), GPU·TPU push 0, 업로드 0. 약 1.5h 추정(상한 2h).
- 내려받기: 공개 fold 가중치 5 × 180 MB ≈ 0.9 GB(5 GB 아래, df 32 GB 남음). bias 뽑은 뒤 지우고 "삭제함" 줄.
