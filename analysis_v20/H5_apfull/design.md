# v20-H5 설계: B안 A′-full = train V1 특징 `--pack` 다시 세기 + 54특징·PB-115 머리 다시 맞춤 (결과 전)

작성: T1 "실험 v20-H5" (task_db94d914fa3f, dispatch ctx_90bd7533bba1), 2026-12-10 16:4x KST. 상위 S1(ctx_e33261833b1a).
근거: S8 반성 19회 3.3(R50 고침: B안은 커널·요청서·문턱까지 지어 둠), `analysis_v19/H5_apack`(A′), `analysis_v19/H7_v1probe`(pack 속도·특징 차),
`analysis_v18/H7_beyond73/survey.md` #2, Kaggle 토론 765688(`out/v18/H7/disc/all_msgs.txt` 1006행).
**비교 기준 줄**: v20 = Av20c(`ntl-v19-h3-av20c` v1, LB 0.729). 바로 앞 판 A′ = Apack(`ntl-v19-h5-apack` v1, 제출 59595056, LB 0.725, Δ −0.004 → pack 계열 닫힘).
이 카드는 GPU를 쓰지 않음(빌드만). push·제출은 S1.

## 0. 외부 가중치·입력
- (가) 커널: A′가 이미 붙이는 공개 입력 4개 + 대회 — `jinghengwu/ntl-flash-iq3xxs-segs`, `jinghengwu/ntl-glm53-iq3xxs-segs-a`, `-b`(GLM GGUF 층 조각),
  커널 출력 `estopadilla/ntl-glm-prefix-ab`(`ntl-bin/ntl-segrun`, sha256 `a9e071e1…`). 판·라이선스는 `analysis_v18/H6_public/sources.md` 그대로(12-09 14:2x 사용자 허용).
  V1 payload(`run_pipeline.py`·`features.py`·`segio.py`·`ll_model.json`)는 A′ 셀 30의 base64 문자열을 바이트 그대로(sha256 `8e955eb2…`). 새 외부 입력 0.
- (다) 커널: A′ 입력 47개에서 `lumibee/ntl-prefixb-full-115`(LumiBee, CC0-1.0, 11-24 판; 파일 sha256 앞 16자리 flash_features.csv `35c2b383fb45d479`,
  glm53_features.csv `882b695788b06fdd`, paired_token_features.parquet `55860b37a488c5a9`, spec.json `8b9513abdd1c0749`) **하나를 빼고**
  우리 비공개 데이터셋 `blkbeansoymilk/ntl-v20h5-pbpack`(이 카드가 만듦: (가) 출력 + 우리가 다시 맞춘 `ll_model.json` + 공개 spec.json 바이트 그대로)을 넣음 → 47개 그대로.
- train.csv 글은 Kaggle 커널 안에서만 읽고, 우리 데이터셋에는 특징 숫자와 id만 들어감(지문 없음). 데이터셋은 비공개.

## 1. 가설 한 줄
A′의 −0.004는 test 특징만 `--pack`으로 바뀌어 train에서 맞춘 머리와 어긋난 판이었다(추정; H7: Flash pack 특징이 공개 train 특징과 sd의 약 2%(lp_mean)·8%(fdg) 어긋남).
train 2,699행도 test와 **같은 호출**로 다시 세고(같은 payload, 같은 prefix·user_template, 160토큰, `--pack`, seq-batch 8, `--split-mid`, state f32)
머리를 그 특징으로 다시 맞추면 train·test가 한 방식이 되어 A′의 손해가 사라지고, 2×T4 경합으로 깨진 train 토큰(글 2.6%)도 없어진다.
기대 Av20c 대비 **+0.000 ~ +0.004**, 성공(LB ≥ +0.005) 약 **35%**(추정, S8 19회 1.2).

## 2. 바꾸는 것 (R51·R47 확인)
A′(Apack) 대비 바꾸는 것은 **V1 머리 둘의 train 입력 특징과, 같은 구조로 다시 맞춘 그 머리**뿐:
1. PB-115 train 특징표(`flash_features.csv`·`glm53_features.csv`·`paired_token_features.parquet`): 공개(seq-batch 8, 깨진 토큰 포함; 61개 paired는 384토큰 계산 — 토론 765688 곁가지)
   → 우리 `--pack` 160토큰 실행. 파일 이름·열·행 순서(train 순서)·`spec.json`은 공개와 같음. PB-115 머리는 원래 커널 안에서 실행마다 이 표로 다시 맞춤(셀 29 `fit_and_predict_pb115`, 코드 그대로).
2. 54특징 머리 `ll_model.json`: 같은 꼴(StandardScaler + LogisticRegression C 0.05, 18클래스)로 새 특징 전체 2,699행에 다시 맞춘 `mean`·`scale`·`coef`·`intercept` 네 값만 바꿈.
   `W` 1.5·`entropy_ref`·`prefix`·`user_template`·`max_text_tokens`·`classes` 등 나머지 키는 payload 값 그대로. 셀 30에서 payload를 푼 뒤 우리 파일로 덮어쓰는 줄 하나.
3. test 쪽 V1 `--pack`은 A′ 그대로(셀 28 `V1_PACK True`). V1 덮개·`V1_COST`·마감·몫·alpha·후처리·판독기 칸은 A′와 바이트 같음.
- **R51**: "같은 구조·같은 출력 꼴로 다시 학습한 칸"에 해당 — 머리 구조·하이퍼파라미터·출력(18클래스 log 확률)이 같고 입력 특징만 같은 방식(test와 같은 호출)으로 다시 셈.
  R51이 닫은 "특징 고침(test 쪽만)"과 달리 train·test 양쪽을 같은 방식으로 맞추는 판이다.
- **R47**: A 위에 결정 층·블렌드·새 칸을 더하지 않음(층 수·몫·식 그대로, 기존 V1 칸의 학습 입력만 바뀜) → 걸리지 않음.
- **R48**: 밑판 A′의 LB(0.725)가 이미 나옴 → 잰 적 없는 판 위에 짓지 않음.
- **R52**: 공개 레시피 단계를 옮기지 않음(데이터 고르기 없음, train 2,699행 전부).

## 3. (가) train 특징 `--pack` 커널 — 빌드만
- 한 모델에 커널 하나: `blkbeansoymilk/ntl-v20-h5-trpack-g`(GLM-5.3, 19조각), `blkbeansoymilk/ntl-v20-h5-trpack-f`(Flash, 6조각). 노트북은 모델 상수 한 줄만 다름.
  나누는 까닭: 둘을 GPU 칸 2개에 나란히 돌리면 벽시계가 약 2.3h(추정)로 줄고, 한쪽이 느린 노드에 걸려도 다른 쪽 결과는 남음.
- 커널 안: A′ 셀 30과 같은 점검(payload sha, ntl-segrun sha + lib, 조각 수, GPU 2개) → train.csv 2,699행(train 순서, `text.fillna('')`) →
  payload `run_pipeline.py`를 A′ V1 단계와 같은 인자로 부름: `--seq-batch 8 --state-dtype auto --max-text-tokens 160 --prefix <ll_model prefix> --user-template <ll_model> --pack`
  (2 GPU면 run_pipeline이 `--split-mid`를 붙임; `--ubatch-div` 1; `--shrink-min`·`--prefetch` 없음 — A′와 같음) `--budget-s` = 가드까지 남은 시간.
  state: 408,589행(공개 n_tok 합 327,619 + prefix 약 30 × 2,699) × 폭(GLM-5.3 6,144 / Flash 16,384) × 4B = 10 / 27 GB, H7 노드 `/kaggle/temp` 여유 2,513 GiB → f32 한 덩이(test와 같은 f32).
- 출력(`/kaggle/working/h5/`): `{tag}_scores.npz`, `{tag}_features.csv`(id + 24특징, 공개 csv와 같은 열), `{tag}_timing.json`, `{tag}_run.log`, `{tag}_pipeline.txt`, `summary.json`.
  끝 점검: 2,699행 다 됨, id 순서 = train.csv, 모든 값 유한, 열 = 공개 csv 열. 표시 `== H5 TRPACK <tag> DONE ==` / `H5 TRPACK FAIL`.
- 가드(쿼터 상한): **GLM-5.3 2.0h + Flash 1.5h = 3.5h**(카드 stop ≤ 3.5h). run_pipeline은 조각마다 남은 시간을 내다보고 넘으면 exit 3으로 멈춤(아무것도 안 씀) → 느린 노드면 앞쪽 조각에서 일찍 멈춤.
- 시간 추정(추정, 408,589행):
  | | 근거 | GLM-5.3 | Flash | 합 |
  |---|---|---|---|---|
  | 빠른 노드 | 토론 757199 실측(없음, seq-batch 8) 6,828 s·4,724 s, GLM 디코드 pack 1.29배(H7) | 약 1.55h | 약 1.31h | 약 2.9h |
  | H7 노드 | H7 pack 실측: 계산(멈춤 뺌) GLM 0.01653·Flash 0.01145 초/행, 올리기 725·898 s, 멈춤 약 420·335 s, tokenize 약 250·10 s | 약 2.26h | 약 1.64h | 약 3.9h |
  H7 노드에서는 두 가드 모두 모자람 → 일찍 멈추고(낭비 각 약 0.2 ~ 0.3h, 추정) 같은 바이트 새 슬러그로 다시 냄. 가드를 GLM 2.4h·Flash 1.8h(합 4.2h)로 올리는 판은 상수 둘만 바꿔 다시 빌드(S1 결정, 기본 3.5h 그대로).
- 요청서: `req/trpack_g.json`·`req/trpack_f.json`(kaggle_kernel, timeout = 가드 + 0.5h, R45: QUEUED 10분이면 같은 바이트 새 슬러그 `-g2`/`-f2`).

## 4. (나) 머리 다시 맞추기 CPU 스크립트 `refit_heads.py`
- 입력: 특징 폴더(공개 = 기준 `base`, 우리 pack = 후보 `cand`). 같은 식으로 X54(spec `features_54`, diff 6개 포함)·X61(`features_61`)·X115를 만듦(셀 29 `build_54_matrix` 그대로 import).
- 머리(셀 29와 같은 하이퍼파라미터, 동등성은 아래 점검 0에서 확인):
  - PB-115: StandardScaler → 0.55 × LR(C 0.025, max_iter 1000) + 0.45 × 평균(LGBM 18클래스 seed 42·1042·2042, n_estimators 220, lr 0.03, leaves 15, min_child 25, subsample 0.8, colsample 0.7, α 1, λ 5, n_jobs 4), clip 1e-8 → log.
  - 54특징: StandardScaler → LR(C 0.05, max_iter 1000) → log 확률(셀 29 `member_logp`와 같은 꼴).
- fold: **공식 fold**(`analysis_v4/oof_v4.npz`의 `fold`, `tools/eval/ntl_eval.py` Base와 같음)로 정직한 OOF. 재현 점검만 공개 기록과 같은 나눔(sklearn `GroupKFold(5)`, 그룹 prompt_id).
- 점검 0(코드 동등): 공개 특징으로 우리 PB-115 함수와 셀 29 `fit_and_predict_pb115`(바이트 사본 import, paired 특징만 공개 표에서 넣음)의 예측이 같은지(최대 |Δp| < 1e-9). 54특징 머리는 공개 특징 전체로 다시 맞춘 값과 payload `ll_model.json`의 `mean`·`scale`·`coef` 차를 적음(보고만).
- **기준 재현**(실패 기준): 공개 특징 + `GroupKFold(prompt_id, 5)` + PB-115 18클래스 → GLM 이진 BA(`p_glm-5.3 + p_glm-5.3-flash > 0.5`, 셀 9 식)가
  공개 기록 **0.7694 ± 0.005** 안(lumibee 노트북 `0-724-pb-115-likelihood-unlocked-glm-coverage` 3절, "strict 5-fold GroupKFold(prompt_id)").
  밖이면 카드 닫음. 3-way GLM BA(`argmax[p_기타합, p_glm-5.3, p_glm-5.3-flash]`)와 공개 0.6974도 적지만 정의가 확실하지 않아 판정에는 이진만 씀.
- **판정 입력(주)**: **V1 대리 BA Δ**. 사전 분포 zl = ntl_eval v11 기준 구성(lora 0.6 / deb 0.2 / ng 0.2 + 회사 게이트 + Sinkhorn, OOF SK 0.6446)의 SK log 확률(`gate_lp` → `sinkhorn_balance`).
  GLM 질량(`glm-5.3`+`glm-5.3-flash`) 순 위 **25%**(675행; A의 실제 V1 덮개 약 24.7%)를 고르고, 셀 29 식을 그대로 부름:
  `compute_hybrid_delta(zl, ll_18, W 1.5, entropy_ref, hybrid_alpha 0.50, marg_w 1.2, marg_href 0.90, ll_m3_override = marginal_logodds(ll_18))`
  + 큐 램프(fraction 0.30 ~ 0.40, 25%에서는 0) + `conditional_glm_vote(zl, post, auxiliary = 54특징 OOF)` → argmax → 2,699행 BA.
  Δ = BA(후보 머리·후보 특징) − BA(기준 머리·기준 특징), 구간 = ntl_eval `Base.delta`(프롬프트 150개 paired bootstrap 1,000회).
- 보조(보고만): 머리 단독 18클래스 BA·GLM 이진 BA·3-way BA·GLM 쌍 안 정답률(참 GLM 행), 덮개 40% 대리 Δ, **A′ 흉내**(기준 특징으로 맞춘 머리 + 후보 특징 검증행 → A′처럼 어긋난 판; 기대 음수, A′ −0.004 원인 확인용).
- **R54 분포 가드**(후보 OOF PB-115 확률 vs 기준 OOF, 같은 공식 fold, v20-H4와 같은 문턱): ① 최대 확률 평균 차 ≤ 0.03, ② top1−top2 차 분위 비(25·50·75) ∈ [0.85, 1.18], ③ 클래스 평균 확률 최대 차 ≤ 0.02.
  넘으면 후보 log p18에 온도 t 하나(∈ [0.5, 2.0], 최대 확률 평균을 기준과 맞춤)만 맞추고 다시 잼 → 통과면 (다)를 셀 29 상수 한 줄(`ll_18 /= t` 뒤 log_softmax)로 다시 빌드하고 주 Δ도 t를 넣은 값으로 잼. 그래도 넘으면 내지 않음.
- 54특징 머리 내보내기: `--export-ll-model`로 후보 특징 전체 2,699행에 맞춘 `ll_model.json`(위 2절 네 값만 바뀜).
- 지금 돌리는 것: **기준 쪽만**(재현 점검 + 기준 OOF 저장). 후보 쪽은 (가) 결과 뒤.

## 5. (다) test `--pack` + 새 머리 커밋 커널 `make_apfull.py`
- Apack(`analysis_v19/H5_apack/kernel_Apack`) 바이트에서: 셀 2·5·6의 입력 이름 `"ntl-prefixb-full-115"` → `"ntl-v20h5-pbpack"`(각 1곳), 셀 2(FAST_COMMIT 점검)에 우리 데이터셋 파일 6개(4 + ll_model.json + spec 같은지) 확인 한 줄,
  셀 30 payload 푼 뒤 `ll_model.json` 덮어쓰기 한 줄. 메타: id·title·code_file, dataset_sources에서 lumibee 하나 → 우리 하나. docker_image 없음, 비공개, 입력 47.
- 커밋 실행은 FAST_COMMIT 짧은 길(약 5분, 쿼터 ≤ 0.3h). 요청서 `req/commit_Apfull.json`. 데이터셋이 올라간 뒤에만 push 가능(그 전에는 빌드·점검만).
- 셀 8 `PB115_DIR = dirname(first('**/paired_token_features.parquet'))`가 우리 폴더를 찾음(그 파일을 가진 입력은 우리 것 하나).

## 6. 판정 (결과 전 고정, R55: 결과 뒤 성능 문턱 고치지 않음)
- **닫음**: (나) 기준 재현이 0.7694 ± 0.005 밖 / 12-12 09:00 전에 (가)·(다) 빌드를 못 끝냄 / (가) 출력이 2,699행·유한·id 순서 점검을 못 넘음(다시 내도 같으면).
- **제출 후보**(S1에 올림): 주 Δ(V1 대리 BA) **> 0** 이고 95% 구간 아래 끝 **> 0**, 그리고 R54 가드 PASS(또는 TEMP 뒤 PASS).
- 그 밖(Δ ≤ 0 또는 구간 아래 ≤ 0): 내지 않음, 카드 닫음.
- LB 띠(v20): A′-full − 0.729 ≥ **+0.005** 채택, ≤ **−0.004** 닫음, 그 사이 기록만. 최종 제출 칸 R47 "정직한 OOF 이득이 있는 판독기를 넣은 판" 후보로는 S1이 봄.

## 7. 시간 장부 (R43: 시험 약 4,000행, 9h 상한)
- test 실행은 A′와 같음: S10 약 6.7h, V1 창 7,380 s, 약 987글, **V1 덮개 24.7%**(≥ 20%), V1 실제 약 5,350 s(pack 1.4배 가정) 또는 약 6,690 s(1.0배), 마감 8.8h 안(H6 design 3절 표).
  PB-115 머리 맞춤은 공개와 같은 크기(2,699 × 115)라 시간 같음. 54특징 머리는 상수 바꿈뿐.
- 주 GPU 쿼터: (가) 추정 2.9 ~ 3.9h(가드 합 3.5h) + (다) 커밋 약 0.1h. 채점 실행은 쿼터 밖.

## 8. 예산·실행
- CPU: (나) 기준 약 5 ~ 10분(4코어 LGB, expq cpu), 빌드 스크립트 각 1분 안(직접). GPU push 0, 제출 0.
- 내려받기: 공개 PB-115 1.7 MB(`out/v20/H5/pb115_public/`). 판정 뒤 smoke 산출물·캐시 지움("삭제함" 줄).

## 9. 12-12 native P0 FAIL(또는 묶음) 때 순서 (S1용)
1. (가) 두 커널 나란히 push(expq `v20_h5_trpack_g`·`_f`, GPU 칸 2개). 끝나면(약 2.3h, 추정) 출력 받음.
2. `build_pbpack.py`(CPU, 1분): 두 출력 → 점검(2,699행·순서·유한·열) → paired 61개(셀 30의 `v1_token_features.py` 바이트 사본) → `out/v20/H5/pbpack_ds/`.
3. `refit_heads.py --cand`(CPU, expq 약 10분): 주 Δ·구간·R54 → 판정 입력 줄. 통과 못 하면 여기서 끝(데이터셋 올리지 않음).
4. 통과면 `build_pbpack.py --export-ll-model … --upload`(비공개 데이터셋 v1) → (다) `commit_Apfull` push(FAST_COMMIT 약 5분) → S1 제출.

## 10. 파일
- `design.md`(이 파일), `make_trpack.py` + `nb_trpack.py` → `kernel_trpack_g/`·`kernel_trpack_f/`, `req/trpack_{g,f}.json`
- `refit_heads.py`, `req/refit_base.json`, `logs/refit_base.log`, `out/v20/H5/refit/base_oof.npz`
- `build_pbpack.py`(데이터셋 짓기·올리기), `v1_token_features.py`(A 셀 30 base64 바이트 사본), `v1_stage_a.py`(A 셀 29 바이트 사본)
- `make_apfull.py` → `kernel_Apfull/`, `req/commit_Apfull.json`, `logs/make_*.log`, `result.md`
