# v20-H5 결과: B안 A′-full 지어 둠 — (가)·(나)·(다) 빌드 PASS, 기준 재현 PASS (CPU만, GPU push 0, 제출 0)

- design 커밋 **4b95cba**(결과 전, 문턱 먼저). 비교 기준 줄: v20 = Av20c(LB 0.729), 밑판 A′ = Apack(LB 0.725).
- 상태: **12-12 native P0 FAIL(또는 묶음) 때 바로 낼 수 있게 지어 둠.** 후보 쪽 판정 입력은 (가)를 돌린 뒤에만 나옴.

## (가) train `--pack` 커널 두 개 — 빌드 PASS, push 안 함
- `make_trpack.py` → `logs/make_trpack.log` **== MAKE TRPACK PASS (21/21) ==**.
  - `kernel_trpack_g/` = `blkbeansoymilk/ntl-v20-h5-trpack-g`(GLM-5.3, 입력 4: segs-a·segs-b·`estopadilla/ntl-glm-prefix-ab`·대회), ipynb sha256 앞 12자리 `5dea5ce3c7e8`, 가드 **2.4h**, 요청서 `req/trpack_g.json`(job `v20_h5_trpack_g`, timeout 2.9h).
  - `kernel_trpack_f/` = `blkbeansoymilk/ntl-v20-h5-trpack-f`(Flash, 입력 3), `5143a946d69d`, 가드 **1.8h**, `req/trpack_f.json`(job `v20_h5_trpack_f`, timeout 2.3h).
  - 점검: payload base64가 A′ 셀 30 문자열 그대로(sha `8e955eb2ef80`), ntl-segrun pin `a9e071e1529b` = A′, 호출 인자 = A′ V1 단계(seq-batch 8, state auto, 160토큰, ll_model prefix·user_template, `--pack`; ubatch-div·shrink·prefetch 없음),
    비공개·GPU·인터넷 없음·docker_image 없음·machine_shape = A′, 입력 모두 A′도 붙이는 것, 두 노트북 차이는 `TAG`·`GUARD_H` 두 줄뿐, expq.validate 오류 없음.
  - 커널 끝 점검(돌 때): 2,699행·train 순서·공개 csv 열·유한·npz id 순서·pack True·state f32·seq-batch 줄임 없음 → `== H5 TRPACK <tag> DONE ==`.
  - **S1 결정(12-10, 결정 요청 해소)**: P0 FAIL이면 native 쪽 약 10h가 풀리므로 다시 내는 낭비보다 한 번에 끝내는 쪽 → `make_trpack.py --guard-glm 2.4 --guard-flash 1.8`(합 4.2h)로 다시 빌드, `logs/make_trpack.log` **== MAKE TRPACK PASS (21/21) ==**(design 3절의 가드 합 3.5h를 이 값으로 바꿈). R45용 새 슬러그: `make_trpack.py --guard-glm 2.4 --guard-flash 1.8 --suffix 2`(같은 바이트, `-g2`/`-f2`).
- `build_pbpack.py`(두 출력 → 데이터셋 폴더, `--upload`로 비공개 `blkbeansoymilk/ntl-v20h5-pbpack` 만듦): 가짜 점수로 smoke **PASS (8/8)**(ll_model.json 포함).
  paired 61개는 A 셀 30의 `v1_token_features.py` 바이트 사본(sha16 `6c82f4e6cf4b8b1e`)으로 계산, 공개 열 순서·index `id`·float64. spec.json은 공개 바이트 그대로.

## (나) 머리 다시 맞추기 `refit_heads.py` — 기준 쪽 실행 PASS
- expq `v20_h5_refit_base`(CPU 4코어, 6분 25초, RSS 0.30 GB), 로그 `logs/refit_base.log`, 출력 `out/v20/H5/refit/base_oof.npz`. lightgbm 4.7.0(공용 .venv에 없어 `out/v20/H5/pylib`에 `--target`으로 따로 깜).
- 로그 그대로:
  - 사전 분포: `ntl_eval v11 구성 OOF SK BA 0.6446 (기대 0.6446)`
  - 점검 0: `점검 0 PB-115 (셀 29 fit_and_predict_pb115 vs 우리 함수, 300행): 최대 |Δp| 5.55e-17 → 같음`
  - 점검 0(보고만): `54특징 레시피(공개 특징 전체 → payload ll_model.json): mean 최대 차 8.50e-02, scale 최대 상대 차 1.15e-02, coef 최대 차 3.442e-01 (coef 최대 |값| 0.663)`
    → payload의 54특징 머리는 이 공개 특징표 그대로에서 맞춘 것이 아님(추정: 다른 판의 특징; `flash:n_tok` 평균은 같음). 그래서 A′-full의 54특징 머리는 "공개 머리와 같은 값"이 아니라 "같은 꼴로 우리 특징에 맞춘 값"임. 이 머리는 A에서 PB-115가 실패할 때의 대체와 `conditional_glm_vote`의 보조 표(GLM 쌍 argmax)로만 쓰임.
  - **기준 재현**: `GroupKFold: GLM 이진 BA 0.7690 (공개 0.7694, 차 -0.0004) → 재현 PASS (±0.005) | 3-way BA 0.6971 (공개 0.6974, 차 -0.0003, 판정 밖) | 18클래스 BA 0.2434`
  - 공식 fold 기준: `18클래스 BA 0.2416, GLM 이진 BA 0.7692, 3-way BA 0.6961, GLM 쌍 정답률 0.9567, NLL 2.2879 | 54특징 단독 BA 0.2049`
  - V1 대리: `덮개 0.25: BA 0.6950 (사전 SK 0.6446) | 고른 행 674, 바뀐 몫 0.0997, tp18 2.003, w18 0.749`, `덮개 0.40: BA 0.6972 (… 고른 행 1079, 바뀐 몫 0.1093)`
  - `기준 재현 입력: GLM 이진 BA 0.7690 vs 0.7694 (±0.005) → PASS | 점검 0 PASS | 기준 V1 대리 BA(덮개 0.25) 0.6950` / `== REFIT BASE DONE ==`
- 후보 쪽(`cand`)은 가짜 특징으로 smoke만(R54 가드·TEMP 길·주 Δ·A′ 흉내·"판정 입력" 줄 출력 확인, 숫자 판정 밖). 진짜 입력은 (가) 뒤.
- 참고: S1이 v20-H4에서 R54 문턱(g25 비 0.80~1.25, 클래스 ≤ 0.025)을 AN8용으로 고쳤음. 이 카드는 design 4b95cba 문턱(0.85~1.18, 0.02)을 그대로 씀(PB-115 머리 분포는 다른 표라 고치지 않음; S1이 맞추라 하면 결과 전에 고침).

## (다) test pack + 새 머리 커밋 커널 — 빌드 PASS, push 안 함
- `make_apfull.py` → `logs/make_apfull.log` **== MAKE APFULL PASS (21/21) ==**. `kernel_Apfull/` = `blkbeansoymilk/ntl-v20-h5-apfull`, ipynb sha256 `ed914eb992eb…`, 입력 47(= A′), docker_image 없음.
  - Apack 대비 바뀐 셀: 2(입력 이름 1곳 + 파일 5개 확인 1줄), 5·6(입력 이름 1곳씩), 30(ll_model.json 덮어쓰기 1줄; format·W 같음 assert). 메타: id·title·code_file, dataset_sources의 `lumibee/ntl-prefixb-full-115` 자리에 `blkbeansoymilk/ntl-v20h5-pbpack`.
  - R54 TEMP 길: `--pb-temp t`면 셀 29 `ll_18 = np.log(p18)` 한 줄만 바뀜(빌드 23/23 확인 뒤 기본으로 다시 빌드).
  - 요청서 `req/commit_Apfull.json`(requester S1, job `v20_h5_apfull_commit`, FAST_COMMIT, timeout 1h). **데이터셋이 올라간 뒤에만 push 가능.**

## 시간·위험 (결과 전 추정)
- (가) 쿼터: 빠른 노드 약 2.9h, H7 노드 약 3.9h(design 3절 표). 가드 GLM 2.4h + Flash 1.8h = **4.2h**(S1 결정)는 H7 노드 추정(2.26h·1.64h)도 덮음. 그보다 느리면 run_pipeline이 조각마다 내다보고 일찍 exit 3 → 같은 바이트 새 슬러그로 다시.
- 두 커널은 GPU 칸 2개에 나란히 → 벽시계 약 2.3h(추정). (다) 커밋 약 0.1h.

## 12-12 native P0 FAIL(또는 묶음) 때 낼 순서
1. `expq submit --file analysis_v20/H5_apfull/req/trpack_g.json`, `…/trpack_f.json`(나란히, 가드 2.4h·1.8h, 쿼터 상한 합 4.2h, 벽시계 약 2.3h 추정). QUEUED 10분이면 `make_trpack.py --guard-glm 2.4 --guard-flash 1.8 --suffix 2` → `trpack_g2/f2`.
2. 둘 다 DONE → `refit_heads.py export --feat-dir out/v20/H5/pbpack_ds --ll-model-out out/v20/H5/pbpack_ds/ll_model.json`은 특징이 폴더에 있어야 하므로 먼저
   `build_pbpack.py --glm out/v20/H5/kernel_out_trpack_g/h5 --flash out/v20/H5/kernel_out_trpack_f/h5 --out out/v20/H5/pbpack_ds` → export → `build_pbpack.py … --ll-model out/v20/H5/pbpack_ds/ll_model.json`(점검 다시).
3. `refit_heads.py cand --feat-dir out/v20/H5/pbpack_ds --base-npz out/v20/H5/refit/base_oof.npz --base-feat-dir out/v20/H5/pb115_public --out out/v20/H5/refit/cand_oof.npz`(expq CPU 약 7분) → "판정 입력" 줄.
   Δ > 0 · 구간 아래 > 0 · R54 PASS가 아니면 여기서 닫음(데이터셋 올리지 않음).
4. 통과 → `build_pbpack.py … --ll-model … --upload`(비공개 v1) → (TEMP면 `make_apfull.py --pb-temp t`) → `req/commit_Apfull.json` push → S1 제출. LB 띠 0.729 대비 ≥ +0.005 채택, ≤ −0.004 닫음.

## 삭제함
- smoke 산출물(scratchpad: 가짜 커널 출력 `fake/` 12,172,013 B, 가짜 데이터셋 `ds/` 2,653,689 B, quick OOF `q_base.npz`·`q_cand.npz` 2,269,788 B, payload 풀어 본 것 67,742 B), 합 17,163,232 바이트.
- 남김(카드 미결, 후보 단계에 씀): `out/v20/H5/pb115_public/`(공개 PB-115 1.7 MB 사본, CC0), `out/v20/H5/payload/ll_model.json`(25 KB), `out/v20/H5/pylib/`(lightgbm 8.8 MB), `out/v20/H5/refit/base_oof.npz`(1.1 MB). 카드를 닫을 때 pylib·pb115_public을 지움.
