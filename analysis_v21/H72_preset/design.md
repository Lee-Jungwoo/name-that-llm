# v21-H72 design: 0.735 공개 프리셋 판(R85 순위용) — 패치 스크립트 + Av734tppre 빌드

- **R84 첫 줄**: (a) E × p(LB) ≈ **+0.001 × 0.6 = +0.0006**. (b) 검정력 줄 = 기대 LB Δ / LB 재읽기 2 SD = 0.001 / (2 × 0.0008, R74 재실행 σ) = **0.63**. 공개 글이 말하는 ±0.001 ~ 0.002 잡음을 σ 0.0011로 잡으면 0.45입니다. train 대리는 없습니다(아래 4장). 이 칸은 R85 순위용 칸이라 R64 · R69가 풀립니다. 기준 교체나 최종 선택(R77)의 근거로 쓰지 않습니다.
- T1 v21-H72(task task_09f155234282, dispatch ctx_0e226d33c88a), 12-13 16:3x KST. 상위 S1 ctx_e33261833b1a. 카드 줄 `3d339d5`(hypotheses_v21).
- 근거: S8 31회 3.3(`out/orchestration/reflection_20261213-1620.md`), spec_v21 덧붙임 5의 R85(하루 1칸 순위용 판)와 R86(바탕과 무관한 패치 스크립트는 결과 전에 지어도 됨). 결정 나무는 `analysis_v21/hypotheses_v21.md` '결정 나무 — 채점 중 4판'을 따릅니다. 이 판은 '07:30 KST까지 LB 안 옴' 줄과 '둘 다 ≤ 0.734' 줄, 그리고 12-14 칸의 '+ 프리셋' 판들에 쓰입니다.
- 기준(R18): v21 = Av734p20(LB 0.734). 바탕 무관 판의 바탕은 Av734tp(H15, LB 0.734, 같은 출력 재실행)입니다.
- 승인: 서버 CPU 1h, GPU 0(빌드만), 제출 0. push와 제출은 S1이 합니다.

## 1. 0.735 판들이 바꾼 상수 (diff 다시 읽음: `analysis_v21/H67_pubpart/logs/diff_*.diff`, `analysis_v21/H29_pubdiff/logs/diff_*.diff`)

비교 바탕은 V46 = lightningv08 `0-734-qwen3-8-27b-glm-gpt-style-pairs`(우리 A의 원본, sha256 `0fcdd353…`)입니다.

| 판 | 계보 | V46 대비 바뀐 코드(EDA · 그림 셀 뺌) | 공개 점수 | 판 · 받은 파일 sha256 | 라이선스 |
|---|---|---|---|---|---|
| **areebbb `0-735-the-model-lineup` V66** | **V46 그대로 + 상수** | `--hybrid-alpha` '0.50' → '0.55'; `CLM_W` 0.5 → 0.6; 새 상수 `STYLE_SCALE = 0.5`, `style_decisions(…, CLM_W, …)` → `STYLE_SCALE`(문체 모델은 0.5 그대로) | 0.735 · 0.733(같은 코드 두 번) | V66은 직접 받지 않았습니다. 아래 두 사본이 "V66 code cells unchanged"라고 적혀 있습니다. 지금 판은 V71(H29가 받음, `95797453…`)이며 다른 계보 코드(kozykappa 0.730 + sanpier 0.733)입니다 | Apache 2.0(노트북 본문 표기) |
| proamari `ntl-the-line-up-who-is-mistaken-for-whom` | V66 사본 | 위 셋과 바이트가 같습니다(주석 포함). 모듈 19개가 바이트 같습니다. 그 밖에는 앞에 붙인 EDA 셀(재채점 때 건너뜀) 하나뿐입니다 | 0.735 주장(제목) | lrt 12-12 23:07Z, 받은 파일 `a71edd4d…`(12-13 15:44 KST, H67) | Apache 2.0 계보(본문 credit); 노트북 메타 라이선스는 API로 확인하지 못했습니다 |
| leoprovorov `he-who-must-not-be-named` | V66 사본 | 위와 같습니다(셋 바이트 같음). 앞에 EDA 셀 하나 | 0.735 파이프라인 주장(본문); ops_pub_seen v44 주장 0.734 | lrt 12-12 23:07Z, `4fc72943…` | 같음 |
| romanrozen `icefire-v4-ember-glm-0-55-class-lm-0-6` v1 | **V64 / sanpier 0.733 계보(문체 모듈 없음)** | 프리셋 `ember`: alpha 0.55, clm_w 0.6 | 0.735 | 받지 않았습니다(prvsiyan이 바이트 같은 사본이라고 적음) | Apache 2.0(prvsiyan credit 표) |
| prvsiyan `the-prompt-is-not-the-author` v48 | IceFire 사본 | 상수는 위 둘(ICEFIRE 사전)입니다. **모듈이 다릅니다**: `gpt_writing_style.py` 없음, `clm_member.py`에서 전체 글 머리(p_full)를 빼고 288토큰만 씀, CLM 셀을 새로 씀(smoke · 리허설 · 시간 가드), 데이터셋은 jinghengwu 사본 | 0.735 주장 | lrt 12-12 20:51Z, `ce8cde22…` | Apache 2.0(본문 credit 표) |
| banany338 `…0-735-explained…` · dennis6886 IceFire 보간 | IceFire 계보 | prvsiyan과 같은 모듈 차이(`gpt_writing_style.py` 없음, clm_member 11줄) | 0.735 주장 · 보간 | H29 받음 | Apache 2.0 계보(H29) |

- **결론: 상수는 둘뿐인지 확인했습니다.** V46 계보로 옮기면 상수 두 개(GLM 몫 0.55, CLM_W 0.6)가 바뀝니다. 여기에 문체 모델이 읽는 몫을 0.5에 묶는 줄이 하나 더 붙습니다(새 상수 `STYLE_SCALE = 0.5` 한 줄 + 인자 하나 바꾼 줄 하나).
  - 이 묶는 줄은 V66 사본 둘에 바이트 같이 들어 있습니다. 그래서 문체 단계의 행동은 V46 그대로입니다.
  - IceFire 계보(prvsiyan 등)는 상수가 같지만 모듈이 다릅니다(문체 모듈 · 전체 글 머리 없음). 그래서 우리 A(V46 계보)에 옮길 대상은 **areebbb V66 꼴**입니다. IceFire 쪽 모듈 차이는 R51 · R69상 상수 패치가 아니므로 옮기지 않습니다.
- 공개 LB 실측(areebbb 본문 그림 13): 무게 0.5 · 몫 0.50은 0.733 · 0.733 · 0.734, 무게 0.6 · 몫 0.55는 0.735 · 0.733(V66) · 0.735(IceFire), 무게 0.7은 0.733입니다. 평균 차이는 약 +0.001이고 잡음 안입니다. 위 (a)의 E는 여기서 왔습니다.

## 2. 패치 스크립트 `make_h72.py --base <kernel dir> [--name <이름>]` (R86: 바탕 무관)

- 바꾸는 줄 셋(줄 단위로 정확히 일치해야 하고, 노트북 전체에서 한 번씩만 나와야 함):
  1. V1 셀의 `_cmd` 줄: `'--hybrid-alpha', '0.50'` → `'0.55'`. 주석은 출처 표기로 바꿉니다.
  2. CLM 셀: `CLM_ENABLED, CLM_W, CLM_MAX_CHANGED, CLM_BS = True, 0.5, 0.25, 8` → `0.6`, 그리고 그 아래에 `STYLE_SCALE = 0.5` 한 줄을 넣습니다.
  3. CLM 셀: `style_decisions(…, CLM_GPT4, CLM_W, STYLE_FILE)` → `STYLE_SCALE`.
- 점검(모두 PASS여야 커널 · 요청서를 씀, H71 make 꼴):
  - 바탕 ipynb sha를 기록합니다. 바뀐 셀은 두 셀뿐이어야 하고, 셀 수 · nb 메타데이터는 그대로여야 합니다.
  - 셀 안 difflib: 바뀐 줄은 3줄이고 4줄이 됩니다(넣은 한 줄 포함). 주석을 뺀 코드는 상수 / 인자 토큰만 다릅니다.
  - **파일 바이트 diff**: 바탕 파일과 새 파일의 줄 diff가 위 3 → 4 줄뿐이어야 합니다(같은 직렬화 `indent=1`).
  - 출처 대조: 주석을 뺀 새 줄 코드가 proamari · leoprovorov 사본의 해당 줄과 같아야 합니다(받은 파일이 있을 때). 옛 줄은 V46에 있어야 합니다.
  - **R80 CPU 점검**:
    - (i) 모든 코드 셀 compile을 바탕과 비교합니다.
    - (ii) 상수 줄을 exec해 CLM_W 0.6, STYLE_SCALE 0.5, 나머지는 같은지 봅니다.
    - (iii) 노트북 안 `prefix_variant_stage.py`(= v1_stage.py로 복사되는 것)를 scratch에 쓰고 argparse를 셀의 실제 `_cmd` 리스트(가짜 경로)로 파싱합니다. hybrid_alpha 0.55(바탕 0.50)이고 나머지 인자가 같아야 합니다.
    - (iv) `compute_hybrid_delta`를 가짜 입력으로 불러 0.55가 식 그대로 들어가는지 보고, ramp 최대 0.65 ≤ 1인지 봅니다.
    - (v) CLM 셀 AST에서 STYLE_SCALE이 맨 위 수준에 정의되고 사용보다 앞에 오는지, style_decisions 호출이 하나인지 봅니다.
  - 메타데이터는 id · title · code_file만 다르고, dataset_sources는 바탕과 같아야 합니다(새 외부 입력 0). 쓴 파일을 다시 읽어 같은지 봅니다. expq.validate 오류는 0이어야 합니다.
- `--check-only`: 쓰지 않고 점검만 합니다. 바탕 무관을 보이려고 Av734tp · Av734q38 · Av734tpkim · Av734q38kim · Av734notwin · Av734noinj1에 모두 돌립니다.

## 3. 빌드 · 요청서

- 지금 빌드는 **Av734tppre** = Av734tp + 위 패치 하나입니다. 커널은 `kernel_av734tppre/`, 슬러그는 `blkbeansoymilk/ntl-v21-h72-av734tppre`입니다.
- FAST_COMMIT 요청서 `req/av734tppre.json`: kaggle_kernel, H71 꼴과 같은 done/fail 표지, timeout 4h.
  - **1 GPU는 안 됩니다.**
    - A의 GSQ 셀에 `assert torch.cuda.get_device_capability(0) >= (7, 5)`가 있어 P100(SM 6.0)에서 멈춥니다.
    - 커밋 가속기로 9h 재채점도 돕니다(T4 1장 칸은 Kaggle에 없음).
    - 그래서 T4×2(`NvidiaTeslaT4`, 바탕과 같은 메타)입니다. T4×2 자리가 막혀 있으면 요청서는 QUEUED로 기다립니다(R45 10분 규칙은 S1 / expq).
  - FAST_COMMIT 경로에서는 V1 셀 · CLM 셀이 둘 다 `not FAST_COMMIT`으로 건너뜁니다. 그래서 커밋은 노트북이 도는지만 보여 줍니다. 바뀐 두 단계의 증거는 2장의 R80 CPU 점검입니다.
- 제출 요청서 `req/submit_av734tppre.json`: s1_decision, 커널 v1, S1 dispatch.

## 4. 판정 · 대리

- train 대리가 없는 이유: V1 GLM 단계(α)와 CLM 단계(W)는 test 쪽 GLM 우도 · 태그 LM 출력에만 작용합니다. A 근사 OOF에는 이 두 단계의 train 행 출력이 없습니다(H29 K5 대리는 V1 흉내이고, α 0.50 대 0.55를 가르는 정직 대리가 아닙니다). 그래서 판정은 LB 하나뿐이고, R85상 **순위용**입니다.
- LB 읽는 법(결과 전 고정):
  - ≥ 0.736: 순위용 판으로 남깁니다. 그래도 기준 교체는 하지 않습니다(R77 · R85). 다만 덮개 판에 얹는 다음 판(12-14 칸 '+ 프리셋')의 근거가 됩니다.
  - 0.734 ~ 0.735: 잡음 안이므로 무승부로 기록합니다.
  - ≤ 0.733: 프리셋 길을 닫습니다(R83 다음 가정 없음 — 무게 곡선이 공개에서도 평평).
- 삭제: 이 카드는 체크포인트 · 캐시를 만들지 않습니다(scratch의 v1 점검 파일만).
