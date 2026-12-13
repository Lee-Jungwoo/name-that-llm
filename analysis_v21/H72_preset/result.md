# v21-H72 결과: 0.735 공개 프리셋 판 — 패치 스크립트 · Av734tppre 빌드 (12-13 16:3x ~ 17:0x KST)

- T1 task_09f155234282, dispatch ctx_0e226d33c88a. design `a87b108`(결과 전). 자원: 서버 CPU 약 2분(nice 10), GPU 0, 제출 0, push 0.
- **R84**: (a) E × p ≈ +0.001 × 0.6 = +0.0006. (b) 검정력 0.63(σ 0.0008) ~ 0.45(σ 0.0011). R85 순위용 칸이며, 기준 교체 · 최종 선택의 근거가 아닙니다.

## 1. 상수 표 (design 1장 그대로, diff 다시 읽음)
| 판 | 바뀐 상수(V46 대비) | 출처 · 판 | 라이선스 |
|---|---|---|---|
| areebbb V66(V46 계보; proamari · leoprovorov 사본이 바이트 같음) | `--hybrid-alpha` 0.50 → **0.55**, `CLM_W` 0.5 → **0.6**, `STYLE_SCALE = 0.5`(새 줄)와 `style_decisions` 인자 CLM_W → STYLE_SCALE(문체 몫 0.5 그대로) | 사본 sha `a71edd4d…`(proamari, lrt 12-12 23:07Z) · `4fc72943…`(leoprovorov, ops v44). V66은 직접 받지 않음(지금 V71 `95797453…`은 다른 계보) | Apache 2.0(본문) |
| IceFire v4 Ember(romanrozen v1) · prvsiyan v48 · banany338 | 상수는 같음(alpha 0.55, clm_w 0.6). 다만 **모듈이 다름**: 문체 모듈 · 전체 글 머리 없음, CLM 셀 새로 씀 | prvsiyan `ce8cde22…` | Apache 2.0(prvsiyan credit 표) |

- 상수는 둘뿐인지 확인했습니다. V46 계보에서는 상수 2개에 문체 몫을 묶는 줄 1개가 더해집니다. 그 밖의 모듈 19개와 입력은 바이트가 같습니다(EDA 셀은 재채점 때 건너뜀).
- 공개 LB 실측(areebbb 그림 13):
  - 0.5 / 0.50: 0.733, 0.733, 0.734
  - 0.6 / 0.55: 0.735, 0.733, 0.735(IceFire)
  - 0.7: 0.733

## 2. 패치 스크립트 (`make_h72.py`, R86 바탕 무관)
- `logs/check_all_h72.log`: check-only로 A 사본 일곱에 돌렸습니다. Av734tp · Av734q38 · Av734tpkim · Av734q38kim · Av734notwin · Av734noinj1notwin · Av734noinj1이고, 각 20 점검씩 **140 PASS / 0 FAIL**, EXIT 0, 15.6 s가 걸렸습니다.
  - 바탕마다 세 줄이 한 번씩 나오고, 바뀐 셀은 두 개, 바뀐 줄은 3 → 4입니다.
  - 주석을 뺀 코드 차이는 `'0.50'→'0.55'`, `0.5→0.6`, `CLM_W→STYLE_SCALE`과 새 줄 `STYLE_SCALE = 0.5`뿐입니다.
  - 파일 바이트 diff는 JSON 2줄(셀 source 문자열 2개)이고, 그 안에서는 3 → 4 줄입니다.
  - 출처 대조: 옛 줄은 V46에 있고, 새 줄 코드는 proamari · leoprovorov 사본과 같습니다(4/4).
  - R80 CPU:
    - 코드 셀 38개 compile이 바탕과 같습니다.
    - 상수 exec 결과는 CLM_W 0.6, STYLE_SCALE 0.5입니다.
    - 노트북 안 prefix_variant_stage.py argparse에 실제 `_cmd`를 넣으면 차이는 `{'hybrid_alpha': (0.5, 0.55)}`뿐입니다.
    - compute_hybrid_delta 식이 맞고, ramp 최대 0.65입니다.
    - STYLE_SCALE은 6줄에 정의되고 254줄에서 한 번 쓰입니다.
- `logs/make_h72.log`: **Av734tppre 빌드 23 PASS / 0 FAIL**, EXIT 0, expq.validate 0.

## 3. 산출
- 커널 `analysis_v21/H72_preset/kernel_av734tppre/`(`blkbeansoymilk/ntl-v21-h72-av734tppre`)는 아직 push하지 않았습니다.
  - ipynb sha256은 `a327caf7772267b9effa786a95a79095b8c08374b9f35954e2456aa162f44a72`이고, 바탕은 Av734tp `1a7a4139…`(H15 LB 0.734)입니다.
  - 메타는 id · title · code_file만 다르고, dataset · model · kernel 출처는 바탕과 같습니다. 새 외부 입력은 0입니다.
- FAST_COMMIT 요청서는 `req/av734tppre.json`입니다(T4×2, done "rows: [245586] (v20 = 245,586)", fail "H3 FAIL", 4h).
  - **1 GPU는 안 됩니다**: GSQ 셀에 `get_device_capability(0) >= (7, 5)` assert가 있어 P100에서 멈추고, 재채점은 커밋 가속기로 돕니다.
  - 커밋 짧은 경로는 V1 · CLM 셀을 건너뜁니다. 그래서 바뀐 두 단계의 증거는 R80 CPU 점검입니다.
- 제출 요청서는 `req/submit_av734tppre.json`입니다(S1, s1_decision, 커널 v1).
- push와 제출은 S1이 합니다. 결정 나무의 '07:30 KST까지 LB 안 옴' 줄, '둘 다 ≤ 0.734' 줄, 또는 12-14 칸입니다. 다른 바탕(q38 · tpkim · q38kim · notwin)의 '+ 프리셋' 판은 `make_h72.py --base <dir> --name <이름>` 한 줄로 만듭니다.

## 판정 제안
- 빌드 완료(판정 입력 = LB 한 번, 결과 전 읽는 법은 design 4장: ≥ 0.736 순위용 남김 · 0.734 ~ 0.735 무승부 · ≤ 0.733 프리셋 길 닫음).
- 삭제함: 없음(체크포인트 · 캐시를 만들지 않음; argparse 점검 파일은 임시 폴더라 자동으로 지워짐).
