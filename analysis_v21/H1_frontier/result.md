# v21-H1 결과: 공개 프런티어 검증 · zangty OOF 멤버 · 0.74 위 조사

- 2026-12-12 18:45 ~ 19:10 KST. T1 v21-H1 (task task_d7492a321d8e, dispatch ctx_b62a382a3311). design `ccb08ca`(결과 전 커밋).
- 자원: 서버 CPU 약 0.4h(조회 · 작은 스크립트), GPU 0, 제출 0. 받은 것의 합은 약 2.1 MB입니다(zangty npz 2개 826 KB, LB CSV 650 KB, 노트북 · 메타 0.9 MB, README 3개). 받은 노트북은 실행하지 않았습니다.
- 비교 기준 줄: v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734).

## 판정 제안 요약

| 항목 | 결과 | 판정(design 문턱) |
|---|---|---|
| (a) IceFire v4 best LB | 정확한 값은 **확인하지 못했습니다**. 공개 Code 점수순 목록에서 1위라서 ≥ 0.734입니다. 다른 사람 인용은 0.735입니다 | **문턱 0.736 미확인 → 사본 안 만듦**. "같은 계열(areebbb 0.734 + 무게 두 개)"로 닫습니다 |
| (b) zangty q8v5 · q14v5 | A 멤버 어댑터(`dhruvtibarewal/nlm-l24-adapters-v5`)의 **B0 분할 정직 OOF**입니다. 2,699행, 라벨은 A 순서입니다. 다만 판독 코드가 A와 조금 달라 v20-H7 · kaushik 자료보다 약간 낮습니다 | 4조건 **충족**. 그러나 **새로 주는 정보는 없습니다**(v20-H7에 같은 분할의 A 코드 일치 OOF가 이미 있음). 카드 초안은 적었지만 우선순위는 낮습니다 |
| (c) 0.74 위 | 0.740 이상 96팀(+1), 0.760 이상 53팀(0). 그 팀원 158명이 12-10 뒤 올린 NTL 공개 노트북 · 데이터셋은 **0건**입니다 | **닫음: "0.74 위 길은 공개에 없음"**. 12-10 전 단서 하나(shookiyama GLM-5.3 Q8급 GGUF)는 아래에 적었습니다 |

---

## (a) IceFire v4 검증 (R64)

### best LB 확인

| 경로 | 결과 |
|---|---|
| Kaggle API `kernels list` · `get_kernel` | 점수 칸이 없습니다(ref · title · votes · lastRunTime만 줌) |
| web-fetch(커널 페이지 · `?scriptVersionId=` · Code 목록) | Kaggle 페이지가 JS로 그려집니다. 그래서 제목만 받았고 점수 칸은 없었습니다 |
| `kernels list --competition name-that-llm --sort-by scoreDescending` | **1위 = `romanrozen/icefire-v4-ember-glm-0-55-class-lm-0-6`**. 그 아래는 evgendvorkin EDA, lightningv08 0.734(V46 계열), areebbb 0.734, … 순서입니다. 그래서 IceFire ember의 best public은 **0.734 이상**입니다. 값은 목록에 나오지 않습니다 |
| 노트북 안 주장 | 머리 셀에는 점수 주장이 없습니다. 실린 내용은 계보 그림(0.724 → 0.734)과 "같은 바이트에서도 ±0.002 움직임"입니다. 장부 `ops_pub_seen.json`에는 claim 0.734(v1)로 적혀 있습니다 |
| 남의 인용 | dennis6886 v18과 mzishran v19의 첫 셀이 0.735를 주장합니다(`ops_pub_seen.json`). 웹 검증은 못 했습니다 |
| `icefire-v4-gpt-sibling-reader-0-6`(381472358) | **지금은 조회할 수 없습니다.** API `GetKernel`은 403, 웹은 404, `kernels pull`은 실패합니다. 비공개로 바뀌었거나 지워진 것으로 봅니다(추정). romanrozen 공개 목록에도 없습니다 |

- 출력 목록 URL에 적힌 판 토큰이 `kf/381471032`입니다. 따라서 받은 출력은 브리프의 scriptVersionId와 같은 판입니다. API 기준 `currentVersionNumber` = 1입니다.
- **판정: 확인된 best LB ≥ 0.736은 성립하지 않습니다**(값 미확인, 정황상 0.734 ~ 0.735). design대로 **사본은 만들지 않습니다**. 무게만 바꾼 판이라 R69로도 쓰지 않습니다.

### 셀 · 입력 diff (`diff_icefire.py` → `logs/diff_icefire.log`, 자세한 diff는 `logs/icefire_vs_V46.diff`)

IceFire v4 ember는 lightningv08 V46이 아니라 **areebbb "Every Model Leaves a Fingerprint"(0.734, The Model Lineup V64와 같은 바이트)** 위에 무게 두 개를 바꾼 판입니다. 모듈(`%%writefile`)로 보면 V46과 거의 같습니다.

| 모듈 | IceFire vs V46 | IceFire vs V51 |
|---|---|---|
| infer.py · gauss.py · pngy_residual.py · native_q8.py · gsq_* · adapter.py · atlas_infer.py · prefix_decisions.py · qwen_groups.py · pipe.py · ntl660_readout.py · delta_turing.py | **바이트 같음** | infer.py 165줄, native_q8 · pipe 6줄, gsq_stage 7줄 다름. atlas · comp_stack은 V51에 없음 |
| comp_stack.py | 4줄: 정렬 키의 GLM 거울 이름만 다름(jamesliebel ↔ tbn12321 mirror2) | V51에 없음 |
| clm_member.py | 11줄: 어댑터 sha256 assert를 더함, 288 토큰 잘라 읽기만 씀(V46의 "전체 글 head + p_full"이 빠짐) | 17줄 |
| prefix_variant_stage.py | 3줄: 기록용 칸(queue_policy, coverage)만 다름 | 54줄 |
| gpt_writing_style.py | **IceFire에 없음**(V46의 GPT 문체 LM 단계 `style_decisions` · STYLE_FILE 4,088,221 B가 없음) | V51에도 있음, IceFire에 없음 |
| V51 전용 `/kaggle/temp/v1/*`(V1 단계) | — | IceFire에 없음 |
| 그 밖 코드 셀 | 451줄 다름: 프리셋 셀 · 그림 셀 · 장착 점검(47 sources, GLM 6 + 19)을 더함, 문체 단계 빠짐 | 722줄 |

**바뀐 손잡이(프리셋 `ember`)**

| 손잡이 | V46 · V51 · areebbb 0.734 | IceFire ember |
|---|---|---|
| GLM 3-way 몫 `--hybrid-alpha`(큐 머리 → 꼬리 ramp +0.10) | 0.50 → 0.60 | **0.55 → 0.65** |
| `--max-cover` | 0.40 | 0.40(같음) |
| class LM 무게 `CLM_W` | 0.5 | **0.6** |
| CLM 25 % 변경 상한 · 가드 | 같음 | 같음 + `CLM_MIN_LEFT_S` 20분 · 커밋 smoke |

**입력 diff(메타)**

| 칸 | IceFire vs V46 / V51 |
|---|---|
| dataset_sources(28 = 28) | GLM 조각 3개만 다름: `jinghengwu/ntl-glm53-iq3xxs-segs-a` · `-b` · `ntl-flash-iq3xxs-segs`(IceFire) ↔ `tbn12321/*-mirror2`(V46 · V51). 노트북 글에 따르면 이름 · 바이트 크기 25개가 같습니다. Open Pool은 둘 다 `crtproduction/name-that-llm-open-pool`이고 판을 고정하지 않았습니다 |
| kernel_sources(10) · model_sources(9) | 같음 |
| docker_image | IceFire `sha256:de153e6d…`(고정), V46 `sha256:2757e0c7…` |

- 확인: `tbn12321` mirror2 세 데이터셋은 지금도 공개로 조회됩니다(12-12 19:0x, 11-25 판). 우리 Av734p20 · Av734b 입력에는 영향이 없습니다.
- **한 줄: IceFire v4 = areebbb 0.734(V46과 같은 모듈 · 입력에서 GPT 문체 LM만 없음) + GLM 몫 +0.05 · CLM_W +0.1인 "같은 계열"입니다.** 저자도 차이가 같은 바이트의 잡음 폭(±0.002) 안이라고 적었습니다.

## (b) zangty `ntl-oof-members-q8v5` · `q14v5`

| 항목 | 값 |
|---|---|
| 커널 | `zangty/ntl-oof-members-q8v5`(id 151397391) · `q14v5`(151397365). 공개, 둘 다 판 1, 12-11 21:10Z 실행, 셀 1개. 두 노트북은 `MEMBERS` 한 줄만 다름 |
| 올린 이 · 라이선스 | zangty, Kaggle 노트북(라이선스 칸 표기 없음, 공개 노트북 기본 Apache 2.0 추정) |
| 입력 | A와 같은 dataset_sources 27개(classlm 빠짐). 실제로 읽는 것은 대회 `train.csv`, `dhruvtibarewal/nlm-l24-adapters-v5`의 `{q8v5,q14v5}_f{k}`(k = 0..4), `qwen-lm/qwen-3` 8b-base · 14b-base |
| 출력 | `oof_members.npz` 하나(q8v5 413,300 B, q14v5 413,302 B, `out/v21/H1/zangty/<m>/`). 키는 `labels, prompt_id, fold, ids, y, <member>`이고, `<member>`는 (2699, 18) float32 **확률**(softmax)입니다 |
| 행 수 | **2,699**(공식 train 전체, id 2,699개 유일) |
| fold | 프롬프트 → fold 표를 코드에 박아 둠("ntl-fold-sig가 증명한 분할"). 행 수는 540 / 539 / 540 / 540 / 540입니다. **v20-H7 B0 분할(`out/v20/H7/judge/fold_B0.csv`)과 2,699/2,699(1.000) 같습니다.** 공식 fold는 아닙니다 |
| 정직성 | 행마다 그 행의 fold k를 뺀 어댑터 `_f{k}`가 읽습니다(v20-H7: `_fk`가 뺀 행 = B0 fold k, 순도 150/150) |
| 라벨 순서 | **A 순서(알파벳: claude-fable-5 … qwen3.8-max)이고 ntl_eval 순서(gpt-5.5 …)와 다릅니다.** 문자열로 바꾸면 y가 oof_v4 y와 1.000 같습니다 |
| 로그 점수(저자) | q8v5 OOF macro-recall 0.5994, q14v5 0.6313. 커널 GPU 시간은 각각 329 s · 536 s입니다 |

**우리 자료와 견줌**(`check_zangty.py` → `logs/check_zangty.json`; 같은 id, 열은 ntl_eval 순서로 바꿈)

| 멤버 | 우리 쪽 비교 대상 | argmax 일치 | 확률 평균 차 | 확률 최대 차 | log p 상관 | zangty BA | 우리 BA |
|---|---|---|---|---|---|---|---|
| q8v5 | v20-H7 A 코드 일치 OOF(`out/v20/H7/judge/q8v5_oof_B0.npz`) | 0.8740 | 0.0114 | 0.6406 | 0.9532 | 0.5994 | 0.6142 |
| q14v5 | kaushik 공개 dump → H7 B0(`out/v20/H7/kaushik_ref/judge_q14v5/`) | 0.9681 | 0.0036 | 0.2125 | 0.9953 | 0.6313 | 0.6346 |

- 차이의 원인은 판독 코드입니다(코드를 읽어 확인). A(`infer.py` l24, V46 셀 26 스펙)는 **q8v5 keep 24**이고 평균 풀링에서 **첫 토큰을 뺍니다**(`mask[:, 0] = 0`). zangty는 `KEEP q8v5 = 25`이고 첫 토큰을 넣습니다. q14v5는 keep 27로 같고 첫 토큰만 다릅니다. 그래서 q8v5가 더 벌어집니다.
- **판정: design 4조건(같은 어댑터 · 정직 fold · 2,699행 id 맞춤 · 라벨 순서 앎)은 모두 충족 → "A 멤버의 정직 OOF"가 맞습니다.** 다만 A 판독과 똑같지는 않습니다(q8v5 argmax 일치 0.874). **우리에게는 이미 A 코드와 일치하는 B0 OOF 세 칸이 있습니다**(v20-H7: q8v5는 우리 커널, ll8v5 · q14v5는 kaushik dump이고 우리 코드와 lp 상관 1.00000). 그래서 zangty 출력이 새로 주는 재료는 없고, 교차 확인용으로만 씁니다.

### 카드 초안: "A 스택 근사 OOF 재구성 v2" (우선순위 낮음, S1 판단)

- **목적**: H20처럼 "A 위 단계" 카드의 P0 기준을 mean3(L24 세 칸 log-softmax 평균)보다 A에 가깝게 만듭니다.
- **입력**: L24 세 칸 B0 정직 OOF(위 v20-H7 경로, 열 ntl_eval 순서). A 스펙의 무게 `w` q14v5 3 · q8v5 2 · ll8v5 1과 gauss 몫(q14v5 0.70, q8v5 0.44), twin 0.35도 넣습니다. gauss · twin은 train 프롬프트 묶음으로 재현해야 합니다(`gauss.py` 바이트 그대로, CPU).
- **못 넣는 칸**: GSQ-27B(2,699행을 모두 학습해 in-sample), GLM-5.3 우도 단계(OOF 없음, 서버에서 못 돌림), native Q8(공개 OOF 없음), class LM(sanpier OOF 없음), 프롬프트 묶음 정확 결합(test 묶음 복원 꼴). 그래서 "근사"로 남습니다.
- **서버 CPU**: 무게만 바꾼 판은 5초 안입니다. gauss 재현은 L24 은닉 특징이 필요해서 지금 자료(확률만)로는 **불가**합니다. 특징을 뽑으려면 Kaggle GPU 약 0.3h가 필요합니다(H7 탐침 규모, 추정).
- **참고 숫자**(`card_b_ref.py` → `logs/card_b_ref.json`, plain argmax 18-way macro recall, Sinkhorn 없음): mean3 **0.6402**(H20 값 재현), B0 fold 0 0.6426. A 무게 3/2/1은 **0.6428**, fold 0 0.6407입니다. 차이 +0.0026은 잡음 안입니다.
- **판정에 쓰는 법**: H20류 P0의 기준 칸을 mean3 → w321로 바꾸고 Δ를 다시 셉니다. 결과 전에 design에 고정해야 합니다(R55). **기대 이득이 작아서**(두 기준의 BA 차 0.003) 지금 짓지 않는 것을 제안합니다.

## (c) 0.74 위 조사 (R66)

리더보드 CSV(`competitions leaderboard --download`, 파일 시각 2026-12-12 09:48:16 UTC, 9,168팀, `out/v21/H1/lb/`):

| 점수 | H6(12-10 22시) | 26회(12-12 07:17 UTC) | 지금(09:48 UTC) |
|---|---|---|---|
| ≥ 0.800 | — | 16 | 16 |
| ≥ 0.760 | 50 | 53 | **53** |
| ≥ 0.740 | 88 | 95 | **96** |
| ≥ 0.736 | — | — | 125 |
| ≥ 0.735 | — | 133 | 135 |
| ≥ 0.734 | — | — | 288 |
| ≥ 0.731 | — | 371 | 444 |

- 0.733은 105팀, 0.734는 153팀입니다. 0.735 · 0.736 · 0.737 · 0.738 · 0.739는 10 · 12 · 4 · 6 · 7팀입니다.
- 우리 팀 Blkbeansoymilk는 **279위, 0.734**입니다(마지막 제출 12-12 02:03 UTC).
- 0.740 이상 96팀 중 77팀이 12-10 뒤에 제출했고, 22팀은 12-12 뒤에 제출했습니다. 위쪽 무리는 계속 내고 있지만, 0.74 · 0.76 선의 팀 수는 거의 그대로입니다.

**팀원 공개물 조사**(`scan_top_users.py` → `out/v21/H1/top_users_scan.json`): 0.740 이상 팀원 158명의 공개 커널 1,179개와 데이터셋 565개를 봤습니다. 오류는 0건입니다. 첫 시도가 429를 맞아서, 2초 간격으로 다시 돌렸습니다.
- **12-10 00:00 UTC 뒤**: 커널 3개(QCC 물리, GM 통계, 비트코인)와 데이터셋 1개(금융 뉴스)뿐이고, **NTL 관련은 0건**입니다.
- 토론 글은 Kaggle API에 없고, 웹 페이지가 JS로 그려져서 web-fetch가 본문을 받지 못했습니다. 따라서 이번 조사에 토론 글은 **빠져 있습니다**.
- **판정(design 닫는 조건): 12-10 뒤 ≥ 0.740 주장이나 A에 없는 새 reader 가중치가 0건 → "0.74 위 길은 공개에 없음"으로 닫습니다.**

**12-10 전 단서(우리 기록에 없던 것, 참고)**

| slug | 올린 이(팀 · 점수) | 무엇 | 라이선스 | 판 |
|---|---|---|---|---|
| `shookiyama/ntl-w-g8-a` · `-b` · `-c` · `-d` | shookiyama (Team Aillis, **0.801**, 15위) | README: "GGUF weights (Z.AI, GLM-5.3 License)". 17조각 × 약 49 GB(≈ 0.8 TB). GLM-5.3의 고정밀 양자화(Q8급, 추정; 우리 A는 IQ3_XXS 약 0.4 TB)입니다 | other(GLM-5.3 License) | 12-07 |
| `shookiyama/ntl-w-f8-a` · `-b` · `-c` | 같음 | "GGUF weights (Z.AI, MIT)". 8조각 ≈ 0.34 TB. GLM-5.3-Flash 고정밀판(추정) | other(MIT) | 12-05 |
| `shookiyama/ntl-t4f-p1` · `p2` · `p3` | 같음 | GLM-5.3 층 조각(L00-03, L77-78 …, `nl 78`). T4에서 층을 나눠 싣는 꼴(추정) | other(GLM-5.3 License) | 12-07 |
| `xerneas/ntl-kimik3-iq2xxs-slices-1..4` | xerneas (0.744) | Kimi K3 UD-IQ2_XXS 조각 사본(v19-H4 Kimi 카드에서 본 계열) | — | 11-30 |
| `tarunnn123/ntl-run6a-*` | tarunnn123 (Shilbii 0.749) | Qwen3.8-27B reader(GSQ 계열, 이미 앎) | — | 12-02 ~ 06 |

- 읽기(추정): 0.80 무리 중 한 팀이 **GLM-5.3 · Flash 실제 가중치를 고정밀로** 올렸습니다. "작가 모델 자신의 우도" 칸을 정밀도와 덮개를 키워 쓰는 것으로 보입니다. 우리 A의 GLM 단계는 IQ3_XXS이고 덮개 40 %(실제 약 22 %)입니다. 이 단서는 12-10 전 것이라 위 닫는 조건에는 들지 않습니다. 다만 다음 가설 후보로는 적어 둡니다: "GLM 우도 단계를 Q8급 조각으로 바꾸기". 시간 장부상 T4×2 9시간 안에서 0.8 TB를 읽는 것은 어려워 보입니다(추정). 판단은 S1에 맡깁니다.

## 외부 자료 표

| slug | 올린 이 | 라이선스 | 판 | 쓴 곳 |
|---|---|---|---|---|
| `romanrozen/icefire-v4-ember-glm-0-55-class-lm-0-6` (코드 · 메타) | romanrozen (Roman Rozen) | Kaggle 노트북(공개 기본, 표기 못 봄) | API currentVersionNumber 1, 출력 kf/381471032, 받음 2026-12-12T09:45Z | (a) diff, `src_icefire-v4-…/` |
| `romanrozen/icefire-v4-gpt-sibling-reader-0-6` | romanrozen | — | 403/404(받지 못함) | (a) |
| `zangty/ntl-oof-members-q8v5` · `q14v5` (코드 · 출력 npz) | zangty | Kaggle 노트북(표기 못 봄) | 판 1, 12-11 21:10Z 실행 | (b), `src_ntl-oof-members-*/`, `out/v21/H1/zangty/` |
| `shookiyama/ntl-w-*` · `ntl-t4f-*` (README · manifest만) | shookiyama | other(GLM-5.3 License / MIT) | 12-05 · 12-07 | (c) |
| 대회 Public LB CSV | Kaggle | 대회 규칙 | 2026-12-12T09:48:16Z | (c) |

- 가중치는 받지 않았습니다. 받은 노트북도 실행하지 않았습니다. train 글을 밖으로 보내지 않았고, 키도 출력하지 않았습니다.

## 남은 일

- (a) 정확한 IceFire 점수가 필요하면, 사람이 브라우저로 커널 페이지의 Version 패널을 확인해야 합니다(서버 쪽 웹 · API로는 못 봄). 0.736 이상으로 보이면 이 카드를 다시 엽니다.
- (b) 카드 초안은 S1이 판단합니다(기본값: 짓지 않음).

삭제함: 없음. 이 가설은 체크포인트 · 캐시를 만들지 않았습니다. 빈 폴더 `src_icefire-v4-gpt-sibling-reader-0-6/`(받기 실패, 4 KB)만 지웠습니다. 남긴 것: `out/v21/H1/`(LB CSV 0.9 MB, zangty npz 0.8 MB, 조사 JSON 0.3 MB, README 32 KB).

판정 입력: (a) IceFire ember best LB 미확인(점수순 1위 ≥ 0.734, 인용 0.735) < 문턱 0.736 확인 안 됨 → 사본 없음, "같은 계열(areebbb 0.734 + GLM 몫 0.55 · CLM_W 0.6, GPT 문체 LM 없음)"; sibling-reader 판은 403/404. (b) zangty = A L24 어댑터 v5의 B0 정직 OOF(2,699행, fold = B0 1.000, A 라벨 순서, 확률) — 4조건 충족, 다만 판독이 A와 다름(q8v5 keep 25 · 첫 토큰 포함; argmax 일치 0.874 / 0.968). v20-H7 A 코드 일치 OOF가 이미 있어 새 재료 아님, 카드 초안 있음(w321 BA 0.6428 vs mean3 0.6402, 잡음 안 → 짓지 않음 제안). (c) ≥ 0.740 96팀(+1) · ≥ 0.760 53팀(0), 팀원 158명의 12-10 뒤 NTL 공개물 0건 → "0.74 위 길은 공개에 없음" 닫음; 12-10 전 단서 shookiyama(0.801) GLM-5.3 고정밀 GGUF 공개.
