# v20-H6 목록: 12-08 06시 뒤 공개 노트북·토론·리더보드 (12-10 21:5x ~ 22:4x KST 조회)

작성: T1 "조사 v20-H6". 조회만 했습니다. 가중치·데이터 파일 본체는 받지 않았습니다(받은 것: 노트북 코드+메타데이터 108개 31 MB, 학습 커널 로그 2개 50 KB, 데이터셋 메타데이터·파일 목록 5개). 개인 정보는 아무 요청에도 넣지 않았습니다. 웹 쪽은 로그인 없는 익명 세션으로 Kaggle 공개 페이지가 쓰는 API(`ListKernels`·`ListKernelVersions`·`GetTopicListByForumId`·`GetForumTopicById`)를 읽었습니다.
원자료 `out/v20/H6/`(커밋 안 함): `list_date.csv`·`list_vote.csv`(CLI 목록), `pull/`(108판), `scan.json`, `web_best.json`(공개 커널 486개 best LB), `web_versions.json`(108개 판 목록·실행 시간), `lb_scores.json`(리더보드 점수 3,200개, 팀 이름 없음), `disc/`(토론 15개), `dsmeta/`, `meta_dl/`(로그 2개). 도구 `scan_notebooks.py`, `web_versions.py`, `make_table.py`.

## 0. 한 줄 결론

- **검증된 ≥ 0.731 공개 노트북: 0개.** Kaggle이 보여 주는 공개 커널 best LB는 486개 중 최고가 **0.730**(35개)입니다. 제목·첫 셀의 "0.731+"·"0734"·"0.731exp"는 모두 그 커널의 best LB가 0.723 ~ 0.730이라 **근거 없음**입니다.
- 12-08 06시 뒤 새 판·새 실행 108개 가운데 0.730 줄기 위 바뀐 것은 거의 다 **결정·머리 층 한 값 바꾸기**(형제 문턱, Sinkhorn, PB-115 C·alpha, GLM 덮개, 따옴표 마스크, 동률 깨기)입니다. 작성자가 밝힌 A/B도 ±0.001 안입니다(같은 코드 다시 돌림 흔들림 약 0.003, 작성자 보고 최대 0.009).
- 리더보드 0.731 이상 팀은 **158팀**(12-08 06시 전에 최고점을 낸 팀만 세면 39팀 → 그때 최소 39팀). 상위는 0.835·0.834·0.822. 0.730 = 745팀, 0.729 = 567팀(우리 Av20c 자리). 0.731 위 팀들은 노트북을 공개하지 않습니다.

## 1. 새 노트북 목록 (108개)

- 기준: `kaggle kernels list --competition name-that-llm --sort-by dateRun`에서 lastRunTime ≥ 12-07 21:00 UTC(= 12-08 06:00 KST). 104개는 그 뒤 새 판이 있고(81개는 첫 판부터 그 뒤), 4개는 다시 채점만 됨.
- 라이선스: Kaggle 공개 노트북은 모두 Apache 2.0입니다(입력 데이터셋 라이선스는 v18-H6 부록과 같음, 새 입력은 2장).
- **"근거" 칸은 Kaggle 커널 best LB**(그 커널에 연결된 제출 중 최고, 판 단위 아님 — ye070301 W13 본문도 같은 주의). 제목·첫 셀 숫자는 "주장"칸에만 둡니다. 작성자 로그(`kernels output`)에는 LB가 찍히지 않아 근거로 쓸 수 없습니다.
- "커밋 실행 최대(h)"는 12-08 뒤 판의 커밋 실행 시간(`run_time_seconds`)입니다. 0.730 줄기의 커밋 실행은 test 3행이라 0.0 ~ 0.2h이고, **채점 실행(시험 약 4,000행) 시간은 공개 API가 주지 않습니다**. 우리 Av20c 채점 ≤ 7시간 31분(H39 실측)을 기준으로 봅니다.

전체 표: [sources_table.md](sources_table.md) (108행, best LB 큰 순). 그중 0.730 줄기와 눈여겨볼 것:

| 노트북 | 최신 판 | best LB(근거) | 주장 | 바뀐 것(0.730 줄기 대비) | 입력 | GPU 시간 |
|---|---|---|---|---|---|---|
| `aikhmelnytskyy/0-730-glm-queue-ramp-tiebreak-cl6-cl5` | v15 | **0.730** | 토론: 같은 스택 대조 0.729 → 0.730 | V8 + 작은 판독기 cl6·cl5 형제 동률 깨기(아래 2장) | 49 | 스택 + 배경 40분(두 GPU) |
| `flexonafft/ntl-when-the-ensemble-disagrees` | v33 | 0.730 | — | Exp 89: GLM 우도 조정을 우도 머리 확신도로 0.85~1.15배 | 46 | 스택과 같음 |
| `dennis6886/name-that-llm-glm-review-and-sibling-odds` | v14 | 0.730 | "earlier run 0.730" | V22 ±2.5 + 형제 margin GLM 지지 1.00 / 아님 0.65 | 46 | 같음 |
| `ozertuu/0-730-residual-sibling-gating-pb115-hybrid` | v117 | 0.730 | "0.731+" | PB-115 C 0.020·LGB5·alpha 0.50→0.62·Sinkhorn 0.35 | 46 | 같음(native 가드 +9분) |
| `ramprasadatluri/name-that-llm-multi-backbone-hybrid-ensemble` | v4 | 0.730 | "0.731+ Target" | native-first + 스타일 LGBM + 이웃 충돌 | 47 | 같음 |
| `dhananjayk2609/…-style-fingerprints-llm-ensemble` | v35 | 0.730 | — | 공개 스택 그대로(v27 = V22 0.728, v32 = frogness) | 46 | 같음 |
| `leoprovorov/better-call-pool-0-730-pinned` | v23 | 없음(제출 연결 없음) | V22 0.730 | V22 + **Open Pool 판 20 고정**(우리 Av20c와 같은 생각) | 46 | 같음 |
| `frogness/ntl-731-upgrade-fork` (+ zhurunda k27, darkspaceqyf, souvikdbiswas sota-cv 사본) | v3 | 0.723 | "0.731+" | Guarded Bagged PB-115 + tanh/4 + 5-ban 따옴표 마스크 | 46 | 같음 |
| `ghazarosbarseghyan91/ntl-0730-queue-ramp` | v16 | 0.729 | — | 연구: kozykappa "0.731exp" 바이트 사본 = **0.729**, amanatar "0.731" 사본 = 0.723, kouxiang "0.731" 사본 = 0.721 | 46 | 같음 |
| `ye070301/…-w14-v16-glm-coverage-60` | v17 | 0.729 | — | V1 GLM 덮개 상한 55% → 60% | 46 | V1 몫 늘어남 |
| `ye070301/…-w13-pb115-lineup-v7` | v23 | 0.729 | 홀드아웃 +30/+60 정답(±102 안) | 프롬프트 묶음 안 헝가리안 유일 라벨 배정 | 46 | 같음 |
| `yiyanghhh/ntl-0-730-v26-guarded` | v3 | 0.724 | 0.730 | lightningv08 최신판(V22 + GPT 형제 보정) 사본 | 46 | 같음 |
| `xiaohuab/ntl-0734x-compw0` | v1 | 0.728 | 제목 "0734x" | 둘째 따옴표 마스크 | 46 | 같음 |
| `elvisgem/ntl-0731-repro` | v1 | 0.728 | 제목 "0731" | 형제 odds 문턱 0.8 → 0.6 | 46 | 같음 |
| `kouxiang/ntl-r51-flexonafft-oof-calib-fork` | v1 | 0.723 | — | 공개 L24 OOF로 맞춘 LR 보정 40% | 47 | 같음 |
| `navigator63/ntl-repro730-pack` | v1 | 0.725 | — | 0.730 + V1 `--pack`(우리 A′ 0.725와 같은 값) | 46 | 같음 |
| `navigator63/ntl-qwen38-27b-reader-evidence` · `-fold0-oof` | v1 | 0.648 | fold0 정직 BA 0.711 | 공개 27B Run 6A-closest 하나(우리 D″·K2 바탕, 새것 아님) | 7 | 약 1h/4,000행(작성자) |
| `arbaazk/name-that-llm-qwen3-embed-8b-trainer` | v1 | — | — | Qwen3-Embedding-8B 2단 QLoRA: **plain OOF 0.5246**, k18 결합 0.6290(로그) | 8 | 7.18h |
| `arbaazk/name-that-llm-q14-two-stage-qlora-v2` | v1 | — | — | Qwen3-14B-Base 2단 NF4 QLoRA 이어 학습: **plain OOF 0.5601**, k18 결합 0.6602(로그) | 9 | 10.58h(+ 앞 세션) |
| `ozertuu/llm-dual-embedding-lora-qwen3-8-27b-gsq` | v77 | 0.684 | 0.684 | 옛 0.684 계열 다시 실행 | 33 | 3.02h |
| 0.724 격자(zangty·jessiemccree `ntl724a-*` 21개) | v1~2 | 0.716 ~ 0.729 | 0.724 | 0.724 판에서 한 값씩(nshare 0.25/0.55, sink 0.35, svc4, gauss, pbramp3, pb5seed, pbc020, reh300, sibgate2, poolbank) | 46~48 | 채점 1.3~1.6h(커밋) |
| huanansu `ntl-sink28/32/35·mix20·xspaced·dennis·oz` | v1 | 0.721 ~ 0.729 | 0.730 | V8 Sinkhorn·입력 대조 변형 | 46 | 같음 |

- 0.730 줄기 아닌 나머지(약 40개): 자체 Qwen3 LoRA 연구(andreshzapke, best 0.43), CPU 게이트(hansleestahl 0.35), 27B 학습 전용(qiuzilang·huang70 `67canteen`, 6.1~6.5h, LB 없음), TPU 학습(aikhmelnytskyy cl5·cl6), CPU 탐침(navigator63 풀 v19 vs v20, ystsuji Kimi) — 표 참고.
- **공개 다시 학습의 수준(R51 참고)**: arbaazk가 A의 native·q14 칸과 같은 베이스로 다시 학습한 판은 plain OOF 0.5246(native 공개 plain 0.6516보다 −0.127)·0.5601(공개 q14v5 정직 OOF 0.635보다 −0.075)입니다. 단계 1을 벽시계 상한에서 끊었습니다(670/2938, 707/2368 스텝). 우리 v20-H2 warm-start(공개 가중치에서 이어 학습)가 맞는 길이라는 근거입니다(추정).

## 2. 검증된 점수 ≥ 0.731 카드

**0장.** 486개 공개 커널(점수순·날짜순·투표순 각 200개 합집합)의 best LB 최고 = 0.730입니다.

제목·첫 셀만 0.73x인 것(근거 없음, 한 줄씩):

| 노트북 | 주장 | 근거 |
|---|---|---|
| ozertuu v114~117 및 사본 7개(souvikdbiswas byod·gated·probe-t3, huanansu oz, masumhuq, bigbag1983 forkc) | 첫 셀 "0.731+" | 근거 없음: 원본 best 0.730, 사본은 0.722 또는 제출 연결 없음 |
| frogness 0.731+ 및 사본(zhurunda k27, darkspaceqyf, souvikdbiswas sota-cv) | "0.731+", "sultent/k3rn3l 0.731" 인용 | 근거 없음: best 0.723 |
| ramprasadatluri v4 | "0.731+ Target" | 근거 없음(목표치): best 0.730 |
| xiaohuab `ntl-0734x-compw0` | 제목 "0734x" | 근거 없음: best 0.728 |
| elvisgem `ntl-0731-repro`, darkspaceqyf `ntl-0731`, haomingyang0629 `ntl-0731-quotemask` | 제목 "0731" | 근거 없음: best 0.728·0.723·0.729 |
| kozykappa "0-731-exp"(12-08 전) 바이트 사본 | 제목 "0.731" | 근거 없음: ghazarosbarseghyan91 v3 사본 LB 0.729 |
| mzishran "Rank 20 0.783, Rank 10 0.804" | 리더보드 스크린숏 | 남의 비공개 점수(노트북 아님): best 0.729 |

## 3. 새 입력·데이터셋 (12-08 06시 뒤, 메타데이터만)

| slug | 날짜(UTC) | 라이선스 | 무엇 | 우리와 |
|---|---|---|---|---|
| `aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-dataset`, `-cl5-selected-tpu-dataset`, `-cl5-bases-cpu-dataset` | 12-08 20:05 | apache-2.0 | cl6(Llama-3.2-3B, OOF 0.593)·cl5(5개, 0.574~0.601) 5-fold 가중치 | 동률 깨기 재료. 우리 TPU `ntl-v19-tpu-cl6b2`와 같은 레시피 |
| `aikhmelnytskyy/name-that-llm-cl7-olmo2-7b-lora24-tpu-dataset` | 12-10 09:49 | apache-2.0 | OLMo-2-7B 5 fold stage1 가중치(7.9 GB) | LB 없음 |
| `amanatar/ntl-pb115-depth512-and-multifamily-oof-bank` | 12-09 05:54 | CC BY-SA 4.0 | PB-115 L160~L512 특징, `oof_gemma4_run5a_5fold_aligned.npz`, `oof_run6a_fold0_union.npz`, 풀 v20 라벨별 감사 | 측정 도구(K3 Gemma 0.606 OOF를 CPU에서 잴 수 있음) |
| `abhirupdas10/ntl-pool-lora-s7-s8` | 12-09 15:49 | other | Qwen3-8B 24층 LoRA 2 seed(+풀 4,999행), 정확도 0.52 | 약함 |
| `crtproduction/name-that-llm-open-pool` 판 22 | 12-08 04:44 | CC BY-SA 4.0 | +102,437행(Codex 50,103·Claude Code 4,317) **+ 옛 행 `match_weight` 다시 계산**(leoprovorov 표) | Av22c −0.100 원인 후보에 "옛 행 weight 다시 계산"을 더함(추정) |
| `lightningv08/ntl-olmo2-native24-final-inference-assets` | 12-08 11:20 | other | 파일 29개 더함, 바뀐 것·지운 것 없음(leoprovorov 비교) | Av20c 영향 없음 |
| `prvsiyan/prvsiyans-extended-name-that-llm-dataset` | 12-08 | CC BY 4.0 | 15파일 더함, V22가 읽는 파일 그대로 | 영향 없음 |

- 12-08 전부터 있던 것 중 다시 확인: `tarunnn123/ntl-run6a-final`(27B 전체 학습, OOF 0.671, 12-02)·`kaushikkaushik/ntl-honest-oof-l24-readers`(q14v5 0.635·q8v5 0.615·ll8v5 0.597)는 이미 v20-T·v18-H7에 적혀 있음. 27B·native·L24 새 공개 가중치(전체·다른 fold)는 12-08 뒤 **없음**(R34 검색: run6a, qwen38 27b, ntl 27b, ntl oof, ntl l24 등 9개 질의).

## 4. 토론 (12-08 06시 뒤 새 글·새 댓글, `disc/`)

| 글 | 날짜(UTC) | 점수 요인 | 한 줄 요약 |
|---|---|---|---|
| 766139 "5 folds on Kaggle's free TPU v5e-8 …" | 12-08 20:40 | 새 판독기(작은 것)·결정 층 | TPU v5e-8에서 칩당 fold 하나로 Llama-3B 5 fold 3.9h. 작은 판독기 혼자 0.584~0.608. **스택에 섞으면 늘 나쁨**(0.721~0.728). 형제 동률 깨기만(차 < 0.3, p ≥ 0.7, 0.3 cl6 + 0.7 cl5) 0.730, 같은 스택 자기 대조 0.729. 작성자도 "흔들림 최대 ~0.009, 방향일 뿐" |
| 765933 "Just publish a new pool" | 12-08 05:00 | 풀 판 | 글쓴이가 "newest release v20" 데이터셋 공개, GPU 없어 검증 부탁(Kaggle Open Pool 판 22 갱신 12-08 04:44와 같은 때, 같은 것인지는 글에 없음). 댓글에 결과 없음 |
| 766210 "How big is your CV–LB gap?" | 12-09 03:45 | 검증 | CV−LB 차 0.01~0.08, 다수 0.02~0.03. 차가 커지는 원인으로 "프롬프트를 모델 계열로 묶기" 지목 |
| 752199 CV 추적 (새 댓글) | 12-10 01:14 | 새 데이터·평가 | 0.730 솔로 참가자: 공개 안 된 생성 약 8,000개(18모델, train과 다른 프롬프트)로 만든 오프라인 판정기가 공개 LB를 잘 따른다고 함, GLM 조각 Q4_K_XL A100 실행기·부정 결과 목록(다른 계열 판독기, stacker, 스타일 특징, 긴 GLM 창, Kimi native, 의사 라벨) |
| 765712 "13k passages across all 18 models" (새 댓글) | 12-07 21:49 | 새 데이터 | 댓글: 자기 API 생성 추가 뒤 검증·LB가 **떨어졌다**, 생성 설정(추론 단계·온도·시스템 프롬프트) 불일치 탓 추정 |
| 766556 생성 날짜·설정 질문 | 12-10 03:27 | 새 데이터 | 호스트에 생성 날짜·엔드포인트·추론 설정 질문(답 없음) |
| 766308 Gemini 3.7 Flash 폐기 | 12-09 13:52 | 새 데이터 | AI Studio에서 3.7 → 3.8로 돌림, Vertex는 1월 말까지 |
| 766602 GLM-4.7-Flash로 GLM 5.3 구분? | 12-10 07:48 | 새 판독기 | 질문만 |
| 766265 Data Bottleneck? / 754860 best single model | 12-09~10 | — | 단일 모델 0.658 → 0.659 보고(우리 v19와 같은 줄) |
| 765699 부정 결과(새 댓글) | 12-08 11:05 | 검증 | 앙상블 CV−LB 차 2.0~3.5pt, 단일 1.5pt |

- 12-08 뒤 토론에 **LB를 올린 새 요인(새 데이터·새 판독기·후처리·풀 판)으로 근거 있는 것은 없습니다.** 근거가 있는 쪽은 부정 결과(작은 판독기 섞기, 추가 API 데이터, 긴 GLM 창)입니다.
- 공개 LB 0.73x 위 팀 수: 0.731 이상 158, 0.735 이상 115, 0.74 이상 88, 0.76 이상 50, 0.80 이상 13(12-10 22시). 12-08 06시 대비: 그때 최고점이 0.731 이상이던 팀은 최소 39(최고점 날짜가 그 전인 팀만 센 값; 그 뒤 더 올린 팀은 빠져 실제는 더 많음). 상위: 12-08 07시 0.78~0.83 → 지금 0.835·0.834·0.822.
