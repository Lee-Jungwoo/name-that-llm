# 실험 14-H39 P1: v11과 공개 0.730 노트북의 요소별 차이 (design 5장)

작성: S3 "v14 실험 H39", 2026-12-03. 비교 대상: **R1** `lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote` v34(다시 돌린 노트북), **참조**(Tier 2) `romantamrazov/name-that-llm-who-am-i` v33(첫 셀 "user-reported 0.660", 돌리지 않음).
근거의 "셀 n"은 R1 노트북의 셀 번호(0부터, `out/v14/H39/pull/lightningv08__…/…ipynb`)입니다. 데이터셋 ref는 R1 `kernel-metadata.json`의 입력입니다. 확인하지 못한 것은 "(추정)"을 붙였습니다.
공개 분해 LB Δ의 출처: [GP] goodpjw2008 'Paired LB Ablations' v12, [AC] alexchilton 'What Moved the Board' v12의 "The climb" 표, [DK] dhananjayk2609 'Style Fingerprints' v31의 점수 표, [MZ] mzishran v22(모두 `p00.md` 5장).

## 5.1 같은 지표로 맞추기

**해당 없음.** R1은 train 행별 예측(OOF)을 내지 않습니다. train에 대한 검증 코드(셀 8, GroupKFold LR54/LR115 BA)는 `if not FAST_COMMIT:` 안의 `if FAST_COMMIT:`라 어느 실행에서도 돌지 않습니다. 저장(commit) 실행은 `FAST_COMMIT` 짧은 경로(셀 1·2·34)만 돌고, 전체 파이프라인은 숨은 test 채점 실행에서만 돌아 출력을 받을 수 없습니다. 판독기(LoRA 어댑터)들은 train 전체로 학습된 가중치를 받으므로(`*_f0..f4` fold 어댑터와 전체 어댑터를 함께 씀, 셀 7), train을 예측하면 in-sample이 섞입니다(추정).

## 5.2 요소 표

| 묶음 | 요소 | v11 | R1 (0.730 계열) | 참조 'Who am I?' (0.660) | 근거 | 공개 분해 LB Δ | 우리가 쓸 수 있나 |
|---|---|---|---|---|---|---|---|
| A 데이터 | Stage 1 풀 | Open Pool 231,036행 판(정제 230,950), LoRA·DeBERTa Stage 1 전체 사용 | 노트북 안에서는 학습 안 함. Open Pool은 `flag_train_prompt_regen` 행을 뺀 뒤 SVC 풀(가중치 0)과 matched 표본 뽑기에만 씀. 판독기들은 외부에서 Open Pool v13(190,588행, `provenance.pool_rows`)·matched-clean 등으로 학습됨(추정) | nlm-v27 계열 판독기 + 공개 데이터셋 | 셀 7(`open_pool`, `ntl666-prefit provenance`), `crtproduction/name-that-llm-open-pool`, `dhruvtibarewal/nlm-matched-clean` | — | 예(공개, CC-BY-SA) |
| A 데이터 | 추가 생성 데이터 | 없음(v11-H9·H11, v12-H9 기각) | 입력에 붙어 있음: `seyitkaangunes/ntl-extra-api-passages`, `abdullah1afify/ntl-generations`, `dophuchung/ntl-proxy-generations`, `lucasboesen/ntl-free-proxy-generations`, `prvsiyan/…-extended-…-dataset` (각 수천~수만 행, 크기 0.00~0.16 GB). 노트북에서는 `_OPTIONAL` 점검(셀 5)에만 이름이 나오고 직접 학습에 쓰는 셀은 없음 → 판독기·prefit 학습 때 쓰였다고 봄(추정) | 비슷한 공개 생성 데이터(추정) | 셀 5 `_OPTIONAL` | AC 12: prvsiyan 'Prompt Is Not the Author' +0.008(0.561→0.569) | 예(CC BY 4.0) |
| A 데이터 | train 사용 방식 | 5-fold Stage 2 + 전체 모델, OOF로 블렌드·게이트 결정 | 판독기는 fold 5개 + 전체 어댑터(`q8v5_f0..f4`+`q8v5` 등). PB-115 헤드(LR+LGB)·형제 잔차(`pngy_residual.Residual`)는 노트북 안에서 train 2,699행 전체로 적합 | fold 어댑터 + 전체 | 셀 7(AQ8V5 등), 셀 30(`--train-csv`), 셀 33(`Residual(labels).fit(train_df…)`) | — | 예 |
| B 백본·분기 | 분기 목록 | n-gram(char/word TF-IDF) + LoRA Qwen3-4B(echo, 7층 풀링) + DeBERTa-v3, 블렌드 0.6/0.2/0.2 | **L24 판독기 5개**: Qwen3-14B-base(q14v5, keep 27층, w 3.0), Qwen3-8B-base(q8v5, keep 24, w 2.0), Llama-3.1-8B(ll8v5, keep 24, w 1.0), Qwen3-14B(n14b_clean: 어댑터 2개 0.72/0.28, w 2.5), Qwen2.5-14B(q25_14, w 1.0) + DeBERTa-v3-large 인코더(w 1.0) + **Qwen3-Embedding-8B 5-fold native 전문가(몫 0.40)** + **Qwen3.8-27B GSQ 판독기(몫 0.0325)** + **GLM-5.3·GLM-5.3-Flash 우도(PB-115 헤드)** | nlm-v27(L24 Qwen3 8B/14B + Llama 8B LoRA) + Bayesian 타이포그래피 | 셀 25 `MODELS`, `--native_share 0.40`, `--gsq_share 0.0325`; 셀 30 | AC 36: nlm-v27 +0.012(0.639→0.651), AC 80: Qwen3-Embedding-8B native 40% +0.007(0.673→0.680), DK v9·v10: GSQ 12%→3% −0.010, GSQ 끔 −0.007 | 어댑터는 공개(MIT·CC-BY-SA·other). 8B·14B 4비트 추론은 T4×2 9h 안(원 노트북이 증명). 3060 12GB 학습은 14B 어려움(추정) |
| B 백본·분기 | 층 절단 | Qwen3-4B 전체 층, 7개 층 풀링 | 앞쪽 24층(14B는 27층)만 남기고 그 위는 버림(`keep`), 층 `[2,4,6,8,12,16,20,24]` 풀링 | 같은 L24 | 셀 25 `keep`, `LAYERS` | 없음 | 예 |
| B 백본·분기 | 입력 최대 길이 | 384토큰(echo) | 384토큰(L24), GLM 우도는 앞 160토큰 + user prefix | 384(추정) | 셀 25 `max_len 384`, 셀 29 `--max-text-tokens 160` | AC 119·120: GLM 우도 256토큰 +0.002, 320토큰 +0.003 | 예 |
| B 백본·분기 | 분기 수 | 3 | 판독기 6 + native 1 + GSQ 1 + GLM 우도 2모델 = 10 | 약 4~5(추정) | 셀 25 | — | — |
| C 학습 | 노트북 안 학습 | 커널에서 n-gram 적합, LoRA·DeBERTa는 미리 학습한 우리 가중치 | 큰 모델 학습 없음. 노트북 안 적합은 PB-115 LR(C=0.025)+3-seed LGB, 형제 잔차, SVC prefit 압축 해제뿐 | 없음(추정) | 셀 7, 30, 33 | — | — |
| C 학습 | 미리 학습한 가중치 출처 | 우리(`ntl-lora-weights-v9-fullpool`, `ntl-deberta-v11h4`) | `dhruvtibarewal/nlm-l24-adapters(-v5)`(q8v5·q14v5·ll8v5 fold 어댑터), `nishantdahal/ntl-handwriting-blend`(lora_qwen3_14b·lora_qwen25_14b·deberta_v3_large), `nuridudak/ntl-q14-lora(-v4)`, `lightningv08/ntl-olmo2-native24-final-inference-assets`(GSQ 27B, native Q8 5-fold·ntl666 prefit은 여기 있다고 봄(추정)), `lumibee/ntl-prefixb-full-115`(GLM 토큰 특징 115개), 커널 출력 lucasboesen 7개·vnton37nguyn·estopadilla 2개 | dhruvtibarewal 어댑터(추정) | 셀 7, p00.md 6장 | AC 14·25: nishantdahal two-stage LoRA +0.023, kirilltym 'Teach More' +0.033 | 공개 산출물 사용(라이선스 다수 MIT/CC; `other`·`unknown` 일부) |
| C 학습 | 학습 길이 | LoRA v9: Stage 1 풀 전체 1 epoch + Stage 2; DeBERTa Stage 1+1b | 노트북에 없음(미확인) | 미확인 | — | — | — |
| D 블렌드·게이트 | 블렌드 방식 | 고정 가중 0.6/0.2/0.2 + 회사 게이트 | 판독기 가중 고정(w 3/2/1/2.5/1/1) → native 0.40·GSQ 0.0325 섞기 → GLM 3-way 로그 오즈 몫 0.50, 큐 30~40% 구간에서 0.60까지 램프(`--hybrid-alpha 0.50`) | 고정 가중 | 셀 25, 30 | AC 149·GP: 램프 코드로 교체 +0.003, alpha 0.35→0.50 +0.001(추정, MZ·GP 문맥) | 예 |
| D 블렌드·게이트 | 회사·형제 게이트 | 회사 게이트 α | 회사 게이트 없음. 대신 **형제 잔차**(같은 회사 안 확률 재분배, 질량 보존) + **Sibling Odds**(GLM 단계가 준 회사 안 차이 ×0.55, 차이 < 0.8일 때만) + `fable_return` 보호 + (v34) GPT 형제 보정(Qwen 동의 조건) | 형제 잔차 V40A(5-fold 신뢰도) | 셀 33, 31, 32 | AC 106: 형제 잔차 + 타이포그래피 +0.005; GP: sibling odds +0.001(두 쌍) | 예(CPU) |
| D 블렌드·게이트 | 잔차 보정(V40A류) | 없음 | `pngy_residual.Residual`(train 텍스트로 적합) | V40A sibling-style residual | 셀 9, 33 | AC 106 위와 같음 | 예 |
| E 후처리 | 프롬프트 중심화 | 묶음 크기별 γ(n_c)로 묶음 평균 빼기(G2) | `twin 0.35`(판독기별 프롬프트 평균 빼기, 묶음은 Qwen3-Embedding 유사도 ≥ 0.70) + `adapt_w 1.0, adapt_thr 0.15`(적응 중심화) + `native_cent 1` | Bayesian 타이포그래피 + 중심화 | 셀 25 `--group_sim 0.70`, `twin`, `--adapt_*` | AC 4: Adaptive Centering 계열 +0.007(0.542→0.549) | 예 |
| E 후처리 | Sinkhorn | 게이트 뒤 Sinkhorn | Sinkhorn 0.30, target mix 0.35 | 미확인 | 셀 25 | — | 예(이미 있음) |
| E 후처리 | 이름 붙은 규칙 | 없음 | 타이포그래피 불변식(굽은 따옴표·띄운 em-dash 등이 나오면 그 라벨 제외, train 2,699행 감사), GLM 큐 램프, 40% 커버리지 마감, `straight_apostrophe` 등 | Bayesian 타이포그래피 | 셀 8(감사 코드), 셀 33 | AC 46: Bayesian 타이포그래피 계열 +0.006 | 예(CPU, 바로) |
| F test 추론 | fold 평균·TTA·길이 | LoRA fold 5개 평균 또는 전체, echo, 384토큰 | 판독기마다 fold 어댑터 5개 + 전체 어댑터(셀 7), native 5-fold, 384토큰. TTA 없음(추정) | 비슷 | 셀 7 | — | 예 |
| G 타깃 모델 직접 사용 | `ntl-glm53-iq3xxs-segs` 정체 | 없음(v14-H28 기각: "공개 타깃 최소 glm-5.3-flash 2비트 87.3GB, 12GB·32GB 어디에도 안 들어감, 제출 경로 없음") | **가중치 조각**: GLM-5.3 IQ3_XXS GGUF 19조각(`glm53_iq3xxs-seg00-of-19-L0-6.gguf`…, 278 GB), GLM-5.3-Flash 6조각(118 GB). 커널이 층 조각을 차례로 GPU에 올리는 `ntl-segrun`(llama.cpp b12247 + CUDA 13, estopadilla 커널 출력 `ntl-glm-prefix-ab`의 `ntl-bin/`)으로 test 지문의 **토큰 우도**를 계산. 지문 앞에 GLM 채팅 접두(`[gMASK]<sop><|system|>Reasoning Effort: Max<|user|><|assistant|><think></think>`), 160토큰, 시간 때문에 GLM일 법한 test 40%만 읽음(마감 8.8h). 우도 특징 115개 → LR+LGB(PB-115)로 GLM-5.3 / Flash / 기타 3-way 로그 오즈 | 없음(0.660 시점에는 GLM 우도 이전) | 셀 27·29·30, `jinghengwu/ntl-*-iq3xxs-segs` files, `estopadilla/ntl-glm-prefix-ab` | AC 95: GLM-5.3 우도 도입 +0.010(0.684→0.694), AC 123: user prefix +0.005, DK v8 0.693 | **v14-H28 판정과 어긋남**: "12GB·32GB에 안 들어가 제출 경로 없음"이었으나, 공개 노트북은 층 조각 스트리밍으로 T4×2(30GB)에서 실제로 돌림. 입력 공개, 라이선스 unknown(GLM 원 가중치 라이선스는 미확인) |
| H 버그·조건 차이 | v11 쪽 의심 차이 | — | (1) 판독기 입력에 특수 토큰·지시문 없음은 같음. (2) R1은 test 묶음을 임베딩 유사도로 다시 잡음(우리는 TF-IDF 묶음, 추정). (3) R1은 train 타이포그래피 감사로 **0인 칸을 확정 금지**에 씀 — 우리 v11에는 없는 규칙. (4) R1 라벨 순서는 `sorted(train.model.unique())`, 우리와 같음(추정). 코드 비교로 v11 버그라 할 만한 것은 찾지 못함 | — | 셀 23 `LABELS`, 셀 33 | GP: 같은 코드 다른 계정 −0.002 ×2, 같은 코드 다시 ±0.002 | — |

## 5.3 다음 가설 후보 (H40 입력)

근거 등급: **A** 공개 분해 LB Δ 있음, **B** 상위 노트북 대부분에 있음(Δ 없음), **C** 일부에만 있음. A 안에서는 Δ 큰 순, 같은 등급은 비용 작은 순. 예상 이득은 공개 노트북 계단에서 옮긴 값이고, 우리 파이프라인 위에서는 다를 수 있습니다(추정). ★ = "공개 사전학습 가중치를 받아 추론만 하는 분기"(우리 파이프라인 개선이 아니라 공개 산출물 사용, S1이 정할 일).

| 순 | 요소 (v11에 없음) | 등급 | 공개 Δ | 비용 | 바로 쓸 수 있나 |
|---|---|---|---|---|---|
| 1 | ★ 공개 L24 판독기 앙상블(nlm-l24-adapters-v5: Qwen3-14B/8B, Llama-3.1-8B fold 어댑터) 추론 분기 | A | +0.012 (AC 36, nlm-v27), 그 전 단계 two-stage LoRA·Teach More +0.023·+0.033 | Kaggle T4×2 추론 2~3h(추정), CPU 블렌드 | 예(MIT, 입력 공개) — 단 우리 OOF가 없어 블렌드 가중을 OOF로 못 정함(fold 어댑터의 fold 분할이 우리와 다름, 추정) |
| 2 | ★ GLM-5.3·Flash 토큰 우도(층 조각 GGUF, `ntl-segrun`) + PB-115 헤드 | A | +0.010 (AC 95) + user prefix +0.005 (AC 123) + 토큰 수 256·320 +0.002·+0.003 | Kaggle T4×2 ~1.8h(40% 커버리지), 입력 396 GB(Kaggle 안에서만) | 예(공개, 라이선스 unknown). v14-H28 기각 근거와 어긋나므로 H28 재검토 대상 |
| 3 | ★ Qwen3-Embedding-8B 5-fold native 전문가(몫 0.40) | A | +0.007 (AC 80) | Kaggle 추론 ~7h 중 일부(native Q8이 6.95h 차지한다는 ozertuu 기록, 추정) | 예(가중치는 lightningv08 assets 안, 추정) |
| 4 | 타이포그래피 불변식(train에서 0인 문장부호 칸으로 라벨 제외) + Bayesian 타이포그래피 | A | +0.006 (AC 46, 'Who am I?' 계열), 형제 잔차와 묶어 +0.005 (AC 106) | CPU, 하루 안 | 예 — 우리 파이프라인 개선(★ 아님) |
| 5 | 형제 잔차(질량 보존, train 텍스트 적합) + Sibling Odds | A | +0.005 (AC 106, 타이포그래피와 함께), sibling odds +0.001 (GP) | CPU | 예 — 우리 파이프라인 개선 |
| 6 | 임베딩 유사도 기반 test 프롬프트 묶음(group_sim 0.70) + twin 중심화 | B | 없음 | CPU + Qwen3-Embedding 추론 | 예 |
| 7 | Qwen3.8-27B GSQ 판독기(몫 3.25%) | A(제거 Δ) | 끄면 −0.007, 12%→3% −0.010 (DK) — 단 0.693 계열 기준 | Kaggle 5400s 제한 | 예(lightningv08 assets) ★ |

**H40 후보 상위 3개**: (1) ★ 공개 L24 판독기 앙상블 추론 분기, (2) ★ GLM-5.3 토큰 우도(H28 재검토), (3) ★ Qwen3-Embedding-8B native 전문가. 세 개 모두 공개 사전학습 산출물을 쓰는 분기라 S1이 정할 일입니다. 우리 파이프라인만 고치는 것 중 가장 위는 4번(타이포그래피 불변식, CPU)입니다.

### 5.4 v15 개정 반영 (2026-12-04 추가, S2 지시 msg_7d9fd34c1940)

사용자 결정(v14, spec_v15.md "v15 이어 받기"): **공개 가중치는 쓰지 않습니다.** 위 표에서 남이 학습·양자화해 올린 가중치가 있어야 하는 후보는 아래와 같이 표시하고, 우리가 직접 학습해 얻을 수 있는 대안을 함께 적습니다. 원 사전학습 모델(Qwen3·Llama 기본 가중치)을 받아 우리가 학습하는 것은 v11(Qwen3-4B LoRA·DeBERTa)과 같은 방식이라 대안으로 적었습니다(이 해석이 맞는지는 S1 확인, 추정). 선별 문턱(spec_v15 "가설 들이기", 기대 이득 ≥ +0.007)도 함께 적습니다. 공개 Δ는 0.54~0.69 계열 공개 노트북 위의 값이라 우리 파이프라인에서는 다를 수 있습니다(추정).

| 순 | 요소 | 공개 가중치 | 우리가 직접 학습하는 대안 | 문턱 |
|---|---|---|---|---|
| 1 | L24 판독기 앙상블 | **공개 가중치 필요 — 사용자 불허** (`dhruvtibarewal/nlm-l24-adapters(-v5)`, `nishantdahal/ntl-handwriting-blend`, `nuridudak/ntl-q14-lora`) | Qwen3-8B 기본 가중치를 앞 24층만 남겨(`keep`) 층 `[2,4,…,24]` 풀링 LoRA로 우리 5-fold 학습. v11 LoRA(Qwen3-4B 전체 층)와 백본 크기·층 절단이 다름. 3060 12GB에 4비트 + gradient checkpointing으로 들어간다고 봄(추정). 14B는 12GB에서 어려움(추정) | 공개 Δ +0.012 → 넘음(우리 위에서의 값은 미확인) |
| 2 | GLM-5.3·Flash 토큰 우도 | **공개 가중치 필요 — 사용자 불허** (`jinghengwu/ntl-glm53-iq3xxs-segs-a/b`, `ntl-flash-iq3xxs-segs`: 남이 양자화한 타깃 모델 가중치) | 같은 것을 직접 만들 방법은 없음(타깃 모델 가중치 자체가 필요). 가까운 대안: glm-5.3 / glm-5.3-flash 쌍만 가르는 우리 이진 분류기를 무료 생성 데이터(헷갈리는 쌍 수집, spec_v15 "새 데이터 수집")로 학습. 우도 특징의 대체가 아니므로 Δ는 근거 없음 | 대안은 근거 없음 |
| 3 | Qwen3-Embedding-8B native 전문가 | **공개 가중치 필요 — 사용자 불허** (5-fold 전문가 가중치가 `lightningv08/ntl-olmo2-native24-final-inference-assets` 안, 추정) | Qwen3-Embedding-8B 기본 가중치 위에 우리 5-fold 분류 헤드(또는 LoRA)를 학습. 새 아키텍처 축(임베딩 모델 + 헤드)에 맞음 | 공개 Δ +0.007 → 경계 |
| 7 | Qwen3.8-27B GSQ 판독기 | **공개 가중치 필요 — 사용자 불허** (lightningv08 assets) | 27B 학습은 우리 GPU 줄에서 현실적이지 않음(추정). 대안 없음 | — |
| 4·5·6 | 타이포그래피 불변식, 형제 잔차·Sibling Odds, 임베딩 묶음 + twin 중심화 | 필요 없음(CPU, train 텍스트로 적합. 6은 Qwen3-Embedding 기본 가중치 추론만) | 그대로 우리 구현 | 각각 +0.006·+0.005·근거 없음 → 단독은 문턱 아래. **같은 후처리 방향 셋이라 "묶음 후보"로 하나로 합쳐 재기** 알맞음 |

**v15 개정 뒤 H40 후보 상위 3개(공개 가중치 없이)**: (1) Qwen3-8B L24 층 절단 LoRA 판독기를 우리가 5-fold 학습(1번의 대안, 공개 Δ +0.012, WSL 긴 학습 줄), (2) 후처리 묶음(4·5·6: 타이포그래피 불변식 + 형제 잔차 + 임베딩 묶음, 공개 Δ 합 약 +0.011, CPU), (3) Qwen3-Embedding-8B 기본 가중치 위 우리 5-fold 헤드(3번의 대안, 공개 Δ +0.007). GLM 우도(2번)는 공개 가중치가 필요해 넣지 않았고, v14-H28 기각 근거("제출 경로 없음")는 기술적으로는 틀렸지만 사용자 결정 때문에 결론(쓰지 않음)은 그대로입니다.
