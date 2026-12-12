# v21-H2 결과: GLM 고정밀 — shookiyama Q8 조각은 막힘, IQ4_XS 조각만 이론상 남음(낮은 순위 카드)

- 2026-12-12 19:1x ~ 19:5x KST. T1 v21-H2 (task task_de69495a4a46, dispatch ctx_ed58089396f3). design **`1d98fd7`**(결과 전, 세 관문 + P0 문턱).
- 비교 기준 줄: v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734).
- 자원: 서버 CPU 약 0.5h(API 조회 · 작은 스크립트), GPU 0, 제출 0. 받은 것의 합은 **약 10.6 MB**입니다(shookiyama README · LICENSE · SHA256SUMS · manifest 28개 9.5 MB, 이 중 GGUF 머리 조각 `w-00001-of-00008.gguf` 9.43 MB; kilupy README · slices.json 22 KB; 공개 노트북 3개 1.05 MB). df는 시작할 때 31 GB가 비어 있었습니다. Kaggle API 요청 사이는 2초 이상 띄웠습니다(429 0회).
- 가중치 조각은 받지 않았습니다. 받은 노트북은 실행하지 않았습니다.

## 판정 제안 요약

| 경로 | (i) 입력 · 형식 | (ii) R43 덮개(가운데 / 나쁜 쪽) | (iii) R51 train 재계산 | 결론 |
|---|---|---|---|---|
| shookiyama `ntl-w-g8-*`(GLM-5.3 Q8_0급, 801 GB) | **막힘**: gguf-split 17조각을 4 GiB 원시 조각으로 쪼갠 꼴. 층 조각이 아니라서 매 런 0.8 TB를 이어 붙이고 다시 잘라야 함 | 12.1 % / 10.2 % → **막힘** | — | **막힘** |
| shookiyama `ntl-w-f8-*`(GLM-5.3-Flash Q8_0, 341 GB) | **막힘**: 같은 꼴(gguf-split 8조각, 4 GiB 원시 조각) | Flash만 바꿔도 18.5 % / 16.6 % → **막힘** | — | **막힘** |
| shookiyama `ntl-t4f-p1..3`(층 가장자리 조각) | 모델 전체가 아님. GLM-5.3 L00-03 · L77-78, Kimi K3 L00-01 · L92-93, Qwen3.8-Max L00-01만 있음 | — | — | **쓸 수 없음**(가운데 층이 없음) |
| kilupy `ntl-glm53-q8-1..5`(GLM-5.3 Q8_0, 층 하나씩 78파일, 791 GB, 12-01) | 층 조각 꼴(파일마다 메타데이터 있음). ntl-segrun 열쇠 `ntl.layer_start/end`가 있는지는 미확인(가장 작은 파일이 427 MB라 받기 한도를 넘음) | 10.9 % / 9.2 % → **막힘** | 3.25h / 3.89h | **막힘(R43)** |
| tbn12321 `glm53-iq4xs-segs-a/b-mirror2`(GLM-5.3 IQ4_XS, 39조각, 361 GB, 12-05) | **A와 같은 이름 꼴**(`glm53_iq4xs2-segNN-of-39-La-b.gguf`). A가 쓰는 iq3 거울과 같은 올린 이입니다. 열쇠 유무는 미확인이지만 같은 도구로 만든 것으로 봅니다(추정) | **22.1 %** / 18.6 % → 가운데는 통과, 아슬아슬 | 2.63h / 3.27h(≤ 4h 통과) | **통과(조건부)** |

- **제안: shookiyama Q8 경로는 "막힘: gguf-split 원시 조각 꼴(매 런 0.8 · 0.34 TB를 다시 써야 함) + R43 덮개 12 % · 18 %"로 닫습니다.** kilupy Q8은 "막힘: R43 덮개 10.9 %"입니다.
- **남는 길은 IQ4_XS(GLM-5.3만) 하나입니다. "카드로 감(낮은 순위)"을 제안합니다.** 기대 LB는 +0.000 ~ +0.002(가운데 +0.001, 추정)이고, P(≥ +0.002)는 약 0.15(추정)입니다. 공개 근거로 보면, A류 바닥에서 GLM-5.3 대 Flash 쌍은 이미 0.996으로 풀려 있습니다. 남은 GLM 손실은 다른 계열(Claude)로 가는 것과 큐 밖 글입니다(아래 4절). 그래서 정밀도로 얻을 몫이 작습니다. R53 순서로는 다른 카드 뒤에 둡니다.

---

## 1. 자료 표 (shookiyama 공개 데이터셋 10개 전부, `logs/list_shookiyama.log`, `out/v21/H2/shookiyama_datasets.json`)

| slug | 판 | 갱신(UTC) | 라이선스 칸 | 파일 수 | 파일 합 | 내용(README · 머리) |
|---|---|---|---|---|---|---|
| `shookiyama/ntl-w-g8-a` | 1 | 12-07 15:28 | Other(GLM-5.3 License, Z.AI, MIT꼴 허용) | 51 | 195.8 GB | `v-00001..00004-of-00017.gguf`를 4 GiB `.pNN` 원시 조각으로 쪼갬 |
| `shookiyama/ntl-w-g8-b` | 1 | 12-07 15:28 | 같음 | 51 | 196.0 GB | `v-00005..00008` |
| `shookiyama/ntl-w-g8-c` | 1 | 12-07 16:24 | 같음 | 51 | 195.9 GB | `v-00009..00012` |
| `shookiyama/ntl-w-g8-d` | 1 | 12-07 16:30 | 같음 | 56 | 213.7 GB | `v-00013..00017` |
| `shookiyama/ntl-w-f8-a` | 1 | 12-05 12:52 | Other(MIT, Z.AI) | 31 | 112.4 GB | `w-00001..00004-of-00008.gguf`(`w-00001`은 9.4 MB 머리 전용) |
| `shookiyama/ntl-w-f8-b` | 1 | 12-05 12:52 | 같음 | 31 | 117.0 GB | `w-00004..00006` |
| `shookiyama/ntl-w-f8-c` | 1 | 12-05 12:51 | 같음 | 30 | 111.6 GB | `w-00006..00008` |
| `shookiyama/ntl-t4f-p1` | 1 | 12-07 15:32 | Other(GLM-5.3 License) | 5 | 26.0 GB | `t4f-gb-L00-03-of-78.gguf` 4.32 GB(55 텐서), `t4f-gb-L77-78-of-78.gguf` 21.67 GB(25 텐서) |
| `shookiyama/ntl-t4f-p2` | 1 | 12-07 15:29 | Other(Kimi K3 License) | 5 | 19.9 GB | `t4f-kq-L00-01-of-93` 2.50 GB, `t4f-kq-L92-93-of-93` 17.44 GB |
| `shookiyama/ntl-t4f-p3` | 1 | 12-07 15:43 | Other(Qwen3.8-Max License) | 4 | 30.1 GB | `t4f-q8-L00-01-of-92` 30.09 GB |

- 복원 파일 합(README의 sha256 · 바이트 표): **w-g8 = 801.36 GB(17개)**, **w-f8 = 340.98 GB(8개)**.
- **양자화(확인)**: `w-00001-of-00008.gguf` 머리(`gguf_head.py` → `logs/gguf_head_wf8.log`)는 `general.name = GLM 5.3 Flash`, `general.architecture = glm5-next`, **`general.file_type = 7`(MOSTLY_Q8_0)**, `quantized_by = Unsloth`(imatrix_unsloth), `block_count 46`, `expert_count 288`, `split.count 8`, `split.tensors.count 1412`입니다. 곧 unsloth GLM-5.3-Flash Q8_0 GGUF의 gguf-split 그대로입니다.
- w-g8의 양자화는 머리 조각(4.29 GB)이 받기 한도를 넘어 **직접 확인하지 못했습니다.** 이름 "g8", 크기 801 GB(kilupy가 "unsloth GLM-5.3-Q8_0 00001..00017"에서 자른 791 GB와 거의 같음), 17조각 수가 같다는 점에서 **unsloth GLM-5.3 Q8_0(추정)**으로 봅니다.
- t4f: manifest에 `a · b · tensors · nl`이 있습니다(층 범위 조각). GLM-5.3 쪽 L77-78(마지막 층 + MTP 층 + 머리) 21.67 GB는 Q8 한 층(약 10.5 GB, kilupy) 두 개 크기와 맞습니다. 그래서 가장자리 층의 Q8 조각으로 봅니다(추정). **가운데 층이 없으므로 그것만으로는 우도를 셀 수 없습니다.**
- 같은 저자 공개 노트북: **NTL 것 0개**(공개 커널은 BirdCLEF 1개). `kernels list --dataset`으로 이 10개 데이터셋을 붙인 공개 노트북도 **0개**입니다. 그래서 그 조각을 어떻게 읽는지(llama.cpp · 층 순차 적재 · 시간)는 공개되어 있지 않습니다. t4f는 이름으로 보아 "T4에서 가장자리 층만 고정밀로 바꿔 끼우는" 꼴로 짐작됩니다(추정, 근거 없음).

**조사 중 찾은 다른 고정밀 GLM-5.3 조각**(`logs/probe_api.log`, `probe_api2.log`)

| slug | 올린 이 | 판 · 갱신 | 라이선스 칸 | 꼴 | 합 |
|---|---|---|---|---|---|
| `tbn12321/glm53-iq4xs-segs-a-mirror2` · `-b-mirror2` | tbn12321(A가 붙이는 iq3 거울과 같은 사람) | 1 · 12-05 | Other | `glm53_iq4xs2-seg00-of-39-L0-2.gguf` … `seg38-of-39-L76-78`, 조각당 2층, 1.9 ~ 12.1 GB | 178.0 + 182.8 = **360.8 GB** |
| `kilupy/ntl-glm53-q8-1..5` | kilupy | 1 · 12-01 | Other(GLM-5.3 License) | README: "unsloth GLM-5.3-GGUF Q8_0에서 층 하나씩 잘라 GGUF 78개, 텐서 바이트 그대로, MTP(층 78) 뺌, 파일마다 모델 메타데이터". `glm53_q8-L00-01.gguf` … `L77-78`, arch `glm-dsa` | **790.8 GB** |
| A가 쓰는 것: `tbn12321/glm53-iq3xxs-segs-a/b-mirror2` · `glm53-flash-iq3xxs-segs-mirror2` | tbn12321 | 11-25 | Other | 19조각(4층씩, 12.8 ~ 16.3 GB) · Flash 6조각(8층씩, 14.4 ~ 22.9 GB) | 278.1 GB · 117.6 GB |

- 위 두 개(iq4xs · kilupy q8)를 붙인 공개 노트북도 0개입니다(`kernels list --dataset`).
- Flash의 층 조각 고정밀판은 찾지 못했습니다(`flash iq4xs` · `glm53 flash q8` 검색 0건).

## 2. A의 GLM 칸 읽기 (V46 사본 `analysis_v20/H19_av734/src/…ipynb` 셀 28 ~ 31, 페이로드 sha `8e955eb2ef80`)

| 항목 | 값 |
|---|---|
| 읽는 것 | `ntl-segrun`(sha `a9e071e1529b`, `ntl-glm-prefix-ab` 출력의 `ntl-bin/`, CUDA 13 lib). 조각 GGUF를 차례로 GPU에 올립니다. 모든 글이 조각 k를 지난 뒤에 k+1을 올리고, 잔차 상태는 로컬 디스크 파일에 둡니다(`run_pipeline.py`) |
| 조각 | `glm53_iq3xxs-seg*-of-19-*.gguf` 19개(4층씩) + `flash_iq3xxs-seg*-of-06-*.gguf` 6개. 파일 이름은 `seg(\d+)-of-(\d+)` 꼴이어야 하고, 머리에 `ntl.layer_start` · `ntl.layer_end`가 있어야 합니다(`run_pipeline.py` 293행 assert). 상태 폭은 glm5-next면 `hc × n_embd`, glm-dsa면 `n_embd`입니다 |
| 호출 | 160토큰, prefix `[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>` + user_template, seq-batch 8, state auto(f32), `--priority-order --shrink`, pack 없음 |
| 특징 · 머리 | 토큰마다 lp · H · m2 · rank → 글마다 27특징(`features.py`) × 2모델 + 차 6 = 54(`ll_model.json`, LR C 0.05, W 1.5). PB-115 = 54 + 61 paired 토큰 특징(`v1_token_features.py`) → LR 0.55 + LGBM 3시드 0.45. **train 특징은 공개 `lumibee/ntl-prefixb-full-115`**(iq3 조각으로 센 2,699행)입니다 |
| 시간 장부(셀 28 `V1_COST`) | Flash 고정 638.4 s + 0.01172 s/행, GLM-5.3 고정 1,325.7 s + 0.019489 s/행. 마감 8.8h, `--max-cover 0.40` |
| 실측(우리 v19-H7 탐침, `out/v19/H7/kernel_out_v1probe2/h7/glm53_nopack_pipeline.txt`) | 200글 29,087행: 조각 19개가 57 ~ 141 s, 합 2,015 s. `/kaggle/temp` 2,513 GiB 비어 있음 |
| A 장부(v20-T design 7.4) | S10 6.7h, V1 창 2.10h, V1 글 985, **V1 덮개 24.6 %**(시험 약 4,004행) |
| 몫 | `compute_hybrid_delta`: (1 − α)·w18·ll18 + α·w3·ll_m3, **α 0.50**(큐 30 ~ 40 % 램프 +0.10), marg_w 1.2. 그다음 `conditional_glm_vote`, CLM 25 % 변경 상한 |

## 3. 바꿔 끼우기 가능성 (`ledger.py` → `logs/ledger.log`)

비용 모델은 A 자신의 것입니다: `1.1 × (fixed_f + fixed_g + (row_f + row_g) × rows) ≤ 7,560 s`. 고정 시간은 바이트에 비례시켰습니다(iq3 278.1 GB ↔ 1,325.7 s, 약 210 MB/s). 늘어난 조각 하나에 5 s를 더했습니다(가정). 행 시간은 ×1.0과 ×1.3 두 경우를 봤습니다. 덮인 글 하나는 159.7행으로 맞췄습니다(A 985글에서 거꾸로 셈).

| GLM-5.3 | Flash | 행 ×1.0: 고정 GLM · 덮개 | 행 ×1.3: 덮개 |
|---|---|---|---|
| iq3(지금 A) | iq3 | 1,326 s · **24.6 %**(985글) | — |
| **IQ4_XS(tbn12321)** | iq3 | 1,820 s · **22.1 %**(886글) | 18.6 % |
| iq3 | Q8(w-f8) | 1,326 s · 18.5 % | 16.6 % |
| IQ4_XS | Q8(w-f8) | 16.0 % | 12.3 % |
| Q8(kilupy) | iq3 | 4,065 s · 10.9 % | 9.2 % |
| Q8(w-g8) | iq3 | 3,818 s · 12.1 %(다시 자르는 시간 뺀 값) | 10.2 % |
| Q8 | Q8 | 4.7 ~ 6.0 % | 3.7 ~ 4.6 % |

- **(i) 입력 한도**: A의 입력에 이미 iq3 GLM 278 GB + Flash 118 GB가 붙어 채점됩니다. 데이터셋 하나가 214 GB(`ntl-w-g8-d`)까지 올라가 있으니, 데이터셋 크기 자체는 막힘이 아닙니다. 노트북 하나의 입력 합 상한은 공개 문서에서 찾지 못했습니다(미확인). IQ4_XS로 바꾸면 입력이 +83 GB 늘어납니다. **조각을 골라 붙일 수는 없습니다**(데이터셋 단위). 다만 iq4xs는 a · b 두 데이터셋이 층 0-40 · 40-78로 나뉘어 있어 둘 다 필요합니다.
  - shookiyama w-g8 · w-f8: 4 GiB `.pNN` 원시 조각입니다. GGUF로 쓰려면 이어 붙여야 하고(파일 하나 약 49 GB), 그다음 층 범위 조각으로 다시 잘라야 합니다(ntl-segrun은 gguf-split을 읽지 않음). 디스크(2.5 TB)는 되지만, 읽기 210 MB/s 기준으로 GLM 0.8 TB를 한 번 다시 쓰는 데만 **약 1.1h + 쓰기 시간**이 듭니다. 이것이 매 채점 런마다 듭니다 → **막힘(design 문턱: 다시 쓰기 ≤ 50 GB)**.
  - kilupy: 층 하나씩 자른 GGUF라 이름만 `seg` 꼴로 링크하면 됩니다. 다만 `ntl.layer_start/end` 열쇠가 있는지는 미확인입니다. 없으면 머리만 다시 써야 하는데, 이것도 파일 전체를 복사해야 합니다(791 GB).
- **(ii) T4×2 9h(R43)**: 위 표대로 Q8은 GLM-5.3이든 Flash든 가운데 추정이 20 % 아래입니다 → **막힘**. IQ4_XS(GLM-5.3만)는 가운데 22.1 %로 통과합니다. 다만 행 비용이 30 % 늘면 18.6 %라서 **아슬아슬합니다**. 행 시간에 대해서: T4에서 MoE 행 비용은 연산(역양자화 + matmul) 몫이 큽니다. llama.cpp의 IQ4_XS 커널은 IQ3_XXS(격자 조회)보다 보통 빠르거나 비슷합니다. 그래서 ×1.0 쪽이 더 그럴듯하다고 봅니다(추정, 실측 없음).
- **(iii) 출력 꼴(R51)**: 같은 ntl-segrun · 같은 특징 · 같은 머리 꼴이므로 출력 꼴은 같습니다. 그러나 **train 특징(공개 lumibee, iq3)도 같은 양자화로 다시 세야 합니다.** v20-H5에서 train · test 특징 만든 법이 어긋나면 A′가 −0.004였습니다. PB-115의 paired 61특징은 Flash · GLM 토큰 점수가 둘 다 있어야 하므로 Flash train도 다시 세야 합니다(iq3 그대로, v20-H5 `trpack_f` 꼴, 약 1.6h). GLM IQ4 train 2,699행은 2.63h(×1.3이면 3.27h)로 4h 안입니다 → 통과. 셀 바꿈: 셀 30 `_segs` 패턴 두 줄(`glm53_iq4xs2-seg*-of-39-*.gguf`, 39) + 입력 두 개 바꿈 + PB-115 데이터셋 바꿈(+ `ll_model.json`), 셀 28 `V1_COST`의 GLM 상수 두 개(실측으로 다시 맞춤)입니다.

## 4. 이득 근거 (R66)

- **GLM 정밀도(iq3 대 q8 · f16)와 BA · LB를 함께 적은 공개 숫자: 없음.** 대회 공개 노트북을 `q8`, `Q8_0`, `iq3`, `GLM likelihood`, `glm precision`, `shookiyama`, `t4f`로 찾았고(`probe_api.log`), 데이터셋도 찾았습니다. 고정밀 GLM 조각 세 무리(shookiyama · kilupy · tbn12321 iq4xs)를 붙인 공개 노트북은 0개입니다. 토론 글은 v21-H1처럼 API · 웹으로 받지 못했습니다(빠짐).
- 가까운 근거 둘(받은 노트북 `out/v21/H2/pull/`, 실행 안 함):
  - `ghazarosbarseghyan91/ntl-0730-queue-ramp`(12-12, A류 0.730 바닥의 OOF 분석): "GLM likelihood stage(IQ3-XXS GGUF) +0.0496 BA [+0.041, +0.059]", **GLM-5.3 대 Flash 쌍 정답률 0.568 → 0.996**(쌍 100행 중 오류 0/1). 남은 GLM 손실은 "다른 계열로 가는 recall(0.78 / 0.813), 주로 claude-fable-5 · claude-opus-5 쪽"입니다. **곧 iq3로도 쌍 안 판별은 이미 거의 다 됐습니다.** 정밀도로 노릴 수 있는 것은 GLM 대 Claude(이진 BA 0.769, v20-H5 재현)와 큐 밖 글뿐입니다. 후자는 정밀도가 오르면 오히려 덮개가 24.6 → 22.1 %로 줄어 손해입니다.
  - `teddybrown414/kimi-k3-on-2x-t4-does-it-know-its-own-writing`(11-23): Kimi-K3 UD-Q1_0(라우팅 전문가 약 1.1 bit)에서 자기 글 우도가 우연보다 낮았습니다. 저자는 "양자화가 자기 문체의 미세한 선호를 흐린 것으로 보인다(추정)"라고 적었습니다. 정성 근거뿐이고 iq3(약 3 bit)에는 바로 옮길 수 없습니다.
- 기대 LB(추정): GLM 두 칸 recall이 +2 ~ 3 %p 오르고 다른 칸 손실이 없다고 해도, 18칸 BA로는 +0.002 ~ +0.003입니다. 여기서 덮개 −2.5 %p 손실(큐 30 ~ 40 % 쪽 글 약 100개가 V1을 잃음)을 빼면 **가운데 +0.001, 범위 −0.001 ~ +0.003**입니다. **P(LB ≥ +0.002) ≈ 0.15**입니다.
- **GPU 0 대리**: 서버에서는 GLM-5.3(278 GB 이상)을 돌릴 수 없습니다. 18 작가 중에 작은 공개 모델도 없습니다. 그래서 "작가 자신의 우도"를 바로 재는 GPU 0 대리는 없습니다. 작은 비작가 모델(예: Qwen3-8B GGUF iq3_xxs 대 q8_0, llama.cpp CPU, train 300행)로 토큰 lp의 순위 상관 · 특징 안정성을 재는 대리는 설계할 수 있습니다. 그러나 이것은 "양자화 잡음 크기"만 잴 뿐 판별 이득은 재지 못합니다. **판정에는 쓰지 않는 것을 제안합니다**(설계만, 돌리지 않음).

## 5. 제안

1. **닫음: shookiyama Q8(w-g8 · w-f8 · t4f)과 kilupy Q8.** 이유는 셋입니다. 첫째, 형식(gguf-split 원시 조각을 매 런 0.8 · 0.34 TB 다시 써야 함). 둘째, R43(덮개 GLM Q8 10.9 ~ 12.1 %, Flash Q8 18.5 %). 셋째, t4f는 가장자리 층만 있습니다.
2. **카드로 감(낮은 순위): "V1 GLM-5.3 조각 iq3 → IQ4_XS(tbn12321 iq4xs2)".**
   - **커널 설계 한 줄**: P0 = Kaggle T4×2 커널 둘(`make_trpack.py` 꼴, A 페이로드 · ntl-segrun 그대로, pack 없음, train 중 v11 사전 GLM 질량 위 900행). 하나는 iq3 19조각, 하나는 iq4xs2 39조각이고, 첫 셀에서 seg00 머리의 `ntl.layer_start/end`를 확인합니다(없으면 그 자리에서 닫음). 같은 900행에서 54특징 LR GroupKFold로 GLM 이진 BA Δ(design 문턱 **≥ +0.010**이고 구간 아래 끝 > 0)를 봅니다. 통과하면 본판으로 갑니다: train 2,699행 GLM IQ4(2.6 ~ 3.3h) + Flash iq3(약 1.6h) 다시 셈 → PB-115 · `ll_model.json` 다시 맞춤(v20-H5 `refit_heads.py`) → Av734p20에서 셀 30 `_segs` 두 줄 · 입력 둘 · PB-115 데이터셋 · 셀 28 GLM 상수만 바꾼 판을 커밋합니다.
   - **GPU 시간**: P0 약 2.4h(1.15 + 1.28h, 칸 2개 나란히, 벽시계 약 1.3h). 본판은 약 4.5 ~ 5.2h에 커밋 0.3h를 더합니다. 합은 약 7 ~ 8h로, 남은 주 쿼터(약 22h 추정)의 약 1/3입니다.
   - **기대 LB · 확률**: +0.001(범위 −0.001 ~ +0.003), P(≥ +0.002) ≈ 0.15(추정). R53으로 보면 기대 LB × 확률이 작아서 **GPU 칸이 빌 때만** 하는 것을 제안합니다.
   - R50 B안: P0 FAIL이면 끝입니다(쓴 GPU 약 2.4h). 덮개가 20 % 아래로 실측되면(본판 커밋 뒤 장부) 내지 않습니다.

## 외부 자료 표

| slug | 올린 이 | 라이선스 | 판 | 쓴 곳 |
|---|---|---|---|---|
| `shookiyama/ntl-w-g8-a..d`, `ntl-w-f8-a..c`, `ntl-t4f-p1..p3` (README · LICENSE · SHA256SUMS · manifest, `w-00001-of-00008.gguf` 머리 9.4 MB) | shookiyama | Other: GLM-5.3 License(Z.AI) · MIT(Z.AI, Flash) · Kimi K3 License · Qwen3.8-Max License | 각 v1, 12-05 · 12-07 | 1절, `out/v21/H2/shookiyama/` |
| `kilupy/ntl-glm53-q8-1`, `-5` (README · slices.json) | kilupy | Other(GLM-5.3 License) | v1, 12-01 | 1 · 3절, `out/v21/H2/kilupy/` |
| `tbn12321/glm53-iq4xs-segs-a/b-mirror2` (파일 목록만) | tbn12321 | Other | v1, 12-05 | 1 · 3절 |
| 공개 노트북 `ghazarosbarseghyan91/ntl-0730-queue-ramp`, `teddybrown414/kimi-k3-on-2x-t4-does-it-know-its-own-writing`, `hansteph/ntl-qwen-segrun-probe` (코드 · 메타) | 각 저자 | Kaggle 노트북(표기 못 봄) | pull 12-12 | 4절, `out/v21/H2/pull/` |

- train 글은 밖으로 보내지 않았고, 키도 출력하지 않았습니다.

삭제함: 없음. 이 가설은 체크포인트 · 캐시를 만들지 않았습니다. scratchpad에 풀어 본 V46 셀 · 페이로드(약 0.3 MB)는 세션 임시 폴더라 저장소 밖입니다. 남긴 것: `out/v21/H2/`(목록 JSON 0.1 MB, README류 · GGUF 머리 9.5 MB, 노트북 1.05 MB).

판정 입력: shookiyama 10개(w-g8 801 GB GLM-5.3 Q8_0(추정) · w-f8 341 GB GLM-5.3-Flash Q8_0(머리 확인, unsloth) · t4f 가장자리 층만, 모두 v1 12-05 · 07, 공개 노트북 0) — w-g8 · w-f8는 gguf-split 4 GiB 원시 조각이라 매 런 다시 써야 함 + R43 덮개 12.1 % · 18.5 % → 막힘; kilupy Q8 층 조각 791 GB → R43 10.9 % 막힘; tbn12321 IQ4_XS 39조각 361 GB(A와 같은 이름 꼴) → 덮개 22.1 %(나쁜 쪽 18.6 %), train 재계산 2.6h → 조건부 통과. 공개 정밀도-BA 숫자 없음; 공개 OOF 분석상 GLM 쌍은 iq3로 이미 0.996. 제안: Q8 닫음, IQ4_XS 카드 낮은 순위(P0 GPU 2.4h, 기대 LB +0.001, P(≥ +0.002) ≈ 0.15).

---

## P0 (S1 판정 12-12 19:2x: "Q8 닫음, IQ4_XS 카드로 감", task task_57a8acc323de, dispatch ctx_a30f2fc30d87)

- 빌드: `p0/select_rows.py`(v11 SK 사전에서 GLM 질량 위 900행, GLM 참 299/300, 프롬프트 150, 추정 132.8k행) → `p0/rows_900.json`. `p0/nb_p0.py` + `p0/make_p0.py` → **MAKE P0 PASS 27/27**(`logs/make_p0*.log`): Av734p20 페이로드 sha `8e955eb2ef80` · ntl-segrun `a9e071e1529b` 바이트 그대로, A V1 호출(seq-batch 8, state auto, 160토큰, prefix + user_template, pack 없음) + `--shrink-min 450`, 첫 셀 `ntl.layer_start/end` 확인. 두 노트북 차이는 ARM · SEG_PATTERN · GUARD_H 세 줄뿐.
- CPU 점검: `p0/dryrun_p0.py`(가짜 GGUF 머리 · 가짜 바이너리): 열쇠 있음 → DONE, 열쇠 없음 → `H2 P0 NOKEYS` + FAIL(두 팔 모두). `p0/judge_p0.py --selftest` PASS(같은 특징 Δ 0, 잡음 특징 Δ −0.077). 커밋 `ad4936f`.
- 새 입력: `tbn12321/glm53-iq4xs-segs-a-mirror2` · `-b-mirror2`(올린 이 tbn12321, 라이선스 칸 Other(GLM-5.3 License 계열), 판 v1, 12-05 13:16 · 13:44 UTC 갱신, 361 GB). 대조 팔은 A와 같은 `tbn12321/glm53-iq3xxs-segs-a/b-mirror2`. 커널 소스 `estopadilla/ntl-glm-prefix-ab`(A와 같음).
- Kaggle 대기열(12-12 19:27 ~ 22:54): iq3 · iq32 각 8 ~ 10분 QUEUED → R45로 지움. qprobe1(19:48 ~ 20:43) · qprobe2(21:27 ~ 21:56) · qprobe3(22:30 ~ 22:54)도 QUEUED → 지움. S1 지시로 22:54 iq33 · iq43 expq. GPU 쓴 것 0h.
- **iq33(대조) DONE 23:55**(커널 0.97h): 열쇠 19/19(`(0,6)…(74,78)`), file_type 23. run_pipeline이 첫 조각 뒤 비관적으로 내다봐(rest 3,895 s 대 남은 3,840 s) **900 → 689행으로 shrink**. 실제 합 3,461 s, 조각당 131 ~ 291 s. 출력 점검 모두 통과(열 · 순서 앞부분 · 유한 · f32 · seq-batch 그대로).
  - 대조 팔만 본 값(`logs/judge_iq3_self.log`, 689행, GLM 참 291): GLM 이진 BA **0.7621**, 3-way 0.6997, GLM 쌍 0.9416.
  - 보고만: 우리 iq3 특징 대 공개 PB-115 glm53 특징(같은 id) 상관은 lp_mean 0.851 · fdg 0.778 · ent_mean 0.985, n_tok는 1.000 같음. 공개 train 특징은 A V1과 다른 호출로 만든 것입니다(v20-H5도 같은 낌새). **그래서 P0는 같은 코드로 센 자기 대조 팔이 꼭 필요합니다**(공개 특징과 견주면 정밀도 효과와 호출 차이가 섞임).
- iq4 팔: 판정은 두 팔 공통 행(우선순위 앞쪽)이라 iq4가 689행 이상 남아야 합니다. 그래서 가드를 1.4 → 1.6h로 올렸습니다(합 0.97 + 1.6 = 2.57h ≤ 2.6h). 같은 바이트(가드 줄만 다름) 슬러그 `iq44`를 냈습니다. 그러나 00:22 push 뒤 Kaggle QUEUED였고, S1이 H14(09:00 마감)를 먼저 살리려고 00:37에 지웠습니다. 다음은 `iq45`(같은 바이트, `make_p0_s5.log` PASS)를 S1 신호 뒤에 냅니다.

### P0 닫음 (12-13 03:58) — 막힘(i): iq4xs2 조각의 `ntl.*` 열쇠가 int32라 A의 ntl-segrun이 못 읽음

- **iq45**(01:49, 10초): keys 셀에서 `AssertionError(('ntl.layer_start', 5))`. A의 `run_pipeline.gguf_kv_u32`는 GGUF 형 4(u32)만 받는데, tbn12321 iq4xs2 조각은 `ntl.layer_start/end/segment_index/segment_count`를 **형 5(i32)**로 적었습니다. A가 쓰는 iq3xxs mirror2 조각은 u32라 문제가 없었습니다.
- S1 판단(02:2x)으로 **iq46/47/48**: 우리 커널 안의 run_pipeline 머리 읽기 한 줄만 i32를 받게 고침(`make_p0.py --patch-i32`, dry run PASS `logs/dryrun_p0_s6.log`). iq46 · iq47은 Kaggle QUEUED라 각각 R45 · S1이 지웠고, **iq48**(03:53 push)이 돌았습니다.
- **iq48 결과(4분)**: keys 셀 통과(39조각, `(0,2)…(76,78)`), 그러나 run_pipeline이 부른 **ntl-segrun(llama 로더)**이 첫 조각에서 `error loading model hyperparameters: key ntl.layer_start has wrong type i32 but expected type u32` → seq-batch 8 → 4 → 2 → 1로 다시 해도 같음 → `exit 3`(`logs/iq48_pipeline.txt`, `logs/iq48_run_errors.txt`). 바이너리(sha `a9e071e1529b`)가 열쇠를 u32로 읽도록 박혀 있습니다. 02:2x 결정 요청에 적은 위험 그대로이며, 그때 적은 대로 닫습니다.
- **남은 길과 왜 안 가는지**: (a) 조각 39개(361 GB)를 /kaggle/temp에 복사하면서 머리의 형 바이트 4개(5 → 4)를 고치는 길(값 길이가 같아 머리 크기는 그대로)은 가능합니다. 하지만 복사가 V1 창마다 15 ~ 30분(추정)을 더 먹어, 덮개가 이미 22.1 %(나쁜 경우 18.6 %)로 R43 20 % 가장자리인 이 카드는 본판에서 덮개 20 % 아래로 떨어집니다. (b) ntl-segrun을 다시 빌드하는 길은 A 바이너리를 바꾸는 것이라 R51 밖입니다. (c) i32를 u32로 바꾼 조각을 새 데이터셋으로 올리는 길은 361 GB 올리기이고, 기대 LB +0.001 · P(≥ +0.002) ≈ 0.15(조사 결과)에 비해 너무 큽니다.
- **판정 입력: 닫음(막힘, Δ 없음)** — iq4 팔이 A V1 바이너리로 한 행도 못 셈. 대조 iq3 팔(689행 GLM 이진 BA 0.7621)은 남김(`out/v21/H2/p0/kernel_out_iq33/`). 문턱(design 1d98fd7)은 바꾸지 않았고 쓰지도 못했습니다.
- **GPU**: iq33 0.97h + iq45 약 0.09h + iq48 약 0.09h = **약 1.15h**(승인 2.6h 안). 지운 Kaggle 커널: iq3 · iq32 · qprobe1/2/3 · iq44(S1) · iq46 · iq47(S1). Kaggle에 남은 것: iq33 · iq45 · iq48(끝난 것).
- **새 입력 기록**: `tbn12321/glm53-iq4xs-segs-a-mirror2` · `-b-mirror2`(올린 이 tbn12321, 라이선스 Other, 판 v1 12-05, 361 GB, 원본 `GLM-5.3-UD-IQ4_XS-0000k-of-00009.gguf` · unsloth imatrix, file_type 30). **뒤 카드를 위한 메모: 이 조각들은 ntl 열쇠가 i32라 A의 ntl-segrun으로는 못 읽습니다.**
