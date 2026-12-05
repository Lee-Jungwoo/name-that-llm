# 재는 일 v15-G1: 공식 GLM-5.3·Flash 원본을 우리가 양자화해 우도 특징을 내는 길의 실현성

T1 "재는 일 v15-G1" (task_594f5b83e58a, 상위 S1 ctx_e33261833b1a), 2026-12-06 05:2x KST.
**CPU·종이 계산만**: GPU 0, 가중치 받기 0, 제출 0. 읽은 것은 HF 메타데이터 API(파일 목록·크기), 작은 텍스트 파일(config.json, README, LICENSE), 공개 노트북 3개의 **코드와 글**입니다(돌리지 않음). 판정할 가설이 아니어서 design.md는 없습니다.
근거 표: `hf_meta.tsv`(HF API 원값, 바이트).

## 결론 (한 줄)

**된다. 다만 숫자 하나가 막는다.** 경로는 (a) 공식 FP8 원본을 PC에서 층 조각 단위로 흘려 받아 IQ3_XXS(또는 Q3_K) 층 조각 GGUF로 우리가 양자화하는 길입니다. 결과는 약 **402 GB**(GLM-5.3 ≈ 282 + Flash ≈ 120, 추정)입니다. Kaggle T4×2에서 test 4,000행을 두 모델로 다 읽으면 **6.4시간**이고(공개 노트북 실측 계수), v15 커널 약 1시간을 더하면 **7.4시간 < 9시간**입니다.
**막는 숫자**: Kaggle **비공개** 데이터셋 저장 한도가 **100~200 GB**입니다(2차 출처, 확인 필요). 402 GB는 공개 데이터셋으로만 올라갑니다. 공개 데이터셋은 한도가 없습니다(Kaggle 직원 답). 공개로 올릴지는 **사용자 결정**입니다. 라이선스는 재배포를 허용합니다(아래 1장).
비공개로만 해야 하면 "Flash만"(≈ 120 GB)이 한도 안에 들 수도 있습니다. 하지만 공개 노트북 기록에서 이득은 **두 모델의 대비**에서 나왔습니다(GLM-5.3 단독 +0.004, 쌍 +0.035). Flash 단독의 근거는 없습니다.

## 1. 공식 모델 (HF API, 2026-12-06 조회)

| 저장소 | 라이선스 | 전체 파라미터 | 활성 | 구조 (config.json) | 원본 크기 |
|---|---|---|---|---|---|
| `zai-org/GLM-5.3` (sha ba32f8c) | `other` = **GLM-5.3 License** | **753.33 B**(HF `safetensors.total`; MTP 1층 포함) | 약 40 B(H28 웹 출처; config로 다시 셈: 약 41 B, 추정) | `GlmMoeDsaForCausalLM`, 78층(앞 3층 dense), 전문가 256 + 공유 1, 토큰당 8, hidden 6144, MLA(kv_lora 512) + **DSA 인덱서(index_topk 2048)**, vocab 154,880 | **FP8(E4M3) 755.66 GB**, safetensors 141개 |
| `zai-org/GLM-5.3-Flash` (sha 46a050b) | **MIT** | **321.32 B** | **18 B**(README: "320B total parameters and just 18B active") | `Glm5NextForConditionalGeneration`(멀티모달, 비전 타워 포함), 45층(앞 3층 dense), 전문가 288 + 공유 1, 토큰당 8, hidden 4096, sparse + linear 혼합 attention, **mHC(hc_mult 4)** | **FP8 328.37 GB**, safetensors 62개 |
| `zai-org/GLM-5.3-BF16` | 위와 같음 | 같음 | | | BF16 1,506.69 GB |
| `zai-org/GLM-5.3-Flash-BF16` | MIT | 같음 | | | BF16 642.68 GB |

- 공식 "Flash" 판은 **있습니다**(위 둘째 줄). 더 작은 공식 판(Air·9B 등)은 zai-org 검색 결과(`GLM-5.3` 검색 4건: 위 4개)에 없습니다.
- 라이선스: GLM-5.3 License는 MIT 꼴입니다. 사용·복제·수정·재배포·파생물을 허용하고, 조건은 저작권 고지와 "매출 100억 달러 넘는 MaaS 사업자의 상업 사용은 보안 심사"뿐입니다(LICENSE 원문). Flash는 MIT입니다. **우리가 양자화한 판을 Kaggle에 올리는 것은 라이선스상 문제 없습니다**(고지 파일 동봉).
- **공개 노트북과 같은 모델인가**: 같다고 봅니다(추정, 근거 셋).
  - (1) 공개 조각 크기 GLM-5.3 IQ3_XXS 278 GB, Flash 117~118 GB(`p00.md` 17행, estopadilla 노트북 첫 셀)가 이 공식 원본으로 만든 IQ3_XXS 크기와 맞습니다. 비교용 unsloth UD-IQ3_XXS 281.7 GB / 120.4 GB, `hf_meta.tsv`.
  - (2) 그 노트북이 적은 "2,048칸이 넘으면 DSA 인덱서가 진짜 top-k를 한다"는 공식 config의 `index_topk 2048`과 같습니다.
  - (3) 채팅 접두 `Reasoning Effort: Max`가 README의 `reasoning_effort`(기본 max)와 같습니다.
  - 공개 조각을 만든 사람(jamesliebel / jinghengwu)이 어떤 원본·imatrix를 썼는지는 모릅니다.
- v14-H28 표(12-03 웹 검색)의 크기·라이선스와 일치합니다. 단 H28의 "llama.cpp upstream 미지원"은 낡은 정보입니다. 공개 노트북이 llama.cpp **b12247**로 두 구조를 모두 돌렸고, 분할 없는 모델과 비트 단위로 같은지도 검증했습니다.

## 2. 우리가 양자화하는 경로별 자원

장소별 여유: 서버 디스크 25 GB·RAM 23 GB·4코어·GPU 없음(`df`, `free` 실측). PC(WSL) 디스크 약 778 GB·RAM 23 GiB(+스왑 8 GB)·i9-12900K 24스레드·3060 12 GB(`spec_W_lead.md`). Colab VM은 디스크 약 100~230 GB, RAM 12.7 GB(표준)·약 51 GB(high-RAM)·A100 약 83 GB입니다(추정, 저장소에 실측 없음). Kaggle 커널은 T4×2(15 GB×2), RAM 약 29 GB, `/kaggle/working` 20 GB이고, 입력은 읽기 전용 마운트입니다. 공개 노트북은 입력 합 약 458 GB를 붙여 돌렸습니다(`p00.md` 102행).

### (a) llama.cpp 층 조각 GGUF — **권하는 길**

| 항목 | 값 |
|---|---|
| 결과 크기 | IQ3_XXS: GLM-5.3 약 282 GB, Flash 약 120 GB, **합 약 402 GB**(unsloth 같은 양자화 크기로 셈, 추정). Q2_K 계열은 약 254 + 109 = 363 GB, Q3_K 계열은 약 343 + 148 = 491 GB, Q4_K 계열은 약 467 + 200 = 667 GB(같은 방식, 추정) |
| 조각 | GLM-5.3 19조각(약 4층, 조각당 약 15 GB), Flash 6조각(약 8층, 약 20 GB). 공개 노트북과 같은 나눔 |
| 서버 | **불가**(디스크 25 GB < 원본 한 조각 단위 작업 약 120 GB) |
| PC(권함) | 원본 전체(FP8 755.7 GB)는 778 GB에 들어가지만 결과 쓸 자리가 없습니다. 그래서 **층 조각 단위로 흘립니다**. ① 그 층의 safetensors만 받음(조각당 FP8 약 40 GB; `model.safetensors.index.json`으로 텐서 → 파일 대응) ② BF16 조각 GGUF로 변환(조각당 약 79 GB) ③ `llama-quantize` → 약 15 GB ④ ①·② 삭제. **최대 디스크 약 520 GB**(결과 402 + 작업 약 120, 추정) |
| PC RAM | GLM-5.3 층 하나의 묶인 전문가 텐서(`ffn_*_exps`)는 256×2048×6144 = 3.22 G원소입니다. BF16 6.4 GB, f32 작업 버퍼 12.9 GB이므로 **최대 약 21 GB**입니다(추정). 23 GiB에 빠듯해서 전문가 단위로 나눠 양자화하도록 고쳐야 할 수 있습니다. Flash는 2.42 G원소, f32 9.7 GB로 문제없습니다 |
| PC 시간(추정) | 받기 1,084 GB(두 원본 FP8): 1 Gbps면 약 2.4시간, 300 Mbps면 약 8시간(**PC 회선 속도 미측정**). 변환 FP8→BF16 GGUF: 약 3~6시간(Python 변환기, 디스크 쓰기 약 2.2 TB). 양자화: IQ3_XXS 약 5~10시간, Q3_K·Q2_K 약 1~2시간(24스레드). Kaggle 올리기 402 GB: 상향 100 Mbps면 약 9시간, 500 Mbps면 약 1.8시간 |
| Colab(대안) | 조각 하나(받기 40 GB + BF16 79 GB + 결과 15 GB ≈ 134 GB)가 VM 디스크에 겨우 들어갑니다(추정). high-RAM이면 RAM 문제가 없습니다. VM 4시간 수명 안에 조각 몇 개씩 처리하고 조각마다 따로 Kaggle 데이터셋으로 올리면 됩니다. 회선은 HF·Kaggle 모두 GCP라 빠를 것으로 봅니다(추정) |
| Kaggle 한도 | 데이터셋 하나의 한도: 공개 GLM-5.3 조각이 a·b 두 데이터셋으로 나뉜 것으로 보아 약 200 GB입니다(추정). **비공개 저장 합계는 100~200 GB**입니다(Packt 두 책이 서로 다름, 확인 필요). 지금 우리 데이터셋 17개 합은 약 6.0 GB입니다(`kaggle datasets list --mine`). **402 GB는 공개 데이터셋으로만 들어감** → 사용자 결정. Kaggle Models의 비공개 한도는 미확인 |
| 커널 안 추론 | 공개 노트북 실측(2×T4, 360·1,200행 리허설로 맞춘 값): **Flash 0.011초, GLM-5.3 0.020초 / 토큰 행**, 고정 비용(조각 읽기) **23분·30분**. 지문당 앞 160토큰 |
| test 4,000행(`docs/01_datasets.md` 15행) | 640,000 토큰 행 × (0.011 + 0.020) = 19,840초 = 5.51시간 + 고정 0.88시간 = **6.40시간**(그 노트북이 적은 "about 6.4 h"와 같음). v15 커널 약 1시간을 더하면 **약 7.4시간 < 9시간**. 공개 노트북은 스택이 6.05시간이라 30%만 읽었고, 우리 스택은 가벼워서 **전부 읽을 수 있습니다** |
| test 6,000행이면 | 9.6시간 + 0.9 + 1 > 9시간. 공개 노트북처럼 glm 두 라벨 확률 순으로 앞쪽만 읽으면 됩니다. 공개 OOF 기준 상위 20~30%만 읽어도 이득이 그대로였습니다(+0.032 vs 전부 +0.029) |
| 남이 만든 것 | 공개 조각 GGUF·`ntl-segrun` 바이너리(estopadilla 커널 출력)는 쓰지 않습니다. llama.cpp(MIT)에 **우리가** 층 조각 실행 패치를 씁니다. 방법은 공개 글에 적혀 있습니다: 조각 하나를 올리고 모든 지문을 그 층들에 통과시켜 은닉 상태를 디스크에 쓰고, 다음 조각을 올림. 지문마다 KV 하나(공유 KV는 DSA top-k 때문에 0.19 nat 어긋남) |

### (b) bitsandbytes nf4 — **안 됨**

- 결과 크기는 GLM-5.3 약 390 GB(4.13 bit/파라미터, 추정)입니다. bnb 4비트는 GPU에 다 올라가야 하는데, 32 GB VRAM + 29 GB RAM의 6배가 넘습니다.
- 디스크 오프로드는 bnb 4비트 파라미터를 지원하지 않습니다(추정). 지원해도 토큰 묶음마다 전 층을 다시 읽어야 합니다. 층 조각 순차 실행 구조가 아니기 때문입니다.
- bnb 양자화는 불러올 때 원본(FP8 755.7 GB)에서 하므로, 원본 전체를 Kaggle 입력으로 올려야 합니다. 이 점에서도 (a)보다 나쁩니다.
- T4(sm75)는 FP8도 bf16도 하드웨어 지원이 없습니다.

### (c) 그 밖

- **(c1) PyTorch 층 단위 스트리밍**: transformers 5.x의 `glm_moe_dsa`·`glm5_next` 디코더 층을 하나씩 만들어, 우리 int4(g128) safetensors를 층마다 GPU에서 풀고 모든 지문을 통과시키는 길입니다.
  - 크기는 int4 g128(약 4.25 bit) 기준 약 400 + 171 = **571 GB**(추정)로 (a)보다 큽니다. 조각 읽기 고정 비용은 약 61분(155 MB/s, 공개 278 GB/30분에서 환산, 추정)입니다.
  - 계산은 활성 약 40 B × 2 × 640k 토큰 = 5.1e16 FLOP입니다. T4 실효 20 TFLOPS ×2이면 **약 0.4시간**(추정)으로 llama.cpp보다 빠를 수 있습니다.
  - 하지만 T4에 bf16이 없어 fp16 넘침 위험이 있고, DSA·mHC 구현의 정확성을 검증해야 합니다. (a)가 막히면 고를 예비 길입니다.
- **(c2) 앞 N층만(logit lens)**: 크기는 N/78입니다(예: 20층이면 약 72 GB, 비공개 한도 안).
  - 하지만 중간층 + lm_head의 우도는 "타깃 자신의 확률"이 아닙니다. 공개 근거도 없습니다.
  - 신호를 확인하려면 train P0(조각 전체로 잰 값과 비교)가 따로 필요합니다. 이득은 근거 없음입니다.
- **(c3) Flash만**: 결과 약 120 GB(IQ3_XXS) 또는 약 109 GB(Q2_K)입니다. 비공개 한도가 200 GB면 들어가고 100 GB면 넘습니다(IQ2_XXS 약 102 GB도 빠듯).
  - 커널 시간은 1.96시간 + 0.38시간입니다.
  - 공개 기록상 이득은 두 모델 **대비**에서 나왔습니다(GLM-5.3 단독 +0.004, 쌍 +0.035, nested OOF). Flash 단독 Δ는 근거 없음입니다.

## 3. "미리 계산" 제약 (확인)

- 숨은 test(약 4,000행)는 제출 커널 재실행 안에서만 보입니다. 공개 `test.csv`는 3행뿐입니다(`docs/01_datasets.md` 15행).
- 그래서 **test 우도를 Colab·PC에서 미리 계산해 둘 수는 없습니다.** test 쪽 계산은 반드시 인터넷 끈 Kaggle T4×2 커널 안에서 9시간 안에 해야 합니다. 모델 조각도 Kaggle 입력으로 붙여야 합니다. 위 2장의 시간·크기가 그 기준입니다.
- 미리 계산할 수 있는 것은 **train 쪽 특징**(우도 헤드 학습용)뿐입니다.
  - 공개 노트북은 이것도 Kaggle T4×2로 했습니다(1,899행 "Expected ~4 h").
  - 우리 train 2,699행이면 2,699 × 160 × 0.031 = 3.72시간 + 고정 0.88시간 = 약 **4.6시간**(Kaggle GPU, 인터넷 켬)입니다. 또는 PC 3060에서 조각을 12 GB 아래(GLM-5.3 약 2~3층)로 더 잘게 나눠 돌립니다(속도 미측정).
- train에서 쓴 양자화 판과 test 커널의 판은 **같은 파일**이어야 합니다. 공개 글에 따르면 GPU 묶음 모양만 바뀌어도 0.27 nat가 움직입니다. 다만 평균 특징은 견고해서 Δ는 같았습니다.

## 4. 다음 카드(실제 양자화·커널)의 비용 추정 — 된다면

| 단계 | 일 | 장소 | 시간(추정) | 디스크 |
|---|---|---|---|---|
| C1 | 도구: 층 범위 변환기(`convert_hf_to_gguf.py` 텐서 거르기), 부분 모델 `llama-quantize`(텐서 수 점검 우회·전문가 단위 양자화), 우리 층 조각 실행 패치, 작은 무작위 모델로 "조각 = 전체" 검증(두 구조) | PC CPU / 서버 | 작업 1~2일, CPU 4시간 안 | 수 GB |
| C2 | 양자화 25조각(IQ3_XXS, imatrix 없음; imatrix는 IQ2 이하에서만 필수) | PC(또는 Colab high-RAM) | 받기 2.4~8시간 + 변환 3~6시간 + 양자화 5~10시간(Q3_K면 1~2시간). 벽시계 약 1일 | PC 최대 약 520 GB |
| C3 | Kaggle 데이터셋 3개(GLM-5.3 a·b + Flash) 올리기. **공개 여부 = 사용자 결정** | PC → Kaggle | 상향 속도에 따라 2~9시간 | — |
| C4 | train 2,699행 우도 특징(두 모델, 160토큰) → 헤드(LR) → `ntl_eval.py`로 SK Δ | Kaggle T4×2(또는 PC) + CPU | GPU 약 4.6시간 + CPU 1시간 | 수 GB |
| C5 | v15 커널 + 우도 단계, 저장 실행·제출(S1·T2) | Kaggle | 커널 약 7.4시간 | — |
| 합 | | | **벽시계 약 3~4일, Kaggle GPU 약 12시간, PC CPU 10~20시간** | |

- 기대 이득(LB): 공개 기록에서 우도 단계는 +0.007(그 노트북 0.682 → 0.689)과 +0.010(AC 95)이었고, user 접두를 더해 +0.005(AC 123)였습니다. 우리 위치(glm 쌍 AUC 0.628, 게이트 뒤)에서는 **+0.007 ~ +0.015**로 봅니다(추정). 선별 문턱 +0.007 근처이거나 그 위입니다.
- 먼저 잴 것(값싼 것부터): PC 회선 받기·올리기 속도, Kaggle 비공개 저장 한도(설정 화면), PC의 다른 GPU 일(H7)과 디스크 520 GB를 함께 쓸 수 있는지입니다.

## 5. S1이 정할 일 (기본값은 "하지 않는다")

1. 우리가 양자화한 GLM-5.3(약 282 GB)을 **Kaggle 공개 데이터셋**으로 올려도 되는가(사용자 결정; 비공개 한도 100~200 GB). 안 되면 "Flash만 비공개"(근거 없는 Δ) 아니면 접기입니다.
2. PC 디스크 약 520 GB와 회선을 이 일에 1~2일 쓰는가.

## 출처

- HF API: `https://huggingface.co/api/models/zai-org/GLM-5.3?blobs=true`, `…/GLM-5.3-Flash`, `…/GLM-5.3-BF16`, `…/GLM-5.3-Flash-BF16`. 각 저장소의 `config.json`, `README.md`, `LICENSE`. 비교용(쓰지 않음) `unsloth/GLM-5.3-GGUF`, `unsloth/GLM-5.3-Flash-GGUF` 파일 목록. 원값은 `hf_meta.tsv`.
- 공개 노트북 코드·글(읽기만, 돌리지 않음): estopadilla `0-689-real-glm-5-3-likelihood-on-2xt4`(시간 계수, 조각 실행 방법, 160토큰, 순위 앞쪽 읽기 표, DSA KV 주의), `ntl-glm-likelihood-train`, `ntl-glm-prefix-ab`(train 1,899행 약 4시간).
- Kaggle 한도(2차 출처, 확인 필요): [Packt, The Kaggle Book "Setting up a dataset"](https://subscription.packtpub.com/book/data/9781801817479/3/ch03lvl1sec07/setting-up-a-dataset)(비공개 100 GB), [Packt, Developing Kaggle Notebooks "Kaggle Datasets"](https://www.packtpub.com/en-ee/product/developing-kaggle-notebooks-1-9781805128519/chapter/introducing-kaggle-and-its-basic-functions/kaggle-datasets)(비공개 200 GB), [Kaggle 포럼 116079](https://kaggle.com/discussions/product-feedback/116079)(공개 데이터 한도 없음), [Kaggle docs datasets](https://inclass.kaggle.com/docs/datasets).
- 저장소: `analysis_v14/H28_self_lik/design.md`·`result.md`, `analysis_v14/H39_top_rerun/p00.md`·`p1_elements.md`, `out/orchestration/reflection_20261206.md` 1.5, `out/orchestration/spec_W_lead.md`, `docs/01_datasets.md`.

삭제함: 없음(가중치를 받지 않음. 메타데이터 JSON·노트북 원문은 서버 scratchpad에만 두었고 커밋하지 않음).
