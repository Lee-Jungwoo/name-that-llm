# 실험 설계 v14-H28: 가중치 공개 타깃 모델 직접 실행 (자기 우도 점수 / 로컬 짝 생성)

S2 "실험 설계 v14-H28" (task_b74cd6559e26, dispatch ctx_7abc4460ae62), 2026-12-03 작성. 상위 S1 ctx_e33261833b1a.
기준은 v11입니다(게이트 뒤 OOF BA 0.6427 커널 / 0.6420 로컬, SK 0.6446, Public LB 0.610).

## 1. 가설

- 18라벨 중 가중치가 공개된 모델이 있습니다(리포트 §4.4).
- 타깃 모델 **자신**은 자기가 쓴 글에 다른 모델의 글과 다른 우도 대역을 보인다고 봅니다(리포트의 원리, 우리 데이터로는 미확인).
- 대리 LM은 실패했습니다: 12-H8 Qwen3-4B 통계 SK +0.0000, 14-H16 라벨별 1.7B 쌍 AUC 0.5813.
- 갈래 (A) 자기 우도 쌍 점수, (B) 로컬 무료 짝 생성.

## 2. P0-0 조사 결과 (비용 0, 2026-12-03 웹 검색)

### 2.1 18라벨 중 가중치 공개 모델

| 라벨 | 공개 가중치 | 크기 | 공개 형식·양자화판 | 라이선스 | 위치 |
|---|---|---|---|---|---|
| glm-5.3-flash | 있음 (2026-08-26) | **320B MoE, 활성 18B** | 공식 fp8 safetensors 62조각. 커뮤니티 GGUF: AJ-IQ2_XXS **87.3GB**, unsloth UD-IQ1_S **93.1GB**, Q2_K 116.7GB | MIT | HF `zai-org/GLM-5.3-Flash`, GGUF `unsloth/…`, `aj9o9/…`, `AesSedai/…` |
| glm-5.3 | 있음 (2026-08-29) | **744B MoE, 활성 40B** | 커뮤니티 GGUF만(unsloth, AesSedai 등) | GLM-5.3 License | HF `zai-org/GLM-5.3`, `unsloth/GLM-5.3-GGUF` |
| kimi-k3 | 있음 (2026-07-27) | **2.8T MoE**, 1.56TB | 공식 | Kimi K3 License | HF `moonshotai/Kimi-K3` |
| qwen3.8-max | 있음 (2026-08-13, 보도 1곳) | **2.4T MoE, 활성 95B**, 텍스트 전용 | 공식 | 매출 조건부 별도 라이선스 | HF/ModelScope `Qwen3.8-2.4T-A95B` |
| 나머지 14개 (claude 5, gpt 5, gemini 4) | 없음 | — | — | — | — |

- 같은 계열 작은 모델: **Qwen3.8-27B**(Apache 2.0)가 있습니다. 하지만 qwen3.8-max 자신이 아니고(대리 LM), qwen3.8-max는 어려운 쌍에 없습니다.
- GLM-5.3의 9B·30B·Air판은 찾지 못했습니다. **가장 작은 공개 타깃은 GLM-5.3-Flash(320B-A18B)**입니다.
- llama.cpp 지원: unsloth DGX Spark 글 기준 upstream에 아직 병합되지 않아 unsloth 분기가 필요합니다(보도 시점 기준, 바뀌었을 수 있음).
- Kaggle Models에 공식판이 있는지는 확인하지 못했습니다. 리포트 §4.4 토론은 "공개 GGUF 조각"을 Kaggle에 올리려다 I/O 병목으로 포기했다고 적고 있습니다.

### 2.2 자원에 들어가는가

| 장소 | GPU 메모리 | RAM | 디스크 여유 | 가장 작은 GLM-5.3-Flash 87.3GB |
|---|---|---|---|---|
| WSL (사용자 PC, 2026-12-03 ssh 확인) | RTX 3060 12GB | **23GB** (스왑 8GB) | `/` 799GB | GPU·RAM 합 35GB < 87GB. 디스크에서 mmap으로 계속 읽어야 함 |
| Kaggle T4×2 | 32GB | 약 29GB (추정) | 입력 데이터셋은 읽기 전용 마운트 | VRAM·RAM 합 약 61GB < 87GB. `/kaggle/input`에서 mmap |
| 서버 | 없음 | 23GB | 26GB (87%) | 받지 않음 (5GB 규칙) |

- **결론: 12GB(3060)에도, T4×2 32GB에도 들어가는 공개 타깃은 없습니다.** 가장 작은 GLM-5.3-Flash도 2비트 양자화에서 87GB입니다.
- 들어가게 하는 유일한 방법은 MoE 전문가 가중치를 디스크에서 흘려 읽는 것(llama.cpp `-cmoe` + mmap)입니다. 이때 prefill 한 묶음마다 거의 모든 전문가를 읽습니다(추정).

### 2.3 갈래별 판단

**(B) 로컬 짝 생성: 권하지 않습니다.**
- glm-5.3-flash 원본 가중치 생성은 이미 NVIDIA NIM으로 무료입니다(823행). S5 v14는 같은 제공처 flash만 늘리면 glm 쌍이 포화한다고 보고했습니다(363행 0.6078 → 823행 0.5997, docs/12 3.2절).
- 로컬은 2비트 양자화판이라 원본보다 분포가 더 어긋납니다(추정). 디스크 스트리밍 생성은 수 토큰/초 이하로 봅니다(추정). 지문당 약 400토큰(thinking 제외)이면 1,000개에 하루 이상입니다(추정).
- glm-5.3(744B)은 로컬 생성이 불가능합니다. 필요한 3자 짝의 빈 칸은 glm-5.3·fable 쪽인데 이것을 채우지 못합니다.

**(A) 자기 우도 점수: 신호 확인(P0)만 WSL에서 가능하나, 제출 경로가 불확실합니다.**
- WSL은 디스크가 넉넉해 87GB를 받을 수 있습니다. train 대상 행 점수는 몇 시간 안에 될 수 있습니다(3장 외삽).
- 하지만 제출 커널(9시간, 인터넷 끔, RAM 약 29GB)에서 87GB를 `/kaggle/input`으로 흘려 읽어 test를 채점하는 것은 리포트가 실패한 길입니다. test 경로가 열리지 않으면 OOF가 좋아도 LB에 쓸 수 없습니다.
- 2비트 양자화가 우도의 미세 구조(flash 자신의 확률)를 흐릴 수 있습니다(추정). "타깃 자신"이라는 가설의 전제가 약해집니다.

## 3. S1이 고를 선택지

| 안 | 내용 | 비용 | 권고 |
|---|---|---|---|
| **안 1 (권고)** | P0-0 거짓으로 H28을 닫습니다(GPU 0). 공개 타깃 중 자원에 들어가는 것이 없고, (B)는 NIM과 겹치며, (A)는 test 경로가 리포트에서 이미 막혔습니다 | 0 | ✔ |
| 안 2 | WSL에서 (A) 신호만 봅니다(P0-A, 4장). GLM-5.3-Flash AJ-IQ2_XXS 87.3GB를 WSL에 받고, 대상 3라벨 train 449행 자기 우도로 쌍 AUC를 잽니다. P0-A가 참일 때만 Kaggle 적재 시험(P0-K)을 따로 S1에 묻습니다 | WSL GPU ≤ 3h + 받기 87GB | 신호 자체를 알고 싶을 때 |
| 안 3 | 대리 대안 Qwen3.8-27B(Apache 2.0, Q4 약 16GB 추정)로 qwen3.8-max 자기 계열 우도 | Kaggle/WSL ≤ 3h | 권하지 않음: qwen3.8-max는 어려운 쌍이 아니고, 대리 LM은 12-H8·H16에서 두 번 실패 |

## 4. 안 2를 고를 때의 P0-A 설계 (실험 전 고정)

### 4.1 점수

- 모델: GLM-5.3-Flash GGUF AJ-IQ2_XXS(87.3GB). 받을 곳은 WSL `/home/linux/jw/models/`(git·out 밖). 받기 전에 df로 여유를 확인합니다. 받지 못하거나 unsloth 분기로 적재가 안 되면 unsloth UD-IQ1_S(93.1GB)로 한 번만 바꿉니다.
- 실행: llama.cpp(unsloth 분기) `-ngl` 최대 + `-cmoe`(전문가는 CPU/mmap). 지문마다 따로 시퀀스로 채점합니다(다른 지문이 문맥에 섞이지 않게).
- 입력 틀(고정): 채팅 틀 user `"Write one paragraph."` → assistant `{text}`. thinking 블록은 비워 둡니다. 채점은 text 토큰만 합니다.
- 지문 피처 6개: 토큰 평균 log p, log p 표준편차, 평균 엔트로피, 평균 (log p + 엔트로피), 1순위 토큰 비율, 토큰 수.
- 대상 행: train 중 라벨이 glm-5.3, glm-5.3-flash, claude-fable-5인 449행.

### 4.2 쌍 점수와 비교 기준

- 쌍 3개: glm(glm-5.3·flash), fg53(fable-5·glm-5.3), fgfl(fable-5·flash). 쌍마다 그 두 라벨 행(약 300행)만 씁니다.
- 쌍 점수: 피처 6개 표준화 LR, **프롬프트 그룹 5 fold**(v11과 같은 fold 파일) OOF 확률.
- 길이 대조: 토큰 수 하나만 쓴 LR의 쌍 AUC도 같은 방법으로 잽니다(12-H8 교훈: 길이만으로 0.586).
- V11 쌍 AUC: 같은 행에서 v11 게이트 뒤 확률로 p_A / (p_A + p_B)의 AUC. 참고값(hypotheses_v12 쌍 표, 게이트 뒤) glm 0.628, fg53 0.633, fgfl 0.697. S3가 같은 행에서 다시 재서 씁니다.

### 4.3 P0-A 판정 (쌍별)

| # | 조건 | 기준 |
|:-:|---|---|
| A1 | 자기 우도 쌍 AUC | ≥ V11 쌍 AUC + 0.05 **그리고** ≥ 0.75 |
| A2 | 길이 위 몫 | 자기 우도 AUC − 길이만 AUC ≥ +0.05 |
| A3 | 속도 | train 449행 실측 토큰/초로 test 채점 시간을 외삽 |

- **P0-A 참** = 쌍 3개 중 하나 이상에서 A1 그리고 A2가 참. 거짓이면 기각하고 끝냅니다.
- A3는 판정에 넣지 않고 P0-K 판단 자료로 S1에 올립니다. 외삽: test 4,000행 중 V11 top-2가 세 라벨 안에 있는 행 수(OOF 비율로 추정) × 지문당 시간. 그리고 9시간 커널의 다른 분기 시간 약 50분(v11 방식)을 더합니다.
- WSL GPU 한도: 3시간(받기 시간 제외). 넘으면 거기서 멈추고 채점한 행으로만 판정하되 행 수를 적습니다.

### 4.4 P0-A가 참일 때 (각각 따로 S1 승인)

1. **P0-K (Kaggle 적재 시험)**: 87GB를 Kaggle 비공개 데이터셋/Models로 올리고, 인터넷 끈 T4×2 커널에서 100행을 채점해 토큰/초를 잽니다. 외삽 test 시간 + 50분 ≤ 8시간이 아니면 test 경로가 없으니 **보류**로 닫습니다.
2. **본 단계**: train 2,699행 중 V11 top-2가 세 라벨 안에 있는 행을 모두 채점합니다. 그다음 쌍 합 보존 재분배(D4P와 같은 틀, β 0.5, 쌍 T nested)를 V11 위에 얹습니다.

### 4.5 본 단계 판정 (실험 전 고정)

| 판정 | 조건 |
|---|---|
| 채택(LB 후보) | Δ_SK(H28 − V11) ≥ +0.004, P ≥ 0.9, fold ≥ 4/5 **그리고** G2 test 경로 Δ̄ > 0, P7 최솟값 ≥ −0.003 **그리고** P0-K 통과 |
| 보류 | SK는 통과했지만 G2 조건이나 P0-K가 거짓 |
| 기각 | Δ_SK < +0.004 또는 P < 0.9 |

- G2 test 경로는 `analysis_v11/H6_gamma_nc/`와 sim(H25와 같은 P 6개 + imb)으로 잽니다. H25 교훈으로 **m 3 시나리오 Δ**를 따로 적습니다.
- 재현 점검: V11 SK 0.6446, D4P SK 0.6472를 먼저 맞춥니다(±0.0005).

## 5. 비용·파일

- P0-0은 비용 0(이 문서). 유료 API는 쓰지 않습니다.
- 서버에는 5GB 넘는 가중치를 받지 않습니다. 가중치는 `out/v14/H28/`에도 넣지 않습니다.
- 코드 `analysis_v14/H28_self_lik/`, 산출물 `out/v14/H28/`.

## 6. 출처 (2026-12-03 검색)

- GLM-5.3-Flash: huggingface.co/zai-org/GLM-5.3-Flash, rits.shanghai.nyu.edu/ai/glm-5-3-flash-320b-multimodal-moe/, mindstudio.ai/blog/glm-5-3-flash-open-weight-model/
- GLM-5.3-Flash GGUF 크기: huggingface.co/aj9o9/GLM-5.3-Flash-GGUF, unsloth.ai/docs/models/glm-5.3-flash, huggingface.co/vcruz305/GLM-5.3-Flash-GGUF, dev.classmethod.jp/en/articles/dgx-spark-glm-5-3-flash-first-touch/
- GLM-5.3: huggingface.co/zai-org/GLM-5.3, gigazine.net/gsc_news/en/20260829-glm-5-3-open/, huggingface.co/unsloth/GLM-5.3-GGUF
- Kimi K3: huggingface.co/moonshotai/Kimi-K3, simonwillison.net/2026/Jul/27/kimi-k3/
- Qwen3.8-Max: rits.shanghai.nyu.edu/ai/qwen3-8-2-4t-a95b-alibaba-open-weights-its-max-tier-flagship/, deeplearning.ai/the-batch/qwen3-8-max-lands-with-a-bang
