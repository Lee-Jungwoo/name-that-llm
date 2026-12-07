# 실험 v18-H1 결과: Mistral-Nemo-Base-2407 12B 앞 27층 bf16 판독기 — 진행 중 (준비 끝, Colab 대기 2)

- 설계: `design.md`, 결과 전 커밋 **9be2471**. 코드·Colab 도구·요청서 틀 **fc2d7d5**.
- 외부 가중치: `mistralai/Mistral-Nemo-Base-2407` 공식 base(revision a4477a2f977929a969745b69bbd62e03043551a5, Apache-2.0, gated False)만. 서버에는 토크나이저·config·index만 받음(`out/v18/H1/tok_nemo/`, 가중치 없음). safetensors sha256은 HF LFS 값(design.md 2장), VM이 받으며 대조.

## 1. 준비 (12-07)

| 항목 | 값 |
|---|---|
| CPU smoke | expq `v18_h1_smoke_cpu` 16:37 ~ 17:33, 55분 30초, 최대 RSS 1.66GB, **34/34 PASS** (`logs/smoke_cpu.log`) |
| 전체 크기 T2 (meta 모델) | LoRA 108, 학습 파라미터 **14,090,258** = 실행 사본 기대값, 남는 키 118 |
| 키 이름 | 작은 모델 363키 = Nemo 공식 index 363키 (transformers 5.24.1 `MistralForCausalLM`) |
| Kaggle 길(0b) | 5번 조각 없이 줄인 index로 읽힘: 누락 `norm.weight`만, 남는 키 59(4번 조각의 층 27~33), 앞 27층 은닉 상태 5개 조각 판과 같음 |
| 탐침 경로 | P3·P2 동률 → P3 / P3 22·P2 17GiB → P2(4x2) l4_ok true / 둘 다 > 21 + 전체 39.49 → A100 상한 33.57로 P3 l4_ok false / 그 probe.json으로 L4(22.03)면 `== V18H1 L4 NO ==` 종료 코드 1, A100이면 이어 하기 |
| 토큰 길이 (Tekken) | train 2,699행 평균 148.9, 383 넘는 지문 1행(0.037%); 풀 231,036행 평균 147.1, 383 넘음 28행(0.012%), echo 입력 평균 296.3토큰 (Qwen 293.4의 1.01배) |
| 토크나이저 id | `"\n\n"` [1267], `"Hello world"` [22177, 4304], BOS 1, EOS 2, 어휘 131,072, pad 없음(패딩 2) |

## 2. 학습 (Colab) — 아직 없음

곡선·fold BA·OOF·판정 입력 없음. S4 요청서 `req/s4_request.md`(Colab 대기 2).

## 3. 판정 입력 — 아직 없음
