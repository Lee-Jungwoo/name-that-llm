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

## 2. 학습 (Colab) — 진행 중

S4 요청서 `req/s4_request.md`(Colab 대기 2, msg_58902852f989). 곡선·fold BA·OOF·판정 입력은 아직 없음.

| VM | GPU | 시간 | 기록 |
|---|---|---|---|
| VM 1 | **L4**(R21: v17-H1 A100 3연속 Bad Gateway 17:51·17:55·18:12) | 12-07 18:20:47 ~ 20:18:02 = **1.9542h** (STOP_H 2.0). Stage 1 0 → **2,151**/28,869스텝(7.5%), `== V18H1 STOP ==`, RESUME OK 2151, 체크포인트 169MB | T0 베이스 sha256 5개 같음(3.2분). T2 14,090,258·LoRA 108·남는 키 118 True, T5b·T5·설정 줄 True. VM transformers 5.24.0(서버 5.24.1), T5b 같음 |

- **탐침(L4 22.03GiB, 가장 긴 배치 768토큰)**: P3 8x1 ckpt **18.81GiB**, 2.384초/스텝; P2 4x2 ckpt 16.94GiB, 2.804초/스텝 → **P3, l4_ok true**(상한 21.0). 셈 18.6 ~ 19.2GiB 안.
- **L4 실속도** 2.894초/스텝(0 → 577스텝, 탐침의 1.21배) → `== V18H1 BUDGET WARN == GPU 합 예상 28.43h > 10.0h`(L4 속도만으로 셈). design 4.2 기본값대로 다음 VM은 A100만, S1에 결정 요청(msg_170eb0f6c95b, 18:5x) → S1 결정 (b): 상한 14h, A100 가뭄 때 L4 계속(design.md 11장, 9c6d996).
- GPU 합 T = 1.9542h / 14h (VM 1 뒤).

## 3. 판정 입력 — 아직 없음
