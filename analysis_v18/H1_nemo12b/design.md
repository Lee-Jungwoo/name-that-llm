# 실험 v18-H1: Mistral-Nemo-Base-2407 12B 앞 27층 bf16 판독기 — 풀 전체 1 epoch + Stage 2 fold 0~4 (Colab 대기 2, A100 > L4)

T1 세션 "실험 v18-H1"(task_ebbec6fb7120, dispatch ctx_dd7891fbe664, 상위 S1 ctx_e33261833b1a)이 씁니다. **결과 전에 커밋합니다. 판정은 S1이 합니다.** 숫자 예상은 모두 추정입니다.
근거: S8 반성 7회 `out/orchestration/reflection_20261207-1620.md` 3.3·R20·R21·R22, `out/orchestration/spec_v18.md`, `analysis_v18/hypotheses_v18.md`.

**이번 범위**: 설계, 공식본 확인, 코드(v16-H6 틀 복사), CPU smoke(expq), S4 요청서(Colab **대기 2**: v17-H1 14B 둘째 epoch 다음, v16-H4보다 앞). GPU는 S4가 줄 순서대로 씁니다.

## 1. 가설과 바꾸는 요소

- **가설**: v18 기준(H9 8B 0.4 + H11 14B 0.6 + clean3 X, LB 0.655)의 판독기 앙상블에 **크기 12B이면서 계열이 다른(Mistral, Qwen 아님)** 판독기를 더하면, 14B처럼 크기 몫과 H6처럼 계열(오류 덜 겹침) 몫을 함께 얻어 nested SK가 오릅니다.
- **바꾸는 요소 하나**: v16-H6 실행 사본(Mistral-7B-v0.3 앞 24층, 공개 설정 묶음 lr 1e-4·warmup 10%·echo·풀 전체 1 epoch)에서 **백본을 Mistral-Nemo-Base-2407 앞 27층으로 키움**. 층 수 27·깊이 [2, 4, 6, 8, 12, 16, 20, 27]는 H11(14B 27층) 설정 묶음을 한 요소로 옮깁니다(R2). 그 밖의 학습 설정은 H6과 같습니다(3장 표).
- **U2·U3**: 주 분기 강화 후보(백본 키우기, 단독 0.60 이상 판독기 앙상블)라 시험 P0 없이 풀 전체 본 학습부터, bf16(nf4 안 씀). 선별 문턱과 별개입니다(S1이 카드에 올림).
- **기대(추정, 카드 그대로)**: 단독 OOF 0.62 ~ 0.635(14B 0.6376과 8B 0.6164·0.6227 사이). 앙상블 OOF Δ(대 v18 기준) +0.005 ~ +0.010, LB +0.005 ~ +0.020(크기 축 전이 비율, 근거 H7 한 번; R20).
- `mde.py --f 0.07 --expect 0.008`: OOF 가릴 수 있는 최소 이득 +0.0127, 기대가 참이면 OOF에서 유의할 확률 0.47, LB 1회 0.33. 단독 채택 후보가 되기는 어렵고, 주 용도는 **판독기 앙상블 구성원**입니다(U2).
- **같은 예산 비교(예산 B: 풀 230,950행 1 epoch → Stage 2 fold, `budget_ladder.md` 2장)**: H11 Qwen3-14B 앞 27층 Stage-1만 fold 0 0.5741 / 단독 OOF **0.6376**, H9 Qwen3-8B 18층 2 epoch 단독 OOF 0.6227, H3m 8B 18층 0.6164, v16-H6 Mistral-7B 24층 Stage-1만 fold 0 0.5889(단독 OOF 아직 없음).

## 2. 외부 가중치 (revision 고정)

외부 가중치: **`mistralai/Mistral-Nemo-Base-2407` base 공식 원본만**(Mistral AI·NVIDIA, Apache-2.0, HF `gated: False`, revision **`a4477a2f977929a969745b69bbd62e03043551a5`**, lastModified 2025-07-28). Instruct판(`Mistral-Nemo-Instruct-2407`)·남의 어댑터·GGUF·남이 학습한 가중치(Kaggle Models의 `serhiikharchuk/mistral-nemo-12b-instruct` 등)는 쓰지 않습니다. LoRA·LayerNorm·머리는 우리 데이터로 처음부터 학습합니다.

앞 27층(0~26)은 safetensors 1~4번에 있습니다(index: 1번 임베딩 + 층 0~6, 2번 6~15, 3번 15~24, 4번 24~33, 5번 33~39 + norm + lm_head).
- **Colab VM(학습)**: safetensors **5개 모두**(24.50GB) + config·토크나이저·index를 받고 sha256·md5를 확인합니다(H6·H11과 같은 길, index를 고치지 않음). `consolidated.safetensors`(24.5GB, mistral-inference용 중복본)·`tekken.json`·`params.json`·`vocab.json`·`merges.txt`는 받지 않습니다.
- **Kaggle 데이터셋(추론, 6장)**: 1~4번만(19.59GB) + 층 27~39·norm·lm_head 키를 뺀 **줄인 index**(원본은 `.orig`로 함께). 이 길로 `load_trunk`가 읽히는지는 CPU smoke 칸 0b가 작은 모델로 미리 봅니다(누락 1 `norm.weight`, 남는 키 0; `trunk.norm`은 코드가 `nn.Identity()`로 바꾸므로 쓰지 않음).

| 파일 | 크기 (바이트) | sha256 (HF LFS) / md5 (서버에서 받은 파일) |
|---|---|---|
| model-00001-of-00005.safetensors | 4,865,522,496 | `eec5a6769f00db431145e2d23f070c9b52d983ec2cc5c8423e40da457f2e02b9` |
| model-00002-of-00005.safetensors | 4,907,529,424 | `ffa55e7838878f709eb8ed3ce5590fbc1e384a8a3a7024e94837471d0851bfb9` |
| model-00003-of-00005.safetensors | 4,907,529,456 | `0ab376be011eeab6d182d884339c0f08284ee599cfa12c71a9fbd5bc53530326` |
| model-00004-of-00005.safetensors | 4,907,529,456 | `c68d3b30ca0ec5058d171feeb7a4948b9a2b5f9a9b86979ae28bcdfa3dd2deb2` |
| model-00005-of-00005.safetensors (VM만, 데이터셋에는 안 넣음) | 4,907,496,272 | `9fbf19ab2fab63d26fcfb1a9fbf018088b40d83126954745d8ac067bfec7d735` |
| config.json | 622 | md5 `030a052d77d64a50e1cdf1434524dec6` |
| tokenizer.json | 9,264,445 | md5 `88a6e1962e1802221b8644408db43609` |
| tokenizer_config.json | 177,080 | md5 `148ffb1d2dd29801d6eb8839f9200430` |
| special_tokens_map.json | 414 | md5 `e60ae4706e691cf378545ad0bd042f6f` |
| generation_config.json | 116 | md5 `e08f2004e5773745779d7c301cba7f94` |
| model.safetensors.index.json | 29,894 | md5 `878c9d3e2f7fa2ceab2c40e3d15ff34a` |

- config(서버 확인): `MistralForCausalLM`, hidden 5,120, **head_dim 128**(어텐션 머리 32 → q 출력 4,096 ≠ hidden), intermediate 14,336, 층 40, KV 8, 어휘 131,072, rope_theta 1e6, `sliding_window: null`, `tie_word_embeddings: false`, bf16.
- **토크나이저(Tekken, 서버 transformers 5.24.1, `TokenizersBackend`)**: BOS 1 `<s>`, EOS 2 `</s>`, unk 0, `<pad>`는 id 10(제어 토큰, `pad_token`은 설정 없음), `add_bos_token: True`.
  - `"\n\n"` → **[1267]** (`ĊĊ`), `"Hello world"` → **[22177, 4304]**, 어휘 **131,072**.
  - transformers가 "incorrect regex pattern … `fix_mistral_regex=True`" 경고를 냅니다. train 2,699행을 두 판으로 잘라 보니 **다른 행 0개**(평균 148.9토큰 같음)라 플래그 없이 그대로 씁니다(Kaggle 추론도 같게). T5b가 VM에서 위 id를 확인합니다.
  - train 길이: 평균 148.9토큰(Qwen3 약 146.8, Mistral-7B 약 168.5), 383토큰 넘는 지문 **1행**(최대 385). 풀 230,950행 값은 smoke 작업에서 `tok_stats.py`로 셉니다(기록).

## 3. 구조와 설정 (결과 전 고정)

코드: `make_v18h1_run.py`가 v16-H6 실행 사본(`analysis_v16/H6_family2/make_v16h6_run.py`가 만드는 것, md5 `275e2cc87f4f5efd2afacf8c40274908`)을 **고치지 않고** 문자열 치환으로 `train_v18h1_run.py`를 만듭니다. 치환은 모두 정확히 정한 횟수만 맞아야 하고, 바꾼 줄에 `V18H1:` 주석을 붙입니다. 이름 `V16H6 → V18H1`, `v16h6 → v18h1`, `out/v16/H6 → out/v18/H1`.

| 항목 | v16-H6 (Mistral-7B 24층) | H11 (Qwen3-14B 27층, 참고) | **v18-H1** |
|---|---|---|---|
| 백본 | Mistral-7B-v0.3 32층 중 앞 24층 | Qwen3-14B-Base 40층 중 앞 27층 | **Mistral-Nemo-Base-2407 40층 중 앞 27층 (`MistralModel`)** |
| 구조 이름 | L24A | L27A | **L27A** |
| 깊이 풀링 | [2, 4, 6, 8, 12, 16, 20, 24] | [2, 4, 6, 8, 12, 16, 20, 27] | **[2, 4, 6, 8, 12, 16, 20, 27]** |
| LoRA | r16·α32·dropout 0.05, q·k·v·o 96개 | 108개 | **108개**: q 5,120→4,096, k·v 5,120→1,024, o 4,096→5,120 |
| 학습 파라미터 (T2) | 10,878,994 | 14,974,994 | **14,090,258** = 491,520 × 27 + 10,240 × 8 + 5,120 × 8 × 18 + 18 (smoke 칸 0a가 전체 크기 meta 모델로 확인) |
| T2 누락 / 남는 키 | 0 / 73 | 0 / 144 | **0 / 118** = (40 − 27) × 9 + 1(lm_head) (VM은 5개 조각 모두) |
| 정밀도 | bf16 몸통 | 같음 | 같음 |
| 입력 (echo) | BOS 1 + 지문 + "\n\n" + 지문, 사본당 383토큰 | 접두 151643 | **BOS 1(`<s>`) + 지문 + "\n\n"([1267]) + 지문**, 사본당 383토큰, 두 번째 사본만 풀링 |
| 패딩 | 2(`</s>`), 오른쪽 | 151643 | **2(`</s>`)**, 오른쪽, attention_mask로 가림 (H6과 같게; `<pad>` 10을 써도 결과는 같음) |
| T5 잘림 | train ≤ 1% | 0 | **train ≤ 1%**(서버 실측 1행 0.04%) |
| Stage 1 | 풀 230,950행 1 epoch, lr 1e-4(머리 × 5), warmup 10%, cosine, 28,869스텝, 실효 배치 8 | 같음 | 같음 |
| Stage 2 | fold 0~4, seed 42, 2 epoch, lr 5e-5, warmup 5%, test = fold 모델 5개 평균 | 같음 | 같음 |
| 탐침 후보 | P3(8x1, ckpt 켬)·P5(8x1 끔) | P1~P7 | **P3(8x1 켬)·P2(4x2 켬)**, 상한 **21.0GiB(L4 호환)**, 4장 |
| 곡선 | 8점, 기록 | 같음 | 같음 + 참고 줄 = **H11 같은 점**(H3m 대신) |
| 멈춤 | 발산(학습 EMA 같이 오름) + R1′ | 발산 | **H6과 같음**(5장) |
| GPU 합 예산 | 10시간 | 12시간 | **10시간** |

- **T5b(VM 토크나이저 점검)**: `<s>`=1, `</s>`=2, `tok("\n\n") == [1267]`, `tok("Hello world") == [22177, 4304]`, 어휘 131,072. 다르면 학습 전에 `== V18H1 FAIL ==`.
- 데이터·배치: v16-H6과 같은 행(Open Pool 고정판 md5 `10d1c13b…`, train 프롬프트 id 86행 뺀 230,950행, T3). 토크나이저가 달라 길이순 묶음이 달라지므로 배치 순서 해시는 H6·H11과 다릅니다(기록만).
- 표시 줄: `== V18H1 TRAIN DONE ==` / `== V18H1 STOP ==`(종료 코드 3, 이어 함) / `== V18H1 FAIL ==` / `== V18H1 DIVERGE STOP ==`·`== V18H1 CURVE STOP ==`(종료 코드 6, 이어 하지 않음) / `== V18H1 BUDGET WARN ==` / **`== V18H1 L4 NO ==`**(4장, 종료 코드 1). 환경 변수(`H9_ROOT`, `H9_VM_START`, `H9_GPU_USED_H`, `H9_FOLD_MIN`)는 H9 이름 그대로.

## 4. 자원·예산 (탐침 전 셈, 추정) — R21: L4 이어 하기 설정을 미리

### 4.1 메모리

- **가중치**: 층당 선형 272.6M(= 5,120·4,096·2 + 5,120·1,024·2 + 3·5,120·14,336) + norm → 27층 7.361B + 임베딩 131,072 × 5,120 = 0.671B = **8.03B, bf16 14.96GiB**. (H11 14B 27층: 9.70B, 18.06GiB.)
- **H11 A100 탐침 실측**(`out/v15/H11/run_main/probe.json`, 가장 긴 배치 768토큰): P3(8x1 켬) 22.31GiB, P2(4x2 켬) 20.25, P1(2x4) 19.22, P4(1x8) 18.70, P5·P6(끔) OOM, P7(2x4 끔) 28.61. 가중치 빼면 활성·옵티마이저 몫 P3 4.25GiB, P2 2.19GiB.
- **Nemo 셈**: 체크포인트한 은닉 상태(8 × 768 × 5,120 × 2바이트 × 27층 ≈ 1.6GiB)는 H11과 같고, 한 층 다시 계산(FFN 14,336 vs 17,408, 어텐션 4,096 vs 5,120)은 약 0.8 ~ 0.85배 → 활성 몫 H11의 0.85 ~ 1.0배.
  - **P3(8x1 켬): 약 18.6 ~ 19.2GiB**, P2(4x2 켬): 약 16.8 ~ 17.2GiB. checkpointing 끈 후보는 H11에서 모두 OOM이었고 Nemo도 40GB를 넘을 것이라(H6 7B 24층 끔 37.5GiB) 넣지 않습니다.
- **탐침 규칙(결과 전 고정, A100·L4 공통)**: 후보 P3·P2, **상한 21.0GiB**(L4 22.03GiB에서 CUDA 문맥·조각 몫 약 1GiB를 뺀 값; R21 "탐침 최대 ≤ 21GiB"). OOM 없고 최대 ≤ 21.0 중 s/스텝 최소, 5% 안 동률이면 P3 > P2.
  - 둘 다 21.0을 넘으면(A100에서만 가능): 상한을 그 GPU의 0.85배(A100 33.57GiB)로 다시 골라 학습하고 probe.json에 `l4_ok: false`를 적습니다 → **이 카드는 A100 전용**(R15 L4 밀기 예외, H11과 같음). 이어 하는 VM이 L4이고 `l4_ok: false`이면 학습 전에 `== V18H1 L4 NO ==`(종료 코드 1)로 멈춥니다(S4는 세션 닫고 A100을 기다림).
  - 반성 3.3의 "L4 OOM이면 앞 24층으로 내림"은 쓰지 않습니다. 모델을 바꾸지 않고 마이크로 배치 4 x 누적 2(P2, 실효 배치 8 같음)로 같은 몫을 얻고, 층 수를 바꾸면 가설의 요소가 바뀌기 때문입니다.
- **L4 이어 하기 설정(R21)**: 배치 설정은 첫 탐침이 고른 것 그대로(배치 순서 해시가 같아야 이어 하기가 됨). 예상 P3(8x1, checkpointing 켬) **최대 약 18.6 ~ 19.2GiB ≤ 21.0GiB**. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`(H6 체인 그대로). 첫 VM이 L4이면 탐침이 L4에서 돌고 같은 규칙(상한 21.0)으로 고릅니다(OOM이면 그 후보 제외).
  - 그래도 L4에서 학습 중 OOM이 나면(`CUDA out of memory`): 이어 하지 않고 S4가 알림 → 기본값은 **A100 전용으로 돌림**(체크포인트는 마지막 30분 것에서 A100이 이어 함).

### 4.2 속도·시간

- **계산량 비(대 H11 14B 27층)**: 층당 선형 0.825 × 어텐션 너비 0.8 ~ 선형 비 × 토큰 1.01(Nemo train 평균 148.9 / Qwen 146.8) ≈ **0.83배**.
- **A100 P3**: H11 실속도 0.881초/스텝(탐침 0.751, 실측/탐침 1.17) × 0.83 ≈ **0.73초/스텝**(탐침 약 0.62). Stage 1 28,869스텝 = **약 5.9시간**.
  - Stage 2 5 fold × 540스텝 × 0.73 = 0.55h, 곡선 8점·T9·예측 약 0.3h, VM 준비(베이스 24.5GB 받기·sha256 포함) 약 0.35h × 3.
  - **A100 합 약 7.0 ~ 8.0시간, VM 3개**(반성 3.3 "약 7h"와 같은 쪽).
  - P2를 고르면 약 1.33배(H11 P2 1.00 / P3 0.751) → Stage 1 약 7.8h, 합 약 9.5h(10h 언저리, BUDGET WARN 가능).
- **L4 P3**: A100의 약 3.6배(반성 3.3, H9·H6 L4 실측 비) ≈ 2.6초/스텝. L4 VM 하나(STOP_H 2h, 준비 0.35h) ≈ **약 2,300스텝(Stage 1의 8%) = A100 약 0.45h 몫**. L4만으로는 Stage 1만 약 21h라 10h 안에 못 끝남 → L4는 R15·R21 가뭄 메우기로만.
- **예산**: GPU 합(모든 VM의 VM_START ~ 세션 종료, L4 포함) **10시간**. 예상 A100 7.0 ~ 8.0h + L4 VM 하나 2h ≈ 9 ~ 10h(추정).
  - "H9 시간 예상" 줄의 GPU 합 예상이 10h를 넘으면 `== V18H1 BUDGET WARN ==`(학습은 그 VM에서 계속) → S1에 "결정 요청". **기본값**: 다음 VM은 A100만, GPU 합 10h에 닿으면 체크포인트를 남기고 멈춤 → 미결(예산 부족).
- CPU: smoke 약 40 ~ 70분 1코어(expq), 평가 약 1시간 1코어(학습 뒤, expq).

## 5. 곡선과 멈춤 (결과 전 고정, v16-H6 5장과 같음)

- Stage 1 곡선 8점(3,609 · 7,218 · … · 28,869스텝)마다 train fold 0(540행) 검증 손실·BA와 그 구간 학습 손실 EMA 평균을 기록합니다. 참고 줄은 **H11 같은 점**(12.5% 1.8613 / 0.3593, 25% 1.9877 / 0.3352, 37.5% 1.4338 / 0.4833, 50% 1.3436 / 0.5019, 62.5% 1.2424 / 0.5407, 75% 1.1690 / 0.5593, 87.5% 1.1056 / 0.5796, 100% 1.0999 / 0.5741)입니다.
- **R17**: 50% 전 점은 기록만입니다. 줄 세우기·멈춤·반성의 근거로 쓰지 않습니다.
- **발산 멈춤**(`== V18H1 DIVERGE STOP ==`, 종료 코드 6, 이어 하지 않음). 검증 손실 조건이 맞고 **같은 구간 학습 EMA도 올랐을 때만**: (a) 검증 손실·로짓 NaN·inf, (b) 검증 손실 두 점 연속 오름, (c) 50% 점 검증 손실 > 25% 점. 학습 EMA가 내려갔으면 "기록만 하고 계속". 학습 마이크로 배치 손실 비정상이 Stage 1의 1%를 넘으면 T4가 멈춥니다(H9 그대로).
- **R1′ 곡선 출구**(`== V18H1 CURVE STOP ==`, 종료 코드 6): 50% 점 BA < 12.5% 점 BA + 0.04이면 멈춤(학습 EMA와 묶지 않음). 참고로 H11은 0.3593 → 0.5019(+0.14).
- 멈추면 체크포인트를 남기고 판정 입력 없이 숫자를 result.md에 적어 S1에 보고합니다(기본 제안 기각).
- 중간 점검(단독 BA) 기록: 곡선 8점 + Stage 2 fold마다 epoch 1·2 끝 BA(4번 이상).

## 6. R9·R22: Kaggle 추론 실현성 (셈, 추정)과 공식본 올리기 계획

| 방식 | GPU 메모리 | 초/행·fold 모델 | 숨은 test 4,000 / 6,000행 | 근거 |
|---|---|---|---|---|
| **fp16, T4 두 장에 층 나눔(기본, H11과 같은 길)** | 몸통 14.96GiB는 T4 한 장(15GiB)에 안 들어감 → GPU0: 임베딩 1.25 + 층 0~13 7.11 = **8.4GiB**, GPU1: 층 14~26 **6.6GiB** + 활성(배치 16 × 767토큰) 약 1GiB씩 → 장마다 < 15GiB | **약 0.27** | **fold 3(R22): 0.89 / 1.34h**, fold 5: 1.49 / 2.23h | v16-H7 커널 14B 실측 0.3219초/행·fold × 계산량 0.83 |
| nf4-fp16 (대체) | 약 5.5GiB, 한 장 | 약 0.3(추정) | fold 3: 1.0 / 1.5h | bf16 학습 어댑터를 nf4 몸통에 얹으면 일치가 떨어질 수 있음 |

- **R22**: ≥ 12B 판독기는 커널에 **fold 3개**(결과 전 고정, 어느 fold인지는 커널 T2가 정함 — 기본 fold 0·1·2). 반성 3.5 시간 셈(H9 0.69 + H6 1.2 + H11 fold 3 1.64 + v17-H1 fold 3 1.64 + Nemo fold 3 1.38 + …)과 같은 쪽입니다.
- **fp16 넘침**: 학습 VM의 T9(몸통 fp16, fold 행 다시 예측, 1순위 일치·로짓 최대 차·NaN/inf)가 미리 봅니다. 기준 H11 0.9981. 0.98 아래면 T2가 nf4-fp16 또는 fp32 누적을 다시 봅니다(기록만, 판정과 무관).
- **R9 실측**(Kaggle에서 공식 가중치 + 무작위 머리로 메모리·초/행)은 데이터셋을 올린 뒤 커널 T2가 합니다. 위 셈이 그 예상 값입니다.
- **공식본 올리기 계획**: Kaggle Models에 `mistral-ai`의 Nemo 공식본이 없습니다(12-07 `kaggle models list --owner mistral-ai`: mistral·mistral-small-24b·mixtral·ministral-3·magistral-small-2506만; 검색에 나오는 Nemo는 남의 계정 Instruct). 그래서 v16-H6·v18-K2와 같이 **우리 계정 비공개 데이터셋 `blkbeansoymilk/ntl-mistral-nemo-base-2407`**에 HF 공식 파일을 바이트 그대로 올립니다.
  - 넣는 것: safetensors 1~4번(19.59GB) + 2장 줄인 index(`trim_index.py`, 원본 index도 `.orig`로) + config·generation_config·tokenizer·tokenizer_config·special_tokens_map + LICENSE(Apache-2.0 원문) + NOTICE(출처·revision·"고치지 않음, 5번 조각 뺌").
  - 올리기 전 sha256을 2장 표와 대조, 다르면 올리지 않음. 서버 디스크 빈 곳 12-07 16시 29GB → **받기 전 df ≥ 25GB 확인**(모자라면 S1에 결정 요청, 기본값: 받지 않고 기다림).
  - 언제: 학습이 Stage 2에 들어가면(판정 전, R16′ 나란히). expq cpu 작업 `upload_base_ds.sh`(이 폴더, 그때 씀). 커널 `dataset_sources`에는 우리 계정 것만.

## 7. CPU smoke (바뀐 경로만, expq)

작은 무작위 Nemo 꼴(`MistralConfig` 40층, hidden 40, 머리 4 / KV 2, **head_dim 8**(q 출력 32 ≠ hidden 40, Nemo처럼 어긋남), 어휘 131,072, seed 0 새로 만듦 — 남의 가중치 아님)과 **진짜 Nemo 토크나이저**(revision a4477a2f, md5 확인)로 `train_v18h1_run.py`를 돌립니다. 숫자는 의미가 없고 코드 경로만 봅니다. Stage 1 행 160 → 20스텝.

| 칸 | 보는 것 |
|---|---|
| 0a | 전체 크기 Nemo config로 meta 장치 모델을 만들어 `add_lora`·`StyleClassifier` 학습 파라미터 = **14,090,258**, LoRA 108개(실행 사본의 T2 기대값과 같은지) |
| 0b | (Kaggle 데이터셋 길) 작은 모델을 5개 조각으로 저장 → 5번 조각 빼고 `trim_index.py`로 줄인 index → `load_trunk`가 누락 1(`norm.weight`)·남는 키 0으로 읽고, 5개 조각 판과 앞 27층 은닉 상태가 같음 |
| A | V18H1 설정 줄 True(27층·깊이 8개·lr 1e-4·warmup 0.1·P3/P2·예산 10h·mistral·BOS 1·패딩 2), T2(작은 모델 값), T5b(Nemo id), T5(잘림 1행 ≤ 1%), 탐침 P3·P2(가짜), lr 줄, 스텝 9 STOP(종료 코드 3), 곡선 파일 학습 EMA 칸 |
| A′ | 탐침 상한: 가짜 탐침 최대 P3 22 / P2 17GiB → P2, `l4_ok` true; P3 25 / P2 23 → A100 상한으로 P3, `l4_ok` false (상한 계산 함수만, CPU에서) |
| B | 이어 하기(배치 해시 같음) → 20/20, 곡선 8점 "계속", 참고 줄 H11 값, T4, Stage 2 fold 0~4, OOF 키·모양 = H3m oof.npz, T9 경로, `== V18H1 TRAIN DONE ==` |
| D1·D1′·D2·D3 | 발산 규칙 넷(H6과 같음) |
| E·E′ | R1′ 곡선 출구 |
| L | probe.json `l4_ok: false` + GPU 이름 L4 흉내(CPU 전용 환경 변수) → `== V18H1 L4 NO ==` 종료 코드 1 |

로그 `logs/smoke_cpu.log`, 끝 `### V18H1 SMOKE 끝`, 통과 `### V18H1 SMOKE 통과`. 산출물 `out/v18/H1/smoke/`(판정 뒤 삭제). 같은 작업에서 `tok_stats.py`(풀 길이, 기록).

## 8. 판정 (결과 전 고정, 판정은 S1) — R18: 비교 기준 = 판정 시점의 v18 기준 구성

평가는 서버 CPU에서 `tools/eval/ntl_eval.py`(판독기 앙상블 모드, 게이트 입력 mix, clean3 X 슬롯)와 R6 `pair2.py`(프롬프트 150개 paired bootstrap, 고침·망침)로 `run_eval.sh` 한 번(expq). v16-H6 `run_eval.sh` v18 판과 같은 틀입니다.

- **판정 입력(주)**: **(H9 + H11 + V18H1) nested 판독기 가중(fold 밖 SK로 고름, 격자 0.1) + clean3 X − v18 기준 구성(H9 0.4 + H11 0.6 고정 + clean3 X)**, `pair2.py` 짝 차이 Δ와 95% 구간. 기준 가중 0.4/0.6은 OOF 전체에서 고른 값이라 이 Δ는 후보에 불리한 쪽(보수적).
  - 판정 전에 v18 기준이 바뀌면(R3: LB > 0.655인 새 구성) 결과를 보기 전에 새 기준 구성을 이 파일에 덧붙여 커밋하고 그것을 주 입력으로 씁니다(R18). 그때 v17-H1·v16-H6 등이 기준 구성원이면 그 구성 + V18H1의 nested − 그 구성.
- **규칙**:
  - **채택 후보**: Δ ≥ +0.007 그리고 95% 구간 아래 끝 > 0.
  - **묶음 후보**: 0 < Δ < +0.007(잡음 안). 다시 돌리지 않음. 제출 직전 구성에서만 합쳐 잼.
  - **기각**: Δ ≤ 0 **또는 V18H1 단독 OOF BA < 0.6227**(H9, 반성 3.3 실패 기준 "커널에 넣지 않음").
  - **미결(예산 부족)**: GPU 합 10h에 닿아 Stage 1을 못 끝냄(체크포인트 남김).
  - 발산·곡선 출구 멈춤·L4 NO 뒤 A100도 못 얻음: 판정 입력 없음, 그 이름으로 보고(기본 제안 기각 / 대기).
- **함께 적는 것(판정에 안 씀)**: nested(H9 + H11 + V18H1) − nested(H9 + H11)(같은 고르기, 편향 없음), 같은 가중 1/3 − 1/2, 기준 가중을 w만큼 줄인 판(H9 0.4(1−w) + H11 0.6(1−w) + V18H1 w, w = 0.1·0.2·0.3), 단독 OOF BA(대 H11 0.6376, H9 0.6227), 교체 SK, 오류 겹침(대 H9·H11, 1순위 다름·둘 다 틀림), nested가 fold마다 V18H1에 준 몫, 작은 묶음 경로 Δ, 고침·망침, f, 곡선 8점 대 H11, T9 fp16 일치율.
  - v16-H6 OOF가 그때 있으면 (H9 + H11 + V16H6 + V18H1) nested − (H9 + H11 + V16H6) nested도 기록(두 Mistral 계열 겹침).
- `budget_ladder.md` 예산 B 줄(S1 몫): `| Mistral-Nemo-Base-2407 12B 앞 27층 bf16 LoRA attention, echo, lr 1e-4·warmup 10% | <Stage-1만 fold 0> | <단독 fold 0> | <단독 OOF> | v18-H1 |`.
- LB 제출은 T2(커널) 일입니다. 기대 LB Δ = OOF Δ × 0.3 ~ 3.1(R11·R20, 크기 축).

## 9. Colab 줄 (S4 요청서 `req/s4_request.md`)

- **순서: 대기 2** — v17-H1(14B 둘째 epoch, 대기 1) 다음, v16-H4(14B 둘째 시드, 대기 3)보다 앞.
- **GPU**: A100 > L4(R15: A100 3연속 거절 또는 60분이면 L4 VM 하나 `STOP_H = min(2.0, 10 − T − 0.1)`, 끝나면 다시 A100; R21: 이 카드가 줄의 'L4에 들어가는 카드'). T4 안 씀(bf16).
  - v17-H1(14B 27층)은 L4에 안 들어가므로, v17-H1이 A100을 기다리는 가뭄 동안 S4가 이 카드를 L4로 미는 것이 R21의 뜻입니다(그 L4 VM이 이 카드의 첫 VM이면 탐침도 L4에서).
- **R7 같은 VM 잇기**: v17-H1 VM이 A100이고 `CHAIN DONE`·받기 확인 뒤 그 VM STOP_AT까지 남은 ≥ 1.0h이면 `colab/vm_handover.py`(앞 실험 /content/out·run·dl을 *_prev로 옮김, 지우지 않음, 디스크 빈 곳 < 35GB면 `DISK LOW`) → 이 카드 bootstrap(`VM_START`=앞 VM 값, `H9_GPU_USED_H = −(넘긴 시각 − VM_START)/3600`).
- STOP_H ≤ 3.7(A100), 다음 VM은 `min(3.7, 10 − T − 0.1)`, `10 − T < 0.5`이면 새 VM 없이 알림(미결).
- 보고: 준비 끝·시작·50%(곡선 점 4)·끝에 S1 status.

## 10. 산출물·삭제

- `out/v18/H1/`: `ntl_lora_v18h1_oof.npz`(oof, test, y, fold, ids, test_ids, labels), fold 어댑터 `ntl_lora_v18h1_fold{0..4}_s42.pt`, `ntl_lora_v18h1_stage1.pt`, `ntl_lora_v18h1_stage1_val.jsonl`(곡선 + 학습 EMA), `v18h1_stage1_choice.json`, `probe.json`, `v18h1_gpu.json`, `v18h1_fp16_check.npz`, `V18H1_<VM_START>.log`, `vmlogs/`, `fetch.log`, `eval/`.
- 삭제(판정 입력 뒤, 승인 없이): smoke `out/v18/H1/smoke/`, VM 작업 폴더 `out/v18/H1/work/`, 이어 하기 체크포인트 `ntl_lora_v18h1_stage1_ckpt.pt`(미결이면 남김). result.md "삭제함" 줄에 경로·크기. 토크나이저 사본 `out/v18/H1/tok_nemo/`(가중치 없음, 9.5MB)는 커널 점검에 다시 쓰므로 남깁니다.

## 11. 결과 전 변경: GPU 합 상한 10h → 14h (S1 msg_38d206a11495, 12-07 19:0x, 곡선 점 0개)

- **무엇**: S1 결정 (b). A100 가뭄 때는 R21 취지대로 이 카드를 L4로 계속 잇고, GPU 합 상한(모든 VM의 VM_START ~ 세션 종료, L4 포함)을 **14시간**으로 올립니다. A100이 나오면 v17-H1이 먼저(대기 1)이고, v17-H1이 A100을 잡고 있는 동안 이 카드는 쉽니다(동시 1세션).
- **까닭**: L4 실속도 2.894초/스텝(탐침 2.384의 1.21배, VM 1 0 → 577스텝)으로 `== V18H1 BUDGET WARN == GPU 합 예상 28.43h > 10.0h`. 4.2장 셈대로 A100만이면 합 약 9.3h로 10h 안이지만 여유가 작고, L4 VM 하나(2h)마다 A100 약 0.45h 몫이라 L4를 섞으면 10h를 넘습니다. 사용자 "비싼 GPU 놀리지 말 것", R21.
- **어디를 바꾸나**: 상한을 지키는 것은 S4 절차입니다(`STOP_H = min(3.7 또는 L4 2.0, 14 − T − 0.1)`, `14 − T < 0.5`이면 새 VM 없이 알림 → 미결). README·요청서의 10을 14로 고칩니다.
  - **실행 사본은 바꾸지 않습니다**(md5 103d2880…, smoke·VM 1과 같은 코드). 코드의 `H9_BUDGET_H = 10.0`은 "H9 시간 예상" 줄과 `== V18H1 BUDGET WARN ==` 표시에만 쓰이고 학습을 멈추지 않습니다. 그래서 이후 VM에서도 WARN 줄이 "예산 10.0h"로 나올 수 있고, 그것은 기록만 합니다(S4는 14h 절차를 따름). `main_budget_h`(NTL_CFG)는 첫 탐침의 시간 점검에만 쓰이고 이미 탐침이 끝나(1e9) 바꿀 것이 없습니다.
- **판정에 미치는 것**: 8장의 "미결(예산 부족)" 조건만 "GPU 합 14h에 닿아 Stage 1을 못 끝냄"으로 바뀝니다. 판정 입력·문턱·기각 조건은 그대로입니다.
