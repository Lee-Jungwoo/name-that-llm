# 실험 v18-H8 결과 (CPU 단계): Qwen3.8-27B 앞 32층 판독기 — 메타데이터·셈·코드·smoke. GPU 학습 전(S1 OK 대기)

- 설계: `design.md` **c8b7301**(결과 전, 셈 포함). S1 승인: msg_58b21b4b9578(post-trained 판으로 진행, GPU 상한 16h, N 32).
- GPU 0분. 판정 입력 없음(학습 전). 이 문서는 CPU 단계 결과만 적습니다. "(추정)"은 실측이 아닙니다.

## 1. 공식 가중치 확인 (`logs/hf_meta.log`, `hf_meta/meta.json`)

| 항목 | 값 |
|---|---|
| 판 | `Qwen/Qwen3.8-27B` **post-trained만**(Base 판 없음), revision 37561816e66b…, Apache-2.0, gated 아님, BF16 55.56GB(조각 18개), 11-07 |
| 구조 | Qwen3.5 VLM(`qwen3_5`), 언어 64층 = 16 x (Gated DeltaNet 3 + gated 전체 어텐션 1), hidden 5,120, FFN 17,408, KV 4헤드 x 256, 선형 QK 16 / V 48 헤드 x 128, 어휘 248,320 |
| 파라미터 (머리에서 셈) | 합 27,781,427,952 = 언어 층 24,353,196,544 + 임베딩 1.271B + lm_head 1.271B + 시각 0.461B + MTP 0.425B |
| 토크나이저 | pad `<|endoftext|>` 248044, BOS 없음, "\n\n" [271]. 토큰 길이 Qwen3과 거의 같음(train 최대 378, 풀 383 넘음 0.020%) |

## 2. 셈 (`logs/calc.log`, 추정) — design 4장 그대로

- **N 32(50%)**: A100 bf16 P3 최대 약 30.3GiB(한도 35.54), GPU 합 12.8 ~ 13.9h(fla 빠른 길) / 18.0h(torch 대체 길), VM 4개. 상한 16h(코드 14.0h).
- Kaggle T4 x 2 fp16: N 32만 들어감(임베딩 CPU + 토큰 예산 5,120, 장당 13.5 / 13.0GiB), 0.48 ~ 0.66초/행·fold, fold 3 x 4,000행 1.6 ~ 2.2h → q14v5 칸과 바꾸면 a 시간 중립 / b +0.4 ~ +0.95h.
- N 36은 A100 들어감(33.4) / T4 안 들어감, N 40은 P3 OOM. nf4 64층 Stage 1 25h+, L4 불가(N ≤ 20만).

## 3. 코드·smoke

| 파일 | 내용 |
|---|---|
| `make_h8x_run.py` → `train_h8x_run.py` | H11 2판(md5 b50e700c…)에서 문자열 바꾸기 15곳. 사본 md5 **188aa2364785d499ceea0036dac3172f** |
| `prep_text_ckpt.py` | 공식 VLM 조각 → 앞 N층 텍스트 몸통(키 접두 뗌, 텐서 바이트 md5 대조) |
| `colab/` | `make_colab.py`가 H11 도구에서 경로·이름만 바꿈 + `vm_get_base.py`(조각 1~9번만, sha256, prep) + `vm_setup.py`(transformers ≥ 5.24, fla, causal-conv1d) |
| `req/s4_request_main.md` | Colab 요청서(커밋만, 보내지 않음). `req/smoke_cpu.json`(expq) |

**CPU smoke 통과** (expq `v18_h8_smoke_cpu`, `logs/smoke_cpu.log`): PASS 18 / FAIL 0, 66.6분, 최대 RSS 2.16GB, 1코어.

| 경우 | 결과 |
|---|---|
| K | 작은 VLM 언어 키 꼴 = 공식 index 키 꼴(22종, 차이 없음), prep: 앞 32층·embed·norm만 426키, 텐서 바이트 md5 모두 같음, tokenizer.json sha256 = LFS |
| E | 예산 0.1h → BUDGET STOP(5). T2 Qwen3_5TextModel / qwen3_5_text / 원래 64 / 남김 32 / LoRA 104(q·k·v·o 각 8, in_proj_qkv·in_proj_z·out_proj 각 24) / 누락 0·남는 키 0 → True. T3 230,950행 md5 = H3m. 접두 248044·구분 [271]. 빠른 길 기록(서버 CPU: fla·causal_conv1d 없음 → torch 대체 길로 학습 경로가 돎) |
| P | R1′ 점 4 0.20 ≥ 0.14 계속, R23 점 5 0.60 ≥ 0.5307 계속, 발산 5번 계속, 5스텝 체크포인트 5/8 |
| X1 | R1′ 점 4 0.32 < 0.34 → CURVE STOP(6), gpu json(tag v18h8, keep 32, lr 1e-4, warmup 10%, 예산 14.0, given 없음) |
| X2 | R1′ 계속 뒤 R23 점 5 0.52 < 0.5307 → CURVE STOP(6) |
| D | 두 점 연속 오름 + 50% > 25%, 학습 EMA 오름 → 발산 CURVE STOP(6) |
| 공통 | P·X1·X2·D 배치 순서 해시 같음 a0f1ca360fbc, 재생성 사본 = 저장소 `train_h8x_run.py` |

## 4. 남은 일 (S1)

- GPU: R27(12-10 B0 Δ) 뒤 S1 OK면 `req/s4_request_main.md`를 S4에. 학습과 같은 때 R9 Kaggle 실측 커널(공식 가중치 + 무작위 머리, T4 x 2, 임베딩 CPU·예산 5,120)을 따로 만듦.
- 끝나면 design 7장 V1~V4로 판정 입력.

삭제함: out/v18/H8/smoke/ (259M, smoke 산출: 작은 모델·작업 폴더·실행 로그). 남김: out/v18/H8/tok/(공식 토크나이저 파일 23MB, smoke 재실행용)
