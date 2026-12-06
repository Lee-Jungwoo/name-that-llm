# 실험 16-H5 설계: Llama-3.1-8B base 앞 24층 판독기, 풀 전체 Stage 1 + 5 fold (이 PC RTX 3060)

작성: S2 "실험 설계 v16-H5 (WSL)" (task task_cd7c73773d6c, dispatch ctx_2eecabd9cb5a, 상위 W팀장 = 이 PC Orca 코디네이터, 그 위 서버 S1), 2026-12-06.
위임: `out/orchestration/wsl/inbox/H5v16_llama8b_l24.md`(S1, 12-06 20시) + W팀장 추가 안내(백본 다시 받기, 멈춤 R1, 40시간). 카드 `analysis_v16/hypotheses_v16.md` "v16-H5".
**실행 전에 쓴 문서입니다. 5장(시간 규칙)·6장(멈춤)·9장(판정)의 숫자는 결과를 본 뒤 바꾸지 않습니다.** P0는 없습니다(위임: 사용자 U3·S8 R1).

## 1. 가설과 바꾸는 요소

- 가설: 기준 v16(4B + Qwen3-8B H3m 판독기 앙상블 + clean3 X, LB 0.619)에 **다른 계열(Llama) 판독기**를 더하면, 같은 Qwen 계열 판독기를 더할 때(H9, OOF +0.0026)보다 오류가 덜 겹쳐 앙상블 이득이 큽니다(S8 반성 3회 4장 1순위, 공개 앙상블에서 Llama 몫 약 +0.006).
- 우리 Llama는 예산 A(44,984행)에서만 쟀습니다(v14-H46 단독 fold 0 두 시드 0.5333). 예산 A는 큰 모델이 지는 구간이라 풀 전체 값은 모릅니다. 이번에 **풀 전체 230,950행 1 epoch + Stage 2 5 fold**로 잽니다.
- 기대(위임, 추정): 앙상블 안 +0.004 ~ +0.008. 문턱(+0.007) 언저리입니다.
- **외부 가중치: `meta-llama/Llama-3.1-8B` base 공식 원본(revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`)만.** LoRA·norm·머리는 우리 데이터로 처음부터 학습합니다. Instruct판·남의 어댑터·GGUF·남이 학습한 가중치·임베딩·모델 조각 없음(사용자 결정 12-03/04/05, `out/orchestration/user_decisions.md`). H46·H3m 가중치도 초기값으로 쓰지 않습니다. 유료 자원 없음.

## 2. 백본 (S2가 다시 받아 확인, `logs/s2_download.log`, `logs/s2_sha256.log`)

12-04 PC 정리 때 H46 사본이 지워져, 같은 revision을 다시 받았습니다(W팀장 확인: 이 PC HF 계정은 라이선스 동의됨).

| 항목 | 값 |
|---|---|
| 출처 | Hugging Face `meta-llama/Llama-3.1-8B` (Meta 공식, base, 게이트 모델) |
| revision | `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` (`snapshot_download(revision=…)`로 고정, `s2_download.py`) |
| 위치 | `/home/linux/jw/models/Llama-3.1-8B/` (저장소 밖). 받은 것: safetensors 4개·*.json·tokenizer*·LICENSE·USE_POLICY·README. `original/`(pth) 안 받음 |
| 받기 | 2026-12-06 19:27 ~ 19:31, 282.2초(`HF_HUB_DISABLE_XET=1`), 15GB. 받기 전 디스크 남은 공간 750GB |
| safetensors sha256 대조 (`logs/s2_sha256.log`, 19:56) | **4개 모두 H46 설계 2.1절 값과 같음**: 00001 `f8b9704a…058601b` (4,976,698,672B) · 00002 `c28b25e7…f313f0` (4,999,802,720B) · 00003 `d8e9504d…7d383` (4,915,916,176B) · 00004 `e4486f35…8405d` (1,168,138,808B) |
| 그 밖 파일 md5 (H46과 같음) | config.json `2131dc32d5494dd600afe4fd2bbed70c`, tokenizer.json `c78db1e4b2b306efca2b39555ee69106`, tokenizer_config.json `53cf4cf12df1da52a733f02170292cbd`, model.safetensors.index.json `b0f1d45ab1be77e4326454bebfaadc28` |
| 라이선스 | Llama 3.1 Community License 사본 `LICENSE`가 받은 폴더에 있음 |

## 3. 구조와 설정 (바뀌는 것 표, 결과 전에 커밋)

코드: `analysis_v15/H3_qwen8b_l24/train_h3.py`(H3m 풀 전체·5 fold 경로, 커밋 087401f 이후판)를 **복사**해 `analysis_v16/H5_llama8b_l24/train_h5.py`로 만들고, Llama 부분은 `analysis_v14/H46_llama_l24/train_h46.py`(앞 24층·깊이 풀링 8개·Llama 토크나이저)에서 가져옵니다. **원본 두 파일은 고치지 않습니다.** 바꾼 줄에 `H5:` 주석.

| 항목 | v14-H46 (Llama, 예산 A) | v15-H3m (Qwen3-8B L18A, 풀 전체) | **v16-H5** |
|---|---|---|---|
| 백본 | Llama-3.1-8B 32층 중 앞 24층 | Qwen3-8B-Base 36층 중 앞 18층 | **Llama-3.1-8B 32층 중 앞 24층** (`LlamaModel`, config `num_hidden_layers=24`) |
| 양자화 | nf4 (double quant, compute bf16), 임베딩 bf16 | 같음 | **같음** |
| 풀링 깊이 | [2, 4, 6, 8, 12, 16, 20, 24] | [2, 4, 6, 9, 12, 15, 18] | **[2, 4, 6, 8, 12, 16, 20, 24]** (깊이마다 LayerNorm + 평균) |
| 머리 | Linear(4,096 × 8 → 18), dropout 0.1 | Linear(4,096 × 7 → 18) | **Linear(4,096 × 8 → 18)**, dropout 0.1 |
| LoRA | r16·α32·dropout 0.05, q·k·v·o 96개 | r16·α32, q·k·v·o 72개 | **r16·α32·dropout 0.05, q·k·v·o 96개**, A·B fp32 |
| 학습 파라미터 (T2) | 10,878,994 | 8,241,170 | **10,878,994** = 425,984 × 24 + 8,192 × 8 + 4,096 × 8 × 18 + 18 |
| 입력 | BOS + 지문 384토큰, echo 없음 | echo: 접두 + 지문 + "\n\n" + 지문, 사본당 383토큰, 두 번째 사본만 풀링 | **echo**: BOS 128000 + 지문 + "\n\n" + 지문, 사본당 383토큰(토크나이저 `add_special_tokens=False`, BOS는 직접 붙임), **두 번째 사본만 풀링** |
| 패딩 | 128001 `<\|end_of_text\|>`, 오른쪽 | 151643, 오른쪽 | **128001, 오른쪽, attention_mask로 가림** |
| Stage 1 데이터 | 라벨당 2,500 표본 44,984행 | 풀 전체 230,950행 | **풀 전체 230,950행** (4장) |
| Stage 1 lr (머리 × 5) | 2e-4 | 2e-4 | **1e-4 (머리 5e-4)** (공개 묶음) |
| Stage 1 warmup + cosine | 5% (`n_steps // 20`) | 5% | **10% (`int(n_steps × 0.10)`, 풀 1 epoch면 2,886스텝)**, cosine은 그대로 끝에서 0 |
| Stage 1 epoch | 1 | 1 | **1** (28,869스텝 = ⌈230,950 / 8⌉, 실효 배치 8) |
| Stage 2 | fold 0 P0 + 1~4 | fold 0~4, 시드 42, 2 epoch, lr 5e-5, warmup 5% | **같음 (H3m)**: fold 0~4, 시드 42, 2 epoch, lr 5e-5, warmup 5%, test = fold 모델 5개 평균 |
| 손실·최적화 | CE label smoothing 0.05, AdamW wd 0.01, clip 1.0, 라벨 균형 가중치(Stage 1) | 같음 | **같음** |
| 정밀도·메모리 | bf16 autocast, GradScaler 없음, gradient checkpointing 켬, 상한 10.5GiB | 같음 | **같음** |
| fold | `analysis_v4/oof_v4.npz` `fold` | 같음 | **같음** |
| 곡선 | 10점 | 8점(12.5%마다), fold 0 540행 | **8점(12.5%마다), fold 0 540행, 기록만** (6장) |
| 멈춤 | 예산·건너뜀 | 40시간·건너뜀 1% | **발산일 때만 (6장)** + 40시간 규칙(5장) |
| 체크포인트 | 30분, Stage 1 끝에 지움 | 30분, 판정까지 남김 | **30분, 판정 입력까지 남김** (판정 뒤 삭제, 10장) |
| 이름 | tag v14h46 | tag v15h3, `out/v15/H3/` | **tag v16h5**, 작업 `out/v16/H5/run_main/`, 산출 `out/v16/H5/` |

- 탐침 후보는 H3m과 같습니다(P1 2×4 / P2 4×2 / P3 8×1 / P4 1×8, 모두 checkpointing 켬, 최대 10.0GiB 이하에서 s/스텝 최소, 5% 안 동률 P2 → P3 → P1 → P4).
- T2 기대값: model_type llama, hidden 4,096, 원래 층 32, 남긴 층 24, Linear4bit 168(24층 × 7), LoRA 96, 학습 파라미터 10,878,994, 누락 키 0, 남는 키 73(층 24~31 × 9 + lm_head; H46과 같음), sdpa.
- T5: train 잘린 지문 수(사본당 383), 첫 토큰 128000, 풀링 마스크가 두 번째 사본만(접두·첫 사본·구분·패딩 없음), 지문 안 128000·128001 개수(기록만), "\n\n" 구분 토큰 id(기록).
- 패키지: 새로 설치하지 않습니다(venv `/home/linux/jw/venv-ntl`: torch 2.15.0+cu132, transformers 5.24.1, bitsandbytes·accelerate는 H46이 설치). 더 필요하면 버전을 이 문서에 덧붙입니다.

## 4. 데이터 (H3m과 같은 행)

- Stage 1: Open Pool 고정판 `data/open-pool/ntl_open_pool.parquet`(md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`) 전체 231,036행에서 train 프롬프트 id 행 86개를 뺀 **230,950행**, 18라벨, 라벨 균형 가중치(행 수 / 라벨 수 / 그 라벨 행 수, 평균 1). 백본에서 새로 시작, 1 epoch.
- **행 대조(T3)**: 코드가 쓰는 행 md5 묶음(`ntl_lora_v16h5_stage1_rows.npz` md5·label 배열)이 H3m `out/v15/H3/run_main/ntl_lora_v15h3_stage1_rows.npz`와 **배열 그대로 같아야** 하고(순서·라벨 포함), 묶음 md5가 H3m 로그 값 `58d29eeda2a767fca6fe003c90a3df50`과 같아야 합니다. 다르면 학습 전에 멈춥니다.
- 배치 순서: 길이순 묶음 + seed 42 섞기(H3m 코드 그대로). 토크나이저가 달라 길이가 달라지므로 배치 순서 해시는 H3m과 다릅니다(기록만).
- Stage 2: train 2,699행, fold = `analysis_v4/oof_v4.npz` `fold`, fold 0~4, 시드 42. ids·y = `analysis_v10/oof_v10.npz`.

## 5. 탐침·시간·40시간 규칙 (결과 전 고정)

- 첫 단계 탐침(Stage 1 실제 길이, H3m 방식)으로 후보별 최대 메모리와 s/스텝을 재고 `run_main/probe.json`에 남깁니다.
- 예상 합계 = (Stage 1 × stage1_frac + Stage 2 5 fold + 예측·곡선) 탐침 값 × **r = 1.166**. r은 같은 기계·같은 echo 경로의 H3m 실측 비(Stage 1 실측 2.7379초/스텝 ÷ 탐침 P3 2.348초/스텝)입니다. P0가 없으므로 이 값을 씁니다.
- 사전 추정(판정과 무관, 추정): H3m L18A 실측 2.74초/스텝 × 층 24/18 × Llama FFN 14,336/12,288 일부 ≈ 3.7 ~ 4.0초/스텝 → Stage 1 29.7 ~ 32.1시간 + Stage 2 2.8 ~ 3.0시간 + 예측 0.4시간 ≈ **33 ~ 36시간**(위임 추정 30시간).
- **규칙 (GPU 승인 40시간)**:
  - (a) 예상 합계 ≤ 40시간 → `stage1_frac 1.0`(풀 전체)으로 시작.
  - (b) 예상 합계 > 40시간 → 코드가 **`stage1_frac 0.75`**(배치 순서의 앞 75% 갱신에서 Stage 1을 끝냄, warmup 10%·cosine은 줄인 스텝 수로 다시 잡아 끝 lr이 0)로 바꿔 다시 셈하고 계속합니다. 로그에 `H5 BUDGET 0.75` 줄. S2가 `H5v16_need_<시각>.md`(첫 줄 기본값 "Stage 1 앞 75%에서 멈추고 Stage 2")를 쓰고 W팀장에게 알립니다. GPU는 쉬지 않습니다.
  - (c) 0.75로도 > 40시간 → 학습을 시작하지 않고 멈춤(`== H5 FAIL ==`), S2가 `need`(기본값 "시작 안 함")를 씁니다.
  - (d) Stage 1 시간 예산 = 40 − (탐침 기준 Stage 2·예측 추정 + 0.5)시간(H3m 6.1-4(b)). 닿으면 체크포인트만 남기고 멈춤 → S2가 `need`(기본값 "닿은 자리까지의 체크포인트로 Stage 2를 하지 않음, 미결(예산 부족) 보고")를 씁니다.
- 탐침 값과 합계는 첫 `H5v16_curve_<시각>.md`(탐침·시간 추정)와 이 문서 끝 "실행 기록" 절에 S2가 적습니다(결과가 아니라 실행 정보라 커밋 뒤 덧붙여도 됨).

## 6. 곡선과 멈춤 (R1, 결과 전 고정)

- Stage 1 곡선: 스텝의 12.5%마다 8점(풀 1 epoch면 3,609 · 7,218 · 10,826 · 14,435 · 18,044 · 21,652 · 25,261 · 28,869), train fold 0 540행(Stage 1에 안 쓴 지문)의 검증 손실·BA(Stage-1만 fold 0 BA). `run_main/ntl_lora_v16h5_stage1_val.jsonl`. **곡선 값(BA)만으로는 멈추지 않습니다(기록만).**
- 참고로 같은 지점의 H3m 값을 함께 찍습니다(25% 손실 1.5186 / BA 0.4537, 50% 1.3625 / 0.4741, 75% 1.2325 / 0.5333, 끝 1.1614 / 0.5630).
- **발산일 때만 멈춤** (`== H5 DIVERGE STOP ==`, 종료 코드 6, 이어 하지 않음, 체크포인트 남김):
  - (a) 손실이 NaN·inf: 검증 손실이 NaN·inf이거나 검증 로짓에 NaN·inf 행이 있음. 또는 학습 마이크로 배치 손실이 비정상(NaN·inf)인 것이 **연속 20개**이거나 Stage 1 전체 마이크로 배치의 **1%** 를 넘음.
  - (b) 검증 손실 **두 점 연속 오름**(점 k−2 < k−1 < k).
  - (c) **50% 점(4) 검증 손실 > 25% 점(2)**.
  - H3m은 25% → 37.5%에서 한 번 올랐지만(1.5186 → 1.5505) 두 점 연속은 아니었습니다(멈추지 않는 모양).
- 멈추면 S3가 S2를 깨우고, S2가 W팀장에게 status "결정 요청: v16-H5 발산 멈춤"(첫 줄 기본값 "**멈춘 채로 둠, GPU 더 안 씀, 판정 입력 없음('발산')**")을 보냅니다.
- 25% 점(2)과 50% 점(4)이 찍히면 S3가 S2를 깨우고, S2가 `out/orchestration/wsl/outbox/H5v16_curve_<YYYYMMDD-HHMM>.md`(곡선 점, H3m 같은 점, 경과·남은 예상 시간, 멈춤 규칙 결과)를 씁니다.
- Stage 2 fold마다 epoch 1·2 끝 fold BA를 기록합니다.

## 7. 순서 (`train_h5.py --stage main`, `run_h5_gpu.sh`가 `nohup`, 같은 명령으로 이어 함)

0. CPU smoke(8장)가 통과한 커밋에서만 GPU를 띄웁니다.
1. 백본·토크나이저 읽기(T2), 풀·행 대조(T3), 탐침(5장), 40시간 규칙.
2. **Stage 1**: 230,950행 1 epoch(또는 5장 (b)의 앞 75%), lr 1e-4, warmup 10%, 30분마다 체크포인트 `run_main/ntl_lora_v16h5_stage1_ckpt.pt`(LoRA + 옵티마이저 + 일정 + 난수 + 누적 학습 초), 곡선 8점과 멈춤 점검. 끝나면 `run_main/ntl_lora_v16h5_stage1.pt` 저장, **체크포인트는 지우지 않음**. Stage-1만 fold 0 로짓 저장.
3. **Stage 2**: fold 0~4, 시드 42, 2 epoch, lr 5e-5. fold마다 `run_main/ntl_lora_v16h5_fold{k}_s42.pt`, `run_main/ntl_lora_v16h5_oof_fold{k}_s42.npz`(fold 행 로짓 + test 3행 로짓).
4. 합친 OOF: **`out/v16/H5/oof.npz`** — H3m `out/v15/H3/oof.npz`와 같은 키·모양: `oof` (2699, 18) fp32, `test` (3, 18)(fold 5개 평균), `y` int64, `fold` int64, `ids` U12, `test_ids`, `labels`(`analysis_v4/oof_v4.npz` 순서). 
5. 로그 `out/v16/H5/h5_gpu_main.log`(끝 표시 `== H5 MAIN GPU DONE ==`, 실패 `== H5 FAIL ==`), 점검 `out/v16/H5/h5_gpu_main.json`(T1~T8, 시간, 탐침, 곡선). 끊기면 같은 명령으로 이어 하고, 끊긴 시간은 GPU 사용 분에 넣지 않고 로그에 적습니다.

## 8. CPU smoke (코드 경로만, GPU 전)

작은 무작위 Llama(32층, hidden 64 정도, 실제 Llama-3.1-8B 토크나이저, smoke 안에서 seed 0으로 새로 만듦, 남의 가중치 아님)로 `train_h5.py`를 돌려 경로만 봅니다(숫자 의미 없음). 이 PC 자원 규칙 안(1~4스레드, < 4GiB, GPU 학습 전).

| 칸 | 보는 것 |
|---|---|
| A | 설정 줄(lr 1e-4·머리 5e-4, warmup = int(n × 0.10)), T2(작은 모델 식, LoRA 96, 깊이 8개), T5(첫 토큰 128000, 두 번째 사본만 풀링), T3 대조 경로(작은 행 수에서는 대조를 건너뛰되 경로가 도는지), 스텝 중간에서 끊고 체크포인트 저장 |
| B | 이어 하기 → Stage 1 끝, 체크포인트 남아 있음, 곡선 8점, Stage 2 fold 0~4, OOF 키·모양·dtype = H3m oof.npz, `== H5 MAIN GPU DONE ==` |
| C | 40시간 규칙: 가짜 s/스텝으로 (a) 1.0 그대로, (b) 0.75로 바뀌고 warmup·cosine이 줄인 스텝 수로 잡힘, (c) 멈춤 |
| D0 | 가짜 검증 손실 한 번 오르고 내림(H3m 모양) → 멈추지 않음 |
| D1 | 두 점 연속 오름 → `== H5 DIVERGE STOP ==` 종료 코드 6 |
| D2 | 50% 점 > 25% 점(한 번만 오름) → 멈춤 |
| D3 | 검증 손실 NaN → 멈춤 / D4 학습 손실 연속 20개 NaN → 멈춤 |

끝 표시 `### H5 SMOKE 통과`, 로그 `logs/smoke_cpu.log`. smoke 산출물은 `out/v16/H5/smoke/`(판정 뒤 삭제).

## 9. 판정 (결과 전 고정, 판정은 서버 S1)

- **판정 입력은 서버 S1의 E1 판독기 앙상블**(`analysis_v15/E1_reader_ensemble/run_e1.sh next`, 이 가설의 `out/v16/H5/oof.npz:oof`를 판독기 하나로 더함)입니다. 앙상블 nested와 같은 가중 값을 v16 규칙(`spec_v16.md`, spec_v15 "판정" 이어받음)에 댑니다: 채택 후보 SK Δ ≥ +0.007 이고 95% 구간 아래 끝 > 0, 묶음 후보 0 < Δ < +0.007(잡음 안), 기각 Δ ≤ 0. 이 PC는 E1을 돌리지 않습니다(clean3 X·H9 OOF가 이 PC에 없음).
- **단독 OOF가 낮아도 기각하지 않습니다**(위임). 단독 OOF는 H3m s42 0.6164와 나란히 보고만 합니다.
- **발산 멈춤**이면 판정 입력이 없고 "발산"으로 보고합니다(제안 없음, S1이 정함). 5장 (d)로 Stage 1을 못 끝내면 "미결(예산 부족)"입니다. 5장 (b)의 앞 75% 학습은 그대로 판정 입력을 냅니다(보고에 "Stage 1 75%"를 적음).
- 이 PC에서 내는 것(판정 입력 재료):
  1. 단독 OOF BA(2,699행), fold별 BA, Stage-1만 fold 0 BA, 곡선 8점(대 H3m).
  2. 참고(판정에 안 씀): `PY=/home/linux/jw/venv-ntl/bin/python; $PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch --cand H5=out/v16/H5/oof.npz:oof --mode replace --slot lora` → `logs/h5_eval_replace.log`. SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, 작은 묶음 경로 Δ, "판정 입력" 줄 원문(이 도구의 규칙 적용 줄은 v15 lora 교체 기준이라 참고)을 옮깁니다. 같은 자리 H3m 값(SK Δ +0.0052, 고침 140 / 망침 126, f 0.0986)과 나란히.
  3. 단독 1순위가 H3m(s42)과 다른 비율(오류 겹침, 기록만).
- `budget_ladder.md` 예산 B 표에 넣을 한 줄(S1 몫): `| Llama-3.1-8B base 앞 24층 nf4 LoRA attention, echo, lr 1e-4·warmup 10% (L24A-Llama) | <Stage-1만 fold 0> | <단독 fold 0> | <단독 OOF> | v16-H5 (PC) |`.

## 10. 산출물·삭제·보고

- **서버로 가져갈 것**(`out/v16/H5/`, S1이 `wsl_sync.sh`): `oof.npz`, `run_main/ntl_lora_v16h5_fold{0..4}_s42.pt`(어댑터 5개 = LoRA + norm + 머리), `run_main/ntl_lora_v16h5_oof_fold{k}_s42.npz`, `run_main/ntl_lora_v16h5_stage1.pt`, `run_main/ntl_lora_v16h5_stage1_val.jsonl`(곡선), `run_main/ntl_lora_v16h5_stage1only_fold0.npz`, `run_main/probe.json`, `h5_gpu_main.log`, `h5_gpu_main.json`. 경로와 md5를 result.md와 보고에 적습니다. 8B 몸통은 보내지 않습니다.
- **삭제(판정 입력 뒤, 승인 없이, 이 가설이 만든 것만)**: `run_main/ntl_lora_v16h5_stage1_ckpt.pt`(이어 하기), `out/v16/H5/smoke/`. 지우기 전에 읽는 작업이 없는지(ps·fuser) 봅니다. 경로·크기를 result.md "삭제함" 줄에. **발산 멈춤·미결이면 체크포인트를 남깁니다.**
- **지우지 않음**: 최종 가중치·OOF·로짓·로그·곡선·result.md, 백본 `/home/linux/jw/models/Llama-3.1-8B`·Qwen3 세 개, `out/v15/*`, 다른 가설 파일, `out/orchestration/wsl/inbox_hold/`(H6·H7 다시 시작 안 함).
- 문서: `analysis_v16/H5_llama8b_l24/result.md`, `EXPERIMENTS.md` "실험 16-H5"(존댓말, 짧은 문장, 표).
- 보고: outbox `H5v16_curve_*`(탐침·시간 추정, 25%, 50%), 필요 시 `H5v16_need_*`. 끝에 W팀장에게 worker_done(단독 OOF, 참고 Δ, 곡선, 커밋 해시, 받을 파일·md5, 삭제함, GPU 사용 분, budget_ladder 줄, 외부 가중치 줄 "meta-llama/Llama-3.1-8B base 공식 원본(rev d04e592b)만"). `verdict`·`idle`은 W팀장이 씁니다.

## 실행 기록 (실행 정보, 판정 기준과 무관; S2가 덧붙임)
- 2026-12-06 20:37:48 GPU 시작, 코드 git 08d7543(S3, CPU smoke 72개 통과 `logs/smoke_cpu.log`). 탐침 6.4분: P1 2×4 4.41GiB 4.395초/스텝 · P2 4×2 5.12GiB 3.994 · **P3 8×1 6.65GiB 3.274 (고름)** · P4 1×8 4.06GiB 5.107.
- 예상 합계(탐침 그대로) 29.08h(Stage 1 26.25 + Stage 2 2.46 + 예측 0.37) × r 1.166 = **33.90h ≤ 40h → 5장 (a), stage1_frac 1.0**. Stage 1 시간 예산 36.676h. T1~T7 True. outbox `H5v16_curve_20261206-2045.md`.
