# 실험 v15-R10 설계: 주 분기 백본을 Qwen3-Embedding-8B로 (예산 A, fold 0, 같은 예산 점)

T1 세션 "실험 v15-R10" (dispatch ctx_1b6cecf75e58, 상위 S1 ctx_e33261833b1a). 2026-12-05 작성.
이 문서는 결과 로그보다 먼저 커밋합니다. 결과가 나온 뒤 아래 기준을 바꾸지 않습니다. 제출은 없습니다.

## 1. 가설과 바꾸는 요소

한 줄: 앞 18층 깊이 풀링 LoRA 분류기의 백본을 `Qwen/Qwen3-8B-Base`에서 `Qwen/Qwen3-Embedding-8B`(같은 구조, 대조 학습된 가중치)로 바꾸면 같은 예산에서 단독 BA가 +0.02 이상 오른다.

| 항목 | 값 |
|---|---|
| 계열 | 주 분기(LoRA w 0.6) 백본 바꾸기. 닫힌 계열 표에서 안 닫힌 자리입니다 |
| 바꾸는 요소 (하나) | 백본 가중치: `Qwen/Qwen3-8B-Base` → `Qwen/Qwen3-Embedding-8B` |
| 그대로인 것 | 앞 18층, 깊이 풀링 [2, 4, 6, 9, 12, 15, 18], LoRA(q·k·v·o, r 16, α 32, dropout 0.05), echo 입력, max_len 384, 표본 풀(라벨당 2,500, seed 42, 44,984행), 라벨 균형 가중치, Stage 1 1 epoch lr 2e-4, Stage 2 2 epoch lr 5e-5(seed 42), 헤드 lr 5배, 마이크로 배치 1 × 누적 8, fp16 + GradScaler |
| 같은 예산 비교 대상 | `analysis_v15/budget_ladder.md` 1절 예산 A, Qwen3-8B-Base 앞 18층 LoRA(v12-H6): Stage 1만 fold 0 BA 0.5259, **Stage 2 fold 0 단독 BA 0.5630**. 4B는 0.5426. 대조군을 새로 학습하지 않습니다 |
| 기대 이득 | 같은 예산 8B-Base 대비 fold 0 단독 BA +0.02 이상(추정, 근거 없음: 문장 전체를 한 벡터로 모으도록 학습된 가중치가 풀링 분류기에 유리할 수 있다는 것뿐) |

## 2. 외부 가중치

| 칸 | 값 |
|---|---|
| 외부 가중치 | 베이스 사전학습 모델 `Qwen/Qwen3-Embedding-8B` (Qwen 공식 원본, 범용 임베딩 모델, 사용자 12-05 허용). 남이 대회 데이터로 학습한 판·어댑터 없음 |
| revision | `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` (Hugging Face API, 12-05 12:57 확인. author Qwen, 모델 카드 base_model `Qwen/Qwen3-8B-Base` finetune, license apache-2.0) |
| sha256 (HF LFS 기록) | `model-00001-of-00004.safetensors` `99b343597fe840706146144699a8b9188dd3387e43eb61faf0231b70b249d451` (4,900,037,024바이트) |
| | `model-00002-of-00004.safetensors` `dff635b0f6dbbaad2a2d633ef037ec0a39bc165cc1806c712fbd6fcbcb4526c0` (4,915,959,512) |
| | `model-00003-of-00004.safetensors` `30b1d4c53d84eb018f642cad7b373f0aabf79699872d8702c1f38577c0a59a2f` (4,983,067,656) |
| | `model-00004-of-00004.safetensors` `36cbc9c60375693629f25743c1e77ebb1724af58e671b2376463193c7fd21ef6` (335,570,376) |
| | `tokenizer.json` `83cdf8c3a34f68862319cb1810ee7b1e2c0a44e0864ae930194ddb76bb7feb8d` (md5 `6e52ac11b8f0b50381116624e3927fdd`), `config.json` md5 `d15508f5236bc6c634e1b79d6449115f` |
| 받는 곳 | Colab VM이 Hugging Face에서 직접 받습니다(약 15.1GB). 서버에는 토크나이저·config 등 작은 파일만 받았습니다(`out/v15/R10/tok/`, 18MB). VM에서 safetensors 4개의 sha256과 config·tokenizer md5가 위 값과 다르면 멈춥니다 |
| 우리 가중치 | 없음. LoRA·헤드는 무작위 초기값에서 우리 데이터(풀 표본 44,984행 → train)로 학습합니다 |

## 3. 입력을 Base 판과 같게 맞추기

config 비교(공식 파일): 두 모델 모두 `model_type qwen3`, hidden 4096, 36층, head 32 / kv 8, intermediate 12288. 다른 곳은 `vocab_size`(Base 151,936 / Embedding 151,665), `eos_token_id`(151643 / 151645), `max_position_embeddings`(32,768 / 40,960)뿐입니다.
체크포인트 키는 Embedding이 `layers.0.…`(접두 없음), Base가 `model.layers.0.…`입니다. `AutoModel`이 둘 다 읽습니다. 다만 학습 코드가 읽기 경고를 끄므로, VM에서 읽은 가중치가 파일 값과 같은지 따로 확인합니다(5절 T2b).

| 임베딩 모델의 관례 | Base 판 학습 코드가 하는 일 | 이 실험 |
|---|---|---|
| 토크나이저가 끝에 `<|endoftext|>`(151643)를 붙임(`tokenizer.json`의 post_processor, `add_special_tokens=True`일 때만) | `add_special_tokens=False`로 토크나이즈 | Base 판 그대로. EOS를 붙이지 않습니다 |
| 왼쪽 패딩 + 마지막 토큰(EOS) 풀링 | 토크나이저를 `padding_side="right"`로 읽고, 패딩은 `collate`가 직접 오른쪽에 채움. 풀링은 echo 둘째 사본 토큰의 평균(깊이 7개) | Base 판 그대로. 오른쪽 패딩, 평균 풀링 |
| 질의 앞에 `Instruct: …\nQuery:` 지시문 | 없음(지문 + 빈 줄 + 지문) | Base 판 그대로. 지시문 없음 |
| pad 토큰 | `<|endoftext|>` 151643 | 같음(두 토크나이저 모두 151643). 인과 주의 + 오른쪽 패딩이라 패딩 값은 풀링 자리에 닿지 않습니다 |

- 미리 본 것(서버, 12-05): 두 토크나이저의 vocab(151,643개)과 added_tokens(22개)가 같고, train 2,699 + test 3 지문의 토큰 id가 `add_special_tokens=False`에서 **모두 같습니다**(2,702 / 2,702). train 토큰 수 평균 146.80066691367173 / 중앙값 130 / 최대 381은 v15-H3 기록(`out/v15/H3/s2_feas.json`)과 같습니다. echo 구분자 `"\n\n"`도 둘 다 [271]입니다.
- CPU smoke가 Stage 1 표본 44,984행까지 넓혀 같은지 봅니다(5.1절). VM에서는 토큰 id 해시와 Stage 2 fold 0 배치 순서 해시(v12-H6 K2 원 로그 `57470f0cb9dc`)로 확인합니다(5.2절).
- 이렇게 하면 임베딩 모델을 "학습된 방식대로"(EOS 풀링) 쓰지 않습니다. 이 실험이 재는 것은 "같은 입력·같은 풀링에서 백본 가중치만 바꾼 효과"입니다. EOS 풀링 판은 다른 가설입니다.
- Stage 1의 LoRA A·헤드 초기값은 torch 기본 난수입니다(학습 노트북이 Stage 1 앞에서 torch 시드를 고정하지 않음, v12-H6도 같음). "seed 42"가 고정하는 것은 표본 풀, Stage 1 배치 순서, fold, Stage 2 배치 순서·dropout입니다. 고치지 않습니다(바꾸는 것 하나).

## 4. 데이터·예산·코드

| 항목 | 값 |
|---|---|
| Stage 1 | Open Pool 고정판(`data/open-pool/ntl_open_pool.parquet`, md5 `10d1c13b5a9f9a8c3c2cf64a1d4508b8`)에서 라벨당 2,500 표본(seed 42), train 프롬프트 행 제외 → 44,984행. 1 epoch, 5,623스텝. 지문 md5 목록이 v12-H6 K1의 `out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz`와 같아야 합니다 |
| Stage 2 | 대회 train, fold 0만(커널 분할 `analysis_v4/oof_v4.npz`의 fold, 학습 2,159행 → 540스텝, 검증 540행). seed 42 |
| 만들지 않는 것 | fold 1~4, 전체 학습 모델, test 로짓(원 코드가 fold 조각에 넣는 공개 test 3행 로짓은 쓰지 않음) |
| 배치 설정 | 마이크로 배치 1 × 누적 8, checkpointing 끔(v12-H6 탐침이 고른 P2). 탐침을 다시 돌리지 않고 이 값을 고정합니다(다시 돌리면 Colab에서 다른 후보를 고를 수 있어 배치가 달라짐). 이어 하기와 Stage 2는 v12-H6의 `probe.json`(md5 `5139f6ab6583592ec85252278bc67b74`)을 읽습니다 |
| 중간 점검 | Stage 1 스텝의 10%마다 train fold 0 540행 검증 손실·BA 10점(v12-H6와 같은 자리). Stage 2 fold 0은 끝 BA 1점(v12-H6 K2와 같은 코드 경로를 지키려고 fold 안 점검을 넣지 않음) |

| 파일 | 내용 |
|---|---|
| `make_r10_run.py` | `analysis_v12/H6_qwen8b_lora/make_h6_run.py`(stage1·stage2 모드)와 `analysis_v15/R3_8b_seed/make_r3_run.py`(Colab 한 장)를 복사해 고친 것. 학습 노트북 `name_that_llm_v12_H6.ipynb` → 실행 사본 S1(Stage 1)·S2(Stage 2 fold 0). 원본은 고치지 않습니다 |
| `prep_r10.py`, `r10_expect.json` | 서버에서 Base 토크나이저로 계산한 기대값(Stage 1 표본 md5, 토큰 id 해시). 실행 사본에 넣어 VM에서 비교합니다 |
| `colab/` | `analysis_v15/R3_8b_seed/colab/`을 복사해 경로·세션 이름(`ntl-v15r10`)·받는 파일(Stage 1 체크포인트)을 고친 것 |
| `smoke_cpu.py`, `run_smoke.sh` | CPU 점검(작은 가짜 Qwen3 + 실제 두 토크나이저) |
| `r10_verdict.py`, `run_eval.sh` | 곡선·띠 계산과 공용 도구 `tools/eval/ntl_eval.py` 실행. 블렌드·게이트·Sinkhorn·bootstrap은 새로 쓰지 않습니다 |

실행 사본에서 학습 노트북과 다른 곳(모두 "실행 사본 전용" 주석). 학습 식(`train_stage`, 손실, 옵티마이저, 스케줄, 배치 만들기, 풀링)은 고치지 않습니다.

1. 맨 앞 셀: Colab 경로, 베이스 받기(revision 고정)와 sha256 확인, `NTL_CFG`(태그 `v15r10_qemb8b`, 배치 1 × 8, 탐침 끔, `stage1_ckpt_min` 30).
2. fold 분할: 커널 분할을 그대로 씀(v12-H6 K1·K2와 같은 줄).
3. `check_backbone_config` 뒤에 읽은 가중치 확인(T2b)을 더함. `build_classifier`를 감싸는 한 겹입니다.
4. S1: 시작 셀에서 Stage 1 시간 예산을 `NTL_STOP_AT`(VM 시작 + 3.7시간) − 10분까지로 맞춥니다. 예산에 닿으면 원 코드가 갱신 경계에서 체크포인트를 저장하고 멈춥니다("== R10 STAGE1 STOP =="). 다음 VM이 받아 둔 체크포인트에서 이어 합니다(원 코드의 이어 하기).
5. S2: Stage 2 fold 0을 시작하기 전에 `NTL_STOP_AT`까지 36분보다 적게 남았으면 멈춥니다("== R10 STOP ==").

## 5. 점검

### 5.1 CPU smoke (서버, 작은 가짜 Qwen3, expq cpu 작업)

실제 8B(앞 18층 fp32 약 16GB)는 이 서버에서 돌릴 수 없습니다. 모델은 `out/v12/H4/cpu_check/tiny_qwen3`(18층, hidden 32)이고 토크나이저만 실제 것을 씁니다.

| 점검 | 통과 조건 |
|---|---|
| 토크나이저 | Stage 1 표본 44,984행 + train 2,699행의 echo 뒤 토큰 id가 Base 토크나이저(revision 49e3418f, md5 `3f99a313…`)와 Embedding 토크나이저에서 모두 같음. 실행 사본의 `tokenize_all`로 계산 |
| Stage 1 표본 | 44,984행, 지문 md5 목록 = v12-H6 K1 `stage1_rows.npz`, 라벨별 2,496 ~ 2,500 |
| S1 멈춤·이어 하기 | 시간 예산에 닿으면 체크포인트 저장 + "== R10 STAGE1 STOP ==", 다시 돌리면 그 스텝에서 이어 감, 끝나면 Stage 1 가중치 + "== R10 STAGE1 DONE ==", 검증 점 10개가 jsonl에 있음 |
| S2 | Stage 1 가중치를 읽고 fold 0만 540스텝 스케줄로 학습, 조각 `…_oof_fold0.npz`(540 × 18, ids·y = oof_v10의 fold 0 행), fold 1~4·full 파일 없음, "== R10 STAGE2 DONE ==" |
| 잘못된 입력 | 베이스 config가 8B가 아니거나 표본 md5·토큰 해시가 기대값과 다르면 시작 셀에서 멈춤 |
| 평가 경로 | 작은 모델의 fold 0 조각으로 `r10_verdict.py`와 `ntl_eval.py`(replace·add)가 끝까지 돌고 "R10 판정 입력" 줄이 나옴 |

배치 순서 해시는 이 서버(aarch64)에서 x86 원 로그와 같을 수 없습니다(v15-R3 design 5.1 개정: `np.argsort`의 같은 길이 순서). 그래서 서버에서는 토큰 id가 같은지를 보고, 원 로그와의 해시 비교는 VM에서 합니다.

### 5.2 VM 점검 (실행 사본 안, 어긋나면 "== R10 FAIL =="로 멈춤)

| 점검 | 내용 |
|---|---|
| T0 | safetensors 4개 sha256, config·tokenizer md5 = 2절 값 |
| T2 | `T2 백본 config: hidden_size 4096 / num_hidden_layers 36 / 남긴 층 18 / LoRA 층 72` |
| T2b | 읽은 trunk 파라미터(임베딩 + 18층) 이름이 모두 safetensors에 있고, 표본 텐서 8개(임베딩, 0·9·17층의 q·v·o·MLP·정규화)가 파일 값과 같음(fp16으로 바꾼 값 비교). 무작위 초기화로 조용히 넘어가는 일을 막습니다 |
| T3 | Stage 1 표본 44,984행의 지문 md5 = v12-H6 K1 기록 |
| T5 | Stage 1 표본과 train의 토큰 id 해시 = 서버에서 Base 토크나이저로 계산한 값(`r10_expect.json`) |
| T6 (S2) | Stage 2 fold 0 첫 epoch 배치 순서 해시(seed 42, 마이크로 배치 1) = v12-H6 K2 원 로그 `57470f0cb9dc` |

Stage 1의 GPU 재현 점검(R3의 REF42 같은 것)은 없습니다. 백본이 달라 맞춰 볼 손실이 없습니다. 대신 첫 갱신 LoRA B grad norm > 0, 비정상 손실 건너뜀 0회, 검증 손실이 내려가는지를 로그로 봅니다.

## 6. 실행 (Colab T4)

| 항목 | 값 |
|---|---|
| 경로 | S4(`ctx_ea59e09f0ee3`)에 요청 + `out/orchestration/requests.md`. 세션 이름 `ntl-v15r10`. R8이 끝난 뒤 순차. `pgv4-*`는 건드리지 않습니다 |
| 체인 | VM 1 `S1,S2`(S1이 STOP으로 멈춤) → VM 2 `S1,S2`(체크포인트에서 이어 함). `STOP_H` 3.7 |
| 시간 근거 | v12-H6 K1(Kaggle T4, 같은 구조·같은 배치 설정) Stage 1 5,623스텝 **326.3분**(검증 10번 × 1.5분 포함), K2 fold 하나 29.2 ~ 29.6분. Colab T4는 같은 속도입니다(v15-R3 fold 28.8 ~ 29.2분) |
| 시간 추정 | VM 준비(올리기 3분 + 베이스 15.1GB 받기·sha256 약 10분 + 읽기 2분) 15분 × 2, Stage 1 326분 + 끝 fold 0 BA 2분, S2 34분(읽기 2 + 학습 29 + OOF 3). VM 1 약 3.7시간(Stage 1 약 61%, 3,430스텝쯤), VM 2 약 3.0시간. **합 약 6.6시간(추정)** |
| GPU 승인 | Colab GPU 합 6.5시간(S1 msg_b612fa5780b8, 원 스펙의 4시간에서 늘림). **7.0시간을 넘을 것 같으면 멈추고 다시 결정 요청** |
| 서버로 받기 | Stage 1 체크포인트(30분마다 + 멈출 때, 약 100MB), 검증 점 jsonl, Stage 1 가중치, fold 0 가중치·조각, 로그 → `out/v15/R10/` |
| CPU | prep 약 2분(직접), smoke(expq, 1코어, 약 10분 추정), 평가 약 2분(직접) |
| 디스크 | 서버 85%(남은 31GB). 서버에 더하는 것 약 0.3GB(체크포인트 100MB, Stage 1·fold 0 가중치 33MB씩, 풀 사본 없음) |

## 7. 평가와 미리 적는 해석 (P0)

판정 값: **Stage 2 fold 0 단독 BA**(fold 0 검증 540행, 블렌드·게이트 전, 로그의 `fold 0: LoRA BA` 줄 = 조각의 로짓으로 다시 계산한 값).

| 띠 | 조건 | 해석 |
|---|---|---|
| **P0 통과** | BA ≥ **0.5830** (= 8B-Base 0.5630 + 0.02) | "풀 전체 후보". S1이 WSL 다음 긴 학습(H3m 방식)으로 올릴지 정합니다 |
| 못 가림 | 0.5430 < BA < 0.5830 | "같은 예산 8B-Base와 못 가림". 멈춤 |
| **기각** | BA ≤ **0.5430** (= 0.5630 − 0.02) | "기각"(Base보다 낮음) |
| 미결 표시 | Stage 1 곡선 마지막 1/4 오름폭 > 0.02 | 위 띠와 **함께** "미결(예산 부족)"이라고 적습니다. 띠 문장은 바꾸지 않습니다 |

- fold 0 540행에서 BA 한 점의 SD는 약 0.02입니다(`budget_ladder.md` 머리말, 추정). 시드 하나, fold 하나입니다.
- **오름폭 정의**: Stage 1 검증 곡선(Stage 1만 fold 0 540행 BA, 10%마다 10점)에서 **100% 점 BA − 75% 자리 BA**, 75% 자리 BA = (70% 점 + 80% 점) ÷ 2. 같은 정의로 8B-Base 곡선은 0.5259 − (0.4889 + 0.4981) ÷ 2 = **+0.0324**입니다. 1 epoch cosine 스케줄에서는 Base도 0.02를 넘으므로 이 표시는 켜질 가능성이 높습니다(추정). 그래서 Base 곡선과의 점별 차이(10점)와 오름폭 차이를 같이 보고합니다.
- 이어 하기로 같은 스텝의 검증 점이 두 번 적히면 뒤에 적힌 값(끝까지 이어진 학습의 값)을 씁니다.
- 참고 보고(판정에 안 씀): Stage 1만 fold 0 BA(Base 0.5259 / 끝 0.5241), fold 0 행만 넣은 `ntl_eval.py --mode replace --slot lora`와 `--mode add --take lora --w 0.1,0.2,0.3`의 SK Δ·95% 구간·고침·망침·f·작은 묶음 경로 Δ. 같은 도구에 v12-H6 8B-Base fold 0 행을 넣은 값을 옆에 적습니다. fold 0 한 곳이고 풀 전체로 학습한 v9 자리와의 비교라 예산이 다릅니다(불리한 비교).
- 채택 틀(SK Δ ≥ +0.007 등)은 이 P0에 쓰지 않습니다. P0 통과 뒤 풀 전체 학습(T2)의 판정에 씁니다.
- 판정은 S1이 합니다. 이 세션은 띠 문장과 숫자, "R10 판정 입력" 줄을 냅니다. 제출은 없습니다.

```bash
bash analysis_v15/R10_qemb8b/run_eval.sh   # r10_verdict.py + ntl_eval.py 4번, 로그 analysis_v15/R10_qemb8b/logs/
```

## 8. 삭제 (판정 입력이 나온 뒤)

| 지우는 것 | 남기는 것 |
|---|---|
| Stage 1 체크포인트 `out/v15/R10/ntl_lora_v15r10_qemb8b_stage1_ckpt.pt`(띠가 통과·못 가림·기각이고 미결 표시가 꺼졌을 때), smoke 폴더 `out/v15/R10/smoke/`, 작업 폴더 `out/v15/R10/work/`, fetcher 임시 폴더 `out/v15/R10/.tmp/` | Stage 1 가중치, fold 0 가중치, fold 0 조각 npz, 검증 점 jsonl, 로그(`S1.log`, `S2.log`, `vmlogs/`), 실행된 노트북, 토크나이저·config(`out/v15/R10/tok/`, 18MB), result.md |

Stage 1이 끝나면 원 코드가 VM의 체크포인트를 지웁니다. 서버에 받아 둔 사본은 위 규칙대로 지웁니다. 미결 표시가 켜지면 Stage 1 가중치가 이어 학습의 시작점이므로 그대로 남기고, 서버의 체크포인트 사본은 끝난 Stage 1과 같은 내용이라 지웁니다.
지운 경로와 크기는 result.md "삭제함" 줄에 적습니다.

## 9. 실행 전 덧붙임 (12-05 13시, GPU 실행 전, 결과 없음. 7절의 띠와 정의는 그대로)

- **준비 결과**(`logs/prep_r10.log`, `r10_expect.json`): Stage 1 표본 44,984행의 지문 md5·라벨이 v12-H6 K1 기록과 같습니다. 토큰 id는 Base 토크나이저와 Embedding 토크나이저에서 Stage 1 표본 44,984행, train 2,699행 **모두 같습니다**(echo 뒤 토큰 수 합 13,049,288 / 795,129, 최대 769 / 763. 769는 v12-H6 K1 로그의 "echo 뒤 최대 769토큰"과 같음). pad 토큰 id는 둘 다 151643입니다.
- **T6을 S1 시작 셀에서도 봅니다**(5.2절 표에는 S2만 적었음). Stage 1 약 5.4시간을 쓰기 전에 Stage 2 입력이 Base 판과 같은지 확인하려는 것입니다. 어긋나면 Stage 1을 시작하지 않습니다.
- **VM 2의 멈춤 시각**: `STOP_H` = min(3.7, 7.0 − VM 1 GPU 시간 − 0.05). VM 1이 3.7시간이면 3.25입니다. GPU 합이 7.0시간을 넘지 않게 하려는 것입니다(S1 msg_b612fa5780b8). VM 2가 그 안에 못 끝내면 새 VM을 잡지 않고 S1에 다시 결정 요청을 냅니다.
- VM을 바꿀 때 앞 VM의 로그는 `out/v15/R10/vmlogs/*_vm<N>.*`로 옮깁니다(새 VM의 `S1.log`가 덮어쓰지 않게).
- 준비 스크립트(`prep_r10.py`)는 직접 돌렸습니다. 1.1분이었지만 최대 메모리가 1.75GB로 "1GB 아래" 규칙을 넘었습니다(풀 23만 행을 읽음). expq로 냈어야 했습니다. CPU smoke는 expq로 냈습니다.
- **CPU smoke 결과**(expq `v15_r10_smoke_cpu-2`, 11.6분, `logs/smoke_cpu.log`): **50개 PASS, FAIL 0**. 실제 설정의 시작 셀(T3·T5·T6, 5,623스텝), T2b(작은 모델에서 통과, 가중치 하나를 바꾸면 멈춤), S1 멈춤(4/45스텝에서 체크포인트) → 이어 하기 → 끝, 검증 점 10개, S2 fold 0 조각(540 × 18), 멈춤 표시, 잘못된 입력 네 가지, 평가 경로(`run_eval.sh`)를 봤습니다. 평가 경로의 참고값: 같은 540행에서 8B-Base 단독 BA 0.5630(다시 계산), 8B-Base fold 0 교체 SK Δ −0.0241(고침 29 / 망침 42, f 0.1315), 더하기 nested +0.0037(고침 12 / 망침 10).
- 첫 smoke(`v15_r10_smoke_cpu`, T6을 S1로 옮기기 전 판)는 48개 PASS로 끝났지만 expq 표에는 failed로 남았습니다. 끝난 직후 제가 로그를 `logs/smoke_cpu_try1_before_t6_move.log`로 옮기고 산출물 폴더를 지워서 expq가 끝 표시와 산출물을 찾지 못한 것입니다(실행 실패가 아님).
