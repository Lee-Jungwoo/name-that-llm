# v20-H1 설계: K2 어댑터를 A에 넣는 판(AK2) + K2b(새 풀 N 20k) 미리 빌드 (CPU만, GPU 0, 제출 없음)

작성: T1 "실험 v20-H1" (task_a716f36da08c, dispatch ctx_2d6afaa7bf8f), 2026-12-10 04:3x KST.
근거: S8 반성 17회 3.3(`out/orchestration/reflection_20261210-0420.md`), v20-T design(`analysis_v20/T_train_path/design.md` 7·9·10장, 읽기만).
비교 기준 줄: v20 = Av20c(`ntl-v19-h3-av20c` v1, LB 0.729). 외부 가중치: 이 카드가 새로 쓰는 것 없음(K2는 v20-T 2.1 표, GSQ는 아래 1장 표).

## 1. 구조 확인 — A의 27B 칸(GSQ-27B)과 K2는 **다릅니다**

출처: Av20c 노트북 셀 16(`gsq_infer_model.py`)·19(`adapter.py`)·20(`gsq_infer.py`)·23(`infer.py` 568 ~ 587행)·26(MODELS·`--gsq_*`)·8(`GSQ_ASSETS = LB_ROOT`),
입력 데이터셋 `lightningv08/ntl-olmo2-native24-final-inference-assets`의 `gsq120k-trained/gsq120k-inference/gsq/final.json`·`COMPLETE.json`(12-10 04:23 KST에 두 파일만 받아 읽음, 커밋 안 함),
K2 쪽은 `analysis_v19/H2_D/d27b.py`·`analysis_v20/T_train_path/t27b.py`.

| 항목 | A의 27B 칸 (GSQ-27B) | K2 (Run 6A-closest → v20t) | 같음? |
|---|---|---|---|
| 몸통 | Qwen3.8-27B **GSQ 3비트**(compressed-tensors pack-quantized, group 128, 임베딩 4비트 group 64), `gsq3-base/qwen38-27b-gsq3` 3샤드 11.8GB | Qwen3.8-27B **NF4**(bitsandbytes), `nischaydnk/ntl-27b-nf4-shard1~4` 15.1GB | **다름** |
| 원 모델 판 | `source_revision` b5ce0b76… | HF rev 37561816 config(takasuh168 `base/`) | 다름(추정: 같은 계열, 다른 저장 판) |
| LoRA 자리 | r16 α32, **끝 8층(56 ~ 63)만**, `GSQLinear`/`DenseFrozenLinear` 안의 `lora_A/B` | r16 α32, **64층 모두**(attention·linear attention·MLP, PEFT 키), fp32 훅 | **다름** |
| 머리 | 깊이 8곳(8, 16, …, 64) 평균 풀링 → LayerNorm 8개 → 40,960차원 → `plain`·`centered` Linear(40960, 18) 두 개 | **마지막 진짜 토큰** 은닉(5,120) → `score` Linear(5120, 18) 하나 | **다름** |
| 입력 | 글 전체(자르지 않음) + 분류 토큰 248044, 길이 8 배수 채움 | max 512토큰, 마지막 진짜 토큰 | 다름 |
| 라벨 순서 | 18개 알파벳 순(`final.json labels`) | 18개 알파벳 순(`d27b.LABELS`) | 같음 |
| 무게 파일 키 | `backbone.layers.56….lora_A` 등, `load_final`이 `complete["status"] == "TRAINED_FULLTEXT_GSQ3_PUBLIC119899_OFFICIAL2_EPOCHS"`, `rows_seen`, `contract_hash`, `lora_target_layer_indices == 56..63`를 assert | `base_model.model.model.layers.*.lora_A.weight`, `base_model.model.score.weight` | **다름** |
| 학습 데이터 | 공개 외부 119,899행 + 공식 2,699행 **2 epoch**(`official_holdout_rows 0`, `official_OOF_available false`) | closest-fold0(fold 0 안 봄) + 새 풀 8,000 + 공식 off14 2,285 | 다름 |
| 칸 시간 | 2장 데이터 병렬, 상한 5,400 s, 시작이 RUN_LIMIT − 9,000 s(= 4.5h) 넘으면 **건너뜀**, 일치 < 0.30이면 안 씀 | 2장 층 나눔, 0.645 ~ 0.859 s/행 | 다름 |

- **결론: 같은 몸통도, 같은 어댑터 구조도 아닙니다.** K2 어댑터는 GSQ 칸의 `load_final`·`GSQClassifier`에 들어가지 않습니다(키·층·머리·양자화가 모두 다름). 그래서 **"칸 바꾸기" 판 `kernel_AK2`는 만들지 않습니다.** K2를 A에 넣으려면 d27b 판독기 칸을 새로 더하는 것이고, 그것은 D″ 계열(블렌드)입니다. R47에 따라 **블렌드 판도 짓지 않습니다.**
- 참고: A의 실제 채점 실행에서 GSQ 칸이 도는지도 확실하지 않습니다. v19-H8 셈(속도 a 기준점)으로는 판독기 끝이 4.5h를 넘어 **이미 건너뜁니다**(H8 design 표 ③). 그러면 몫 0.0325 칸은 A 출력에 0입니다.

### 1.1 R47 길: "K2 단독 fold 0 BA > A 27B 칸의 같은 행 BA"를 재는 방법

- **같은 행**: v20-T P0 평가 fold = 확인된 23프롬프트 414행(`t27b` CONFIG `fold0_prompts`, 라벨당 23행). K2 쪽 값은 K2 P0 끝의 `k2_fold0_v20t.npz`(EMA 가중치, 정직한 OOF)입니다.
- **A 27B 칸 쪽 값**: GSQ는 공식 2,699행을 **모두** 2 epoch 학습했습니다(`official_holdout_rows 0`, `official_OOF_available false`). 그래서 공개된 OOF가 없고, 같은 414행 점수는 **학습 안 점수(위로 치우침)**입니다.
- **판정 방향(결과 전 고정)**: 치우침이 GSQ에 유리하므로 비교는 **보수적**입니다.
  - K2 정직 BA > GSQ 학습 안 BA(같은 414행): K2가 낫다고 봅니다 → LB 길을 엽니다(R47). 무엇을 낼지는 S1이 정합니다(이 카드는 블렌드 판을 짓지 않음).
  - K2 정직 BA ≤ GSQ 학습 안 BA: **판단 불가**로 적고 LB 길을 열지 않습니다. 기각으로 쓰지 않습니다.
  - 같은 행에서 `tools/eval/ntl_eval.py`로 두 npz를 짝 비교(프롬프트 단위 bootstrap 95% 구간)합니다. 단독 BA Δ와 구간을 그대로 적습니다.
- **GSQ 414행 점수를 얻는 길**: Kaggle 커널 하나(약 0.3h GPU, 추정). Av20c 셀 16 ~ 21(`gsq_infer_model.py`·`gsq_infer_layers.py`·`delta_turing.py`·`adapter.py`·`gsq_infer.py`·`gsq_stage.py`)을 바이트 그대로 쓰고, 입력은 대회 + `lightningv08/ntl-olmo2-native24-final-inference-assets` 둘입니다. 414행을 parquet로 써서 `gsq_stage.run`(그룹 = prompt_id)으로 채점한 뒤 확률·plain 로짓 npz를 냅니다.
  - 시간: A에서 GSQ 상한 5,400 s / 시험 약 4,000행 → 2장 합 ≤ 1.35 s/행 → 414행 ≤ 0.16h. 3샤드 11.8GB 지역 복사 약 0.1h(추정). 합 **≤ 0.3h**입니다.
  - 이 카드에서는 **빌드만** 합니다(`kernel_gsqf0`, 5장). 내는 것은 K2 P0 결과 뒤 S1이 정합니다.
- **A 시간 장부(R43)**: 이 카드가 A 위 판을 만들지 않으므로 장부는 바뀌지 않습니다(S10 6.7h, V1 창 2.10h, V1 덮개 24.6%, v20-T design 7.4 표 첫 줄 그대로).

## 2. K2b — 새 풀 N = 8,000 → 20,000

### 2.1 가설과 바꾸는 요소
- **가설 한 줄**: K2(새 풀 8,000) P0가 PASS하면, 같은 거름 규칙으로 새 풀 행을 12,000 더(합 20,000) 보면 fold 0 BA가 더 오른다(공개 근거: 27B fold 0은 생성 데이터 29k에서 0.596, 약 250k에서 0.711 — 토론 764822).
- **바꾸는 요소 하나**: 새 풀 단계의 행 수(8,000 → 20,000). 하이퍼파라미터·코드(`t27b.py` 바이트 그대로)·fold 0 정의·공식 단계는 K2와 같습니다.
- **외부 가중치**: K2와 같음(v20-T design 2.1). 새 행은 Open Pool Kaggle 판 22(`crtproduction/name-that-llm-open-pool`, CC BY-SA 4.0)의 행이며, 행마다 `source_dataset`·`source_license`를 둡니다.

### 2.2 행 목록 `rows_k2b.parquet` (20,000행)
- **앞 8,000행 = K2 행 목록 그대로**: `order` 0 ~ 7,999는 `rows_v20t.parquet`(md5 `51b4b2fa…`, ids md5 `0dd32bbc…`)의 행·순서와 바이트 같은 값입니다(빌드 때 assert).
- **뒤 12,000행(`order` 8,000 ~ 19,999)**: 앞 8,000행을 뺀 나머지에서 `rows_v20t.py`와 **같은 거름**(`clean()`을 import해 그대로 씀: kb_proxy·near_train_prompt 뺌, max_sim·max_cos ≤ 0.35, 공식 글 같은 행 뺌, 중복 글 뺌, kimi-k3는 reasoning만)과 **같은 고르기 규칙을 2.5배로** 키워 고릅니다.
  - 새 행 7,500: panels(prvsiyan extended)를 라벨당 누적 140(= 56 × 2.5)까지 먼저 채움 → 나머지를 GPT·Claude 10라벨에 water-filling, 라벨당 누적 상한 1,500(= 600 × 2.5).
  - 다시 보기 4,500: 판 20 행에서 라벨당 250.
  - 합 20,000 = 새 12,500 + 다시 보기 7,500(비율 62.5 : 37.5, K2와 같음).
  - 라벨 안 표본은 `match_weight` 비례, 난수 시드 20000(K2의 시드 0 흐름과 따로).
  - 뒤 12,000행 안의 순서는 같은 rng로 섞습니다(학습 순서는 어차피 `plan_updates`가 시드로 다시 섞음).
- 거름 뒤 새 행 가용(12-10 04:3x 실측, 글 열 없이 셈): GPT·Claude 라벨당 7,732 ~ 10,482, panels 라벨당 76 ~ 254, gpt-5.5 250(이미 K2에서 모두 씀). 상한에 걸리는 라벨이 없습니다(추정).
- 파일: `rows_k2b.parquet`(열은 K2와 같음: order, id, text, model, part, source_dataset, source_license), `rows_k2b_summary.json`(md5·라벨·출처·라이선스). 우리 비공개 데이터셋 **`blkbeansoymilk/ntl-v20t-data` 새 판**에 **새 파일로 더합니다**. 기존 `rows_v20t.parquet`·`folds_cand.csv`는 바이트 그대로 둡니다(K2-s1·s2는 붙일 때 최신 판을 읽으므로 이것이 필수, 업로드 뒤 md5로 확인).

### 2.3 K2b 커널 — 기본은 "K2 이어 가기"
| 판 | 시작점 | 학습 행 | 쓰는 때 |
|---|---|---|---|
| **K2b-c (기본)** | K2의 `ckpt_pool`(새 풀 8,000 끝) | 뒤 12,000행(order ≥ 8,000) 1 epoch → 공식 off14 2,285 1 epoch(EMA 0.95) → fold 0 414행 평가 | K2 P0 PASS 뒤 바로 |
| K2b-f (예비) | closest-fold0 | 20,000행 전부 1 epoch → off14 → 평가 | 주 쿼터가 남을 때만(아래 셈으로 30h 밖) |

- 코드: `t27b.py`·`d27b.py`를 **바이트 그대로** 노트북에 쓰고, 작은 실행기 `k2b_launch.py`가 행 파일만 바꿉니다. 실행기는 `/kaggle/working/k2b_data/rows_v20t.parquet`에 고른 행(K2b-c는 order ≥ 8,000)을 쓰고 `t27b.find_data`를 그 폴더로 돌린 뒤 `t27b.main(["train", "--config", …])`을 부릅니다. t27b 안의 다른 길(모델 올리기·체크포인트·평가)은 그대로입니다.
- 세션: 8.3h 자체 저장·종료(K2와 같음). `ntl-v20-h1-k2b-s1`은 K2의 `ckpt_pool`을 낸 K2 세션을 `kernel_sources`로 붙이고 `resume: false`, `start_adapter: "ckpt_pool"`입니다. `-s2`는 `-s1`을 붙여 `state.pt`에서 이어 갑니다.
- 단계: `pool2`(eff 32, LR 5e-5 / 머리 1.5e-4, 곡선 4번, `save_as: ckpt_pool`) → `off14`(eff 16, LR 2.5e-5 / 머리 1e-4, EMA 0.95). K2와 같은 값입니다. 새 단계라 warmup·cosine이 다시 시작합니다(그대로 둠).
- 입력: 대회 1 + `lightningv08/ntl-olmo2-native24-final-inference-assets`(휠) + `blkbeansoymilk/ntl-27b-run6a-bundle` + `blkbeansoymilk/ntl-v20t-data` + 앞 세션 1 = **5개**(≤ 50).
- **내지 않습니다.** 내기 직전에 `build_k2b.py`를 다시 돌려 최신 `t27b.py` 바이트를 넣습니다(v20-T가 t27b를 고칠 수 있음). K2 `ckpt_pool`이 s2가 아닌 다른 슬러그(R45 새 슬러그 등)에서 나오면 `--pool-src <슬러그>`로 다시 빌드합니다.
- K2b-fin(P0 PASS 뒤): K2b의 `ckpt_pool` → 공식 2,699 1 epoch → `final_adapter`. v20-T의 K2-fin과 같은 틀이며, 이 카드에서는 요청서 틀만 적습니다(5장).

### 2.4 시간 셈 (r = 3.251 s/행, 시작 0.054h/세션, 추론 0.859 s/행 — v20-T 10.2 실측, `logs/k2b_budget.log`)
| 판 | 학습 행 | 학습 | 곡선·평가 | 세션 | 합 | R8″ 보수(+1.2h/세션) |
|---|---|---|---|---|---|---|
| **K2b-c P0** | 12,000 + 2,285 = 14,285 | 12.90h | 0.27h | 2 | **13.28h** | 15.6h |
| K2b-c 끝(공식 2,699 1 epoch) | 2,699 | 2.44h | — | 1 | 2.49h | 3.65h |
| K2b-f P0 | 20,000 + 2,285 = 22,285 | 20.12h | 0.27h | 3 | 20.55h | 24.2h |

- (위 숫자는 이 문서에서 손으로 셈한 값입니다. 스크립트 로그가 다르면 로그를 따르고 result.md에 적습니다.)
- **새 주 쿼터 30h(12-12 09:00 ~ 12-19 09:00 KST) 장부(추정)**: K2 P0 9.58h(그중 R46 짧은 세션으로 지난 쿼터에서 쓴 만큼 뺌) + K2-fin 2.49h + K2b-c P0 13.28h + K2b-c 끝 2.49h = **27.8h ≤ 30h**. K2b-f는 9.58 + 2.49 + 20.55 + 2.49 = 35.1h라 **들지 않습니다**. 그래서 기본은 K2b-c입니다.
- R8″ 보수로는 K2b-c 길도 33.9h로 넘칩니다. 그때는 K2b-c의 뒤 행을 줄입니다: 남은 쿼터 Q(h)에서 N_extra = (Q − 0.27 − 2×0.054 − 2.49) × 3600 / 3.251 − 2,285. 행 파일은 order 순으로 앞에서 자르면 됩니다(실행기 `--max-order`).

### 2.5 K2b 판정 틀 (결과 전 고정, v20-T 7.5와 같은 꼴)
- **P0**: K2b-c fold 0 414행 대 K2 fold 0 414행(같은 행, 둘 다 정직), `ntl_eval.py` 짝 비교.
  - 채택 후보: 단독 BA Δ ≥ +0.015이고 프롬프트 bootstrap 95% 구간 아래 끝 > 0 → K2b-fin.
  - 묶음 후보: 0 < Δ < +0.015 → K2b-fin을 돌리지 않음(K2-fin을 씀).
  - 기각: Δ ≤ 0, 또는 fold 0 BA < K2 − 0.02.
  - 미결: 곡선(180행) 마지막 1/4 오름폭 > (문턱 − Δ).
- 중간 점검 4번(pool2 25·50·75·100%)은 t27b가 로그에 남깁니다.

## 3. 하지 않을 것
- A 위 블렌드·결정 층·27B 칸 더하기 판(R47), GSQ 몫 바꾸기.
- 커널 push·GPU·제출(이 카드는 CPU 빌드만).
- v20-T 파일 고치기(`analysis_v20/T_train_path/` 읽기만).

## 4. 실패 기준
- 구조가 다르면 바꾸기 판을 만들지 않고 hypotheses_v20에 적습니다 → **해당(1장)**.
- 행 목록 빌드에서 앞 8,000행이 K2 행 목록과 다르면 FAIL(올리지 않음).
- 데이터셋 새 판 뒤 `rows_v20t.parquet` md5가 바뀌면 FAIL(K2가 읽는 파일) → 바로 앞 판으로 되돌리는 결정 요청.
- K2b 커널 CPU 빌드 점검(노트북 셀 컴파일, d27b·t27b 바이트 같음, 실행기가 가짜 입력 폴더에서 행 파일을 바꿔 t27b `find_data`가 그것을 돌려주는지, 입력 수 ≤ 50, `is_private`)이 하나라도 실패하면 FAIL.

## 5. 산출물 (이 폴더)
- `rows_k2b.py` → `logs/rows_k2b.log`, `out/v20/H1/data/`(올리는 폴더).
- `k2b_budget.py` → `logs/k2b_budget.log`.
- `build_k2b.py` → `kernel_k2b_s1/`, `kernel_k2b_s2/`, `req/k2b_s1.json`, `req/k2b_s2.json`(내지 않음).
- `build_gsqf0.py` → `kernel_gsqf0/`, `req/gsqf0.json`(내지 않음, 1.1).
- `test_build.py`(CPU 빌드 점검) → `logs/test_build.log`.
- 시간: CPU 약 3h(추정), GPU 0.
