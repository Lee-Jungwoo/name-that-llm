# 실험 14-H49 설계: 공개 정제 데이터(`nlm_pool_v5`)로 DeBERTa Stage 1 다시 학습 — 같은 스텝 대조, fold 0 P0 (이 PC)

작성: S2 "실험 설계 v14-H49 (WSL)" (task task_e7bb04f82b6b, 상위 W팀장 = 이 PC Orca 코디네이터, 그 위 S1 ctx_e33261833b1a), 2026-12-03. 출처: v14-H39 P1 A항.
**실행 전에 쓴 문서입니다. 3장의 고정값과 5장의 P0 판정 기준, 7장의 본 단계 기준은 결과를 본 뒤 바꾸지 않습니다.**
승인 범위(W팀장): **fold 0 P0까지만** 하고 멈춥니다. 5 fold는 S1이 정합니다.

## 1. 가설과 바꾸는 요소

- 가설(H39 P1 A항): 공개 판독기들은 남이 정제한 공개 데이터(Open Pool 옛 판, `dhruvtibarewal/nlm-matched-clean`)로 학습된 것으로 보입니다(추정). 우리 DeBERTa Stage 1은 Open Pool 11/18 판 230,950행을 그대로 씁니다. **같은 학습량에서 Stage 1 데이터를 공개 정제 판으로 바꾸면** train 분포로 더 잘 옮겨 가서 DeBERTa 분기와 v11 블렌드가 오릅니다.
- 바꾸는 요소 하나: **Stage 1·1b 학습 데이터**(우리 풀의 같은 크기 무작위 표본 → `nlm_pool_v5`). 사전학습 시작점, Stage 1 → 1b → Stage 2 레시피, 스텝 수, 손실 가중(라벨 균형), Stage 2·블렌드·게이트·Sinkhorn·G2는 같습니다.
- 사용자 결정 범위: 남이 학습한 가중치·어댑터는 쓰지 않습니다. 공개 **데이터**만 쓰고 학습은 직접 합니다. 시작점은 v10·v11과 같은 사전학습 `microsoft/deberta-v3-large`(MIT, 과제 학습 안 된 공개 기반 모델, v10 Colab 셀이 받던 것과 같은 파일)입니다. 외부 API로 데이터를 만들지 않습니다.

### 1.1 데이터 선택 (P0-0 S2 사전 확인, `logs/s2_quick_audit.log`)

서버가 넣어 준 두 데이터셋을 받기 전에 확인했습니다(W팀장 전달: 서버 S1이 Kaggle에서 받아 rsync, 크기 80M·124M).

| 후보 | 행 | 라이선스 | 우리 풀(230,950)과 겹침(정규화 텍스트) | 판단 |
|---|---:|---|---:|---|
| `data/open-pool-v13/ntl_open_pool.parquet` | 245,586 | CC-BY-SA-4.0 | **우리 풀 230,950행 전부 포함**(id·텍스트 둘 다), 우리 풀에 없는 행 14,636 | md5 `615a92a8…` = `data/aug_pairs/open_pool_20261130/`(pool30, v18)와 같은 파일. H39가 본 v13(190,588행)이 아님 |
| `nlm_matched_clean.parquet` | 24,443 | MIT | 17,252 | 메타데이터: "earlier, smaller version" |
| `nlm_pool_v2.parquet` | 37,252 | MIT | 29,791 | 메타데이터: 공개 two-stage LoRA의 stage-1 데이터 |
| **`nlm_pool_v5.parquet`** | **119,899** | MIT(행마다 원 출처 라이선스, `src`) | **97,310** (우리 풀에 없는 행 22,589) | **H49 군으로 씀** |

- **Open Pool "정제 판" 군은 만들지 않습니다.** 우리 풀이 현재 공개 판(v18)의 부분집합이라 "우리 풀 ∩ 정제 판" = 우리 풀(대조와 같음)입니다. Open Pool 설명서에 따르면 `flag_near_train_prompt`·`flag_train_prompt_regen` 행은 **v9에서 이미 제거**됐고(두 플래그는 우리 풀 231,036행·v18 245,586행 모두 0행), v13(190,588행)은 우리 11/18 판보다 **앞선 작은 판**입니다(그 뒤 v14 등에서 행이 더해짐). v13과 우리 풀의 차이는 정제가 아니라 나중에 더해진 행이므로 이 가설(남의 정제 기준)의 대상이 아닙니다(추정). 그래서 **v13 판 재요청은 하지 않습니다.**
- **Open Pool 플래그로 거르지 않습니다(고정).** `flag_kb_proxy`(우리 풀 87,963행, v18 89,750행)·`flag_kb_proxy_after_ruling`(우리 풀 21,154행, v18 22,941행)은 정제 표시가 아니라 출처 표시입니다(Open Pool 설명: 대회 측이 학습에 써도 된다고 함, 엄격하게 하려면 뺄 수 있음). Open Pool 관리자 자체 LB 점검에서 kb_proxy 제거는 −0.001이었습니다(설명서 표). 이것은 다른 요소라 H49에 섞지 않고, P0-0 감사에서 행 수만 보고합니다.
- `nlm_pool_v5`를 고른 이유: 공개 정제 판 중 가장 크고(12만 행), 정제 규칙(정확·근사 중복 제거, train 텍스트 제거, chat/trace/benchmark형 코퍼스 제거, train에서 그 라벨이 안 쓰는 타이포그래피 표시를 쓴 지문 제거)이 메타데이터에 적혀 있고, 81%가 우리 풀과 겹쳐 "같은 원천을 남의 기준으로 고르고 몇 출처를 더한 판"이라는 가설의 모양과 맞습니다. v2(37k)는 같은 계열의 작은 앞 판입니다(보고만, 학습 안 함).
- 위험(미리 적음): (a) 타이포그래피 규칙은 train 전체(검증 fold 포함)의 라벨별 표시 통계를 씁니다. fold 0 검증 행의 정보가 Stage 1 데이터 선택에 아주 약하게 섞일 수 있습니다(추정, 크기는 작다고 봄. v11은 이미 타이포그래피 불변식을 거의 지킴: H40). (b) 라벨 비율이 우리 풀과 다릅니다(손실 라벨 균형 가중으로 평균 1로 맞춤, 레시피 그대로). (c) 우리 풀에 없는 22,589행은 출처가 섞여 누수 점검이 필요합니다(3.2절).

## 2. 비교 대상

| 이름 | Stage 1·1b 데이터 | 스텝 | Stage 2 | 쓰는 곳 |
|---|---|---|---|---|
| **H49** | `nlm_pool_v5` 정제 뒤 N행 (3.2절) | Stage 1 ⌈⌈N/8⌉/2⌉ + Stage 1b 같은 수 | fold 0, 시드 42·1042 | 판정 군 |
| **C** (대조, 같은 PC) | 우리 Stage 1 풀 230,950행에서 **무작위 N행**(3.3절) | H49와 **같음** | fold 0, 시드 42·1042 | 짝 비교 기준 |
| V11s1 (참고) | v11 H4 Stage 1b 가중치(우리 풀 230,950 × 2 epoch, T4) | 28,870 | `out/v14/H35/h35_fold0_logits.npz`의 `C0_42`·`C0_1042`(이 PC, 같은 Stage 2 코드·시드 정의, md5 `ef4a96dc…`) | 보고만 (H49 − V11s1) |
| V11 | `out/v11/H4/ntl_deb_v11h4_oof.npz` (md5 `0a60a248…`), fold 0 단독 BA 0.6019 | | | 하이브리드의 바탕, 참고 |

- 판정은 **H49 − C (같은 PC, 같은 스텝, 같은 시작점, 같은 Stage 2 시드)**로 합니다. V11 H4 OOF와의 차이에는 플랫폼·학습량 몫이 섞이므로 판정에 쓰지 않습니다(S1 WSL 규칙).
- Stage 1 재학습 잡음은 군마다 Stage 1이 하나뿐이라 따로 재지 못합니다. 대신 Stage 2 시드 두 개 평균으로 Stage 2 잡음(SK ±0.004)을 줄입니다. 이 한계를 결과에 적습니다.

## 3. 실험 설정 (실행 전 고정)

### 3.1 공통 레시피 (v10 Stage 1 → v11 H4 Stage 1b → v11 Stage 2, 데이터만 바꿈)

| 항목 | Stage 1 (v10) | Stage 1b (v11 H4) | Stage 2 (v11) |
|---|---|---|---|
| 시작 | 사전학습 `out/v14/H49/base/deberta-v3-large` (`pytorch_model.bin` md5 `917265658911f15661869fc4c06bb23c`) + 새 헤드 | Stage 1 저장 가중치(fp16 저장 → fp32로 불러옴) | Stage 1b 저장 가중치(같음) |
| 데이터 | 군의 N행, 1 epoch | 같은 N행, 1 epoch | fold 0 train 2,159행, 2 epoch |
| lr (본체 / 헤드 ×20) | 2e-5 / 4e-4 | 1e-5 / 2e-4 | 1e-5 / 2e-4 |
| warmup + cosine(0까지) | 0.1 | 0.05 | 0.1 |
| 배치 순서 seed (`make_batches`) | 42 (`seed_offset` 0) | 43 (`seed_offset` 1) | s, s+1 (`seed_offset` = s − 42) |
| 손실 | label smoothing 0.05, 라벨 균형 행 가중(`deb_pool_balance`, 평균 1) | 같음 | label smoothing 0.05, 가중 없음 |
| 검증 곡선 | train 2,699행 전체, **10점**(v10은 30점. 읽기만 하는 평가라 가중치에 영향 없음, 시간 절약) | 같음(10점) | fold 0 검증 540행, 10점 |

- 공통: 마이크로 배치 8 × 누적 2(실효 16), AdamW(weight decay 0.01), grad clip 1.0, max_len 512, mean pooling, dropout 0.1, **fp16 autocast + GradScaler**(H30·H35와 같은 amp 치환: v11 T4와 같은 정밀도), **gradient checkpointing 켬**(수치 같음), 체크포인트 30분마다(`deb_stage1_ckpt_min` 30, 끝나면 지움, 이어 하기 가능). 코드: `name_that_llm_v11_H4.ipynb` 셀 exec(H30 `h30_gpu.py`의 `load_cells`·`run_cells`·`FOLD_CELL`, 치환: matplotlib 끔, 풀 읽기 끔(군 데이터를 직접 넣음), amp fp16). Stage 1은 노트북 `deb_train_stage`를 위 인자로 부릅니다. Stage 1·1b가 끝날 때마다 `save_deb` → `load_deb`(노트북과 같은 fp16 반올림).
- **헤드 초기화 짝 맞춤**: 두 군 모두 모델을 만들기 직전 `torch.manual_seed(42)`, `torch.cuda.manual_seed_all(42)`, `np.random.seed(42)`, `random.seed(42)`. 두 군의 0스텝 검증 손실이 같아야 합니다(R5). Stage 2 시드는 H35 3.1절과 같은 정의(학습 직전 torch·cuda·numpy·random 시드 = s, `model.load_state_dict(stage1b_state)`로 다시 시작).
- 토크나이저: `out/v11/H4/kaggle_ds/ntl_deb_base/`(v11 학습에 쓴 것). 사전학습 폴더의 토크나이저와 train 2,699행 토큰 id가 같은지 확인합니다(R2). 다르면 멈추고 S2에 ask.
  - **S3 ask 뒤 S2 결정(GPU 시작 전, 12-04)**: 사전학습 폴더의 `spm.model`(sentencepiece 직접, nmt_nfkc)과 v11 토크나이저(fast, NFC)는 train 2,699행 중 **12행**이 다릅니다. 모두 위·아래 첨자 문자(² ³ ⁻ ⁶ ₂ ⁺ ₀ ⁵ ⁷, 19토큰)로, spm은 숫자로 바꾸고 v11은 `[UNK]`를 냅니다. 그 밖 id는 같습니다. → **두 군 모두 v11 토크나이저로 학습**(v11 레시피 그대로), R2는 "다른 행 12(첨자만) 허용". 이 venv의 `AutoTokenizer`는 protobuf가 없어 `spm.model`을 못 읽으므로, `out/v14/H49/base/h49_build/`에 심볼릭 링크 폴더(`config.json`·`pytorch_model.bin` → 사전학습 폴더, `tokenizer.json`·`tokenizer_config.json` → v11 `ntl_deb_base`)를 만들어 `build_deberta(h49_build)`로 읽습니다(S3 `arms` 단계 결과: N = **119,130**, 3.2절 5번 누수 제거 764행 = 우리 풀 밖 22,584행의 3.38%, 5% 문턱 안).
- **메모리 (S2 실측, `out/v14/H49/s2_feas.json`, 로그 `logs/s2_feas.log`)**: 사전학습 DeBERTa-v3-large, 마이크로 배치 8, fp16 autocast + GradScaler, AdamW 한 스텝.

| 설정 | 최대 할당 | 스텝 시간 |
|---|---:|---:|
| 384토큰, gradient checkpointing 끔 | 15.63GiB (12GB 넘음, WSL 공유 메모리로 넘쳐 느림) | 16.6초 |
| 512토큰, 끔 | 19.48GiB | 33.2초 |
| **384토큰, 켬** | **8.09GiB** | 1.93초 |
| **512토큰, 켬** | **8.08GiB** | 2.73초 |
| 실제 우리 풀 지문 1,984행(길이 묶음 배치), 켬 | 8.12GiB | **20.33행/초** |

  → 11GB 아래이므로 **마이크로 배치 8 × 누적 2를 그대로** 씁니다(실효 배치·lr·스텝 수 H4와 같음). 풀 지문 토큰 길이: 중앙 126, 99% 300, 최대 368(512에서 잘리는 행 0%) — 384와 512는 Stage 1에서 같은 결과입니다. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`는 이 PC(WSL)에서 "CUDA driver error: device not ready / Failed to create GPU mapping"으로 죽었습니다(`logs/s2_feas_try1_expandable.log`) → **쓰지 않습니다.**

### 3.2 H49 군 데이터 (`nlm_pool_v5` 정제, 순서대로, 고정)

정규화 `norm` = 노트북과 같은 `re.sub(r"\W+", " ", s.lower()).strip()`.
1. 18라벨 밖 행 제거(사전 확인 0행).
2. train 2,699행과 `norm` 텍스트가 같은 행 제거(사전 확인 0행).
3. 우리 풀 원본 231,036행 중 v10 규칙(`prompt_group` 마지막 부분 = train `prompt_id`)으로 빠진 86행과 `norm`이 같은 행 제거.
4. `norm` 중복 제거(첫 행 남김, 사전 확인 0행).
5. **누수 점검(우리 풀에 없는 행에만)**: docs/12 틀(`analysis_v14/AUG_pairs/audit_v14_public.py` 113~123·219~221행과 같은 계산: 내용어 TF-IDF를 train + 우리 풀로 맞춤, train 프롬프트 중심과의 최대 코사인 `sim_train_prompt`, train 지문과의 최대 코사인 `max_cos_train`). **`sim_train_prompt` ≥ 0.1840 또는 `max_cos_train` ≥ 0.30이면 제거.** 우리 풀에 있는 행(97,310)은 v11 규칙을 이미 통과했으므로 남깁니다. 같은 값을 우리 풀 표본에도 계산해 몇 %가 이 문턱에 걸리는지 보고합니다(보고만).
   - 5번에서 우리 풀에 없는 행의 **5%를 넘게** 빠지면 멈추고 S2에 ask(정제 규칙이 데이터와 맞지 않을 수 있음).
- 남은 행 수 = **N**. `w_host` 열(호스트 가중, 평균 1.01)은 **쓰지 않습니다**(레시피의 라벨 균형 가중만 씀. 다른 요소).
- 행 순서는 파일 순서(필터 뒤 `reset_index`). 배치 순서는 `make_batches` seed가 정합니다.

### 3.3 대조 C 데이터

- 노트북 규칙으로 만든 우리 Stage 1 풀 230,950행(`data/open-pool/ntl_open_pool.parquet` md5 `10d1c13b…`, 18라벨, train 정규화 텍스트 제거, 프롬프트 id 86행 제거 — `deb_stage1_pool()`과 같은 결과, 행 수 assert)에서 `np.random.default_rng(49).choice(230950, N, replace=False)`를 **정렬**한 행. N > 230,950이면(없을 것) 멈추고 S2에 ask.
- 라벨 비율은 우리 풀 그대로(손실은 라벨 균형 가중). 두 군의 차이 = 어떤 N행을 골랐는가(공개 정제 기준 vs 무작위)입니다.

### 3.4 GPU 순서와 시간 (S3, 이 PC RTX 3060, `nohup`, 한 번에 하나)

1. P0-0a (CPU, GPU 전): 3.2·3.3절 데이터 만들기 → `out/v14/H49/arms.npz`(군마다 행 index·라벨·출처 표시, 텍스트는 원본 파일에서 다시 읽음) + N, 빠진 행 수 로그.
2. GPU: **H49** Stage 1 → 1b → Stage 2 fold 0 시드 42·1042 → **C** Stage 1 → 1b → Stage 2 시드 42·1042. 군마다 Stage 1만·Stage 1b만 모델의 fold 0 로짓도 저장(보고용).
3. P0-0b (CPU, GPU와 함께 돌려도 됨, 스레드 4개 이하): 4장 감사 표 나머지.
- 시간 추정(N ≈ 11.9만, 20.3행/초): 군마다 Stage 1 약 98분 + 1b 약 98분 + 검증 20점 약 10분 + 토크나이즈·저장 약 10분 ≈ 3.6시간, Stage 2 2개 약 10분 → **두 군 약 7.5시간**, P0-0·평가 포함 **약 8.5시간**(추정). 첫 군 Stage 1의 실측으로 총시간이 **12시간을 넘을 것 같으면** S3가 S2에 알리고, S2가 W팀장에게 알립니다.

## 4. P0-0 감사 (CPU, docs/12 틀, 보고만 — 판정 조건 아님, 단 3.2절 5번 멈춤 규칙)

| # | 항목 | 대상 |
|:-:|---|---|
| A1 | 메타데이터·라이선스·크기: `nlm-matched-clean` MIT(행마다 `src` 원 출처 라이선스 적용, 메타데이터 문구), Open Pool CC-BY-SA-4.0, 파일 크기·md5 | 두 데이터셋 |
| A2 | 라벨 대응(18라벨 이름이 train과 같은지), 라벨별 행 수(우리 풀, v5, v2, matched_clean, H49 군, C 군) | |
| A3 | 누수: train 정규화 텍스트 같음, `prompt_key`와 train `prompt_id` 같음, 86행 겹침, 3.2절 5번 `sim_train_prompt`·`max_cos_train` 분포와 문턱 넘는 행 수(v5의 우리 풀 안/밖, 우리 풀 표본 2만 행) | |
| A4 | 출처·설정 분포: `src` 상위 30, 우리 풀에 없는 22,589행의 `src`, 우리 풀 안 97,310행의 우리 풀 `source_dataset` 상위 | |
| A5 | 교집합·차집합: v5 ∩ 우리 풀, v5 − 우리 풀, 우리 풀 − v5(라벨별·`source_dataset`별 상위: 정제 기준이 뺀 것), v5와 v18(open-pool-v13 폴더) | |
| A6 | 플래그: 우리 풀의 `flag_train_prompt_regen`(사전 0행), `flag_near_train_prompt`(0), `flag_kb_proxy`(87,963), `flag_kb_proxy_after_ruling`(21,154). H49 군·C 군 안의 kb_proxy 비율(우리 풀과 겹치는 행 기준) | |
| A7 | 길이: 단어 수·토큰 수 분포(군마다) | |

## 5. P0 (fold 0, 이 PC GPU, 승인 범위)

### 5.1 산출물 (`out/v14/H49/`, git 제외, 서버가 rsync로 가져감)

| 파일 | 내용 |
|---|---|
| `h49_fold0_logits.npz` | `ids`, `y`, `rows`(fold 0 540행), `H49_42`, `H49_1042`, `C_42`, `C_1042`(Stage 2 뒤), `S1_H49`, `S1_C`(Stage 1만), `S1b_H49`, `S1b_C`(Stage 1b만) — 각 [540 × 18] fp32 |
| `ntl_deb_v14h49_{H49,C}_stage1.pt`, `…_stage1b.pt` | 군마다 Stage 1·1b 가중치(fp16, 약 0.87GB씩). 5 fold 본 단계에서 다시 씀 |
| `deb_curve_v14h49_{H49,C}.csv`, `h49_gpu.log`, `h49_gpu.json` | 곡선, 로그, 시간·메모리·overflow·스텝 수 |
| `arms.npz`, `p00_audit.json`, `p0_eval.json` | 군 데이터 index, 감사, 평가 |

### 5.2 지표 (H35 4장 정의 그대로, 군 X = H49, 기준 = C, 시드 s ∈ {42, 1042})

| # | 지표 | 쓰임 |
|:-:|---|---|
| **B1** | fold 0 540행 **단독 BA** Δ_s = BA(H49_s) − BA(C_s), 두 시드 평균 Δ̄. 함께: 단독 NLL, 평균 엔트로피 | **P0-1** |
| **B2** | **교체 블렌드 fold 0 SK** Δ_s: V11 DeBERTa OOF에서 fold 0 행만 군 로짓으로 바꾼 하이브리드 → `h1lib.Blend`(분기 온도, 0.6/0.2/0.2, 회사 게이트) → Sinkhorn(ρ 0.35, 2,699행) → fold 0 BA. 두 시드 평균 Δ̄, 30프롬프트 paired bootstrap 1,000회 P(Δ > 0) | **P0-2** |
| **B3** | **고침/망침**: H_{C_s} SK 오답 → H_{H49_s} 정답(고침), 반대(망침), 두 시드 합 | **P0-3** |
| **B4** | **G2 경로 fold 0 근사** Δ̄_f0(P 6개 평균의 평균), P7_f0(7개 최솟값), 두 시드 평균 (`sim_h23.py` 시나리오, H35와 같은 코드) | **P0-4** |
| B5 | 라벨별 SK recall Δ(18라벨, 특히 glm-5.3·glm-5.3-flash, gemini-3.7·3.8-flash), 목표 4쌍 단독 쌍 AUC Δ | 보고 |
| B6 | Stage 1만·1b만 모델: train 2,699행 전체 검증 곡선 끝 값(손실·BA), fold 0 단독 BA (H49 vs C) — "Stage 1 데이터 전이" 직접 지표 | 보고 |
| B7 | H49 − V11s1, C − V11s1 (B1·B2·B3, 시드별): 같은 스텝 대조가 아닌 **실제 교체 대상**(v11 Stage 1 전체)과의 차이 | 보고 |
| B8 | 두 군 1순위 불일치율(단독), 시드 사이 불일치율(같은 군) | 보고 |

### 5.3 재현·건전성 점검

| # | 점검 | 기대 | 어긋나면 |
|:-:|---|---|---|
| R1 | C 군 건전성: Stage 1b 끝 train 전체 검증 BA ≥ **0.50**, C_42 fold 0 단독 BA가 **[0.55, 0.65]** 안 (참고: v10 Stage 1 끝 0.557, V11 fold 0 0.6019, H35 C0_42 0.6074) | 범위 안 | 코드 문제로 보고 멈춤, S2에 알림 (판정에는 안 씀) |
| R2 | 로그: 군마다 행 N 같음, Stage 1·1b 스텝 같음, warmup(0.1·0.05), lr, 배치 seed 42·43, Stage 2 행 2,159·스텝 270·warmup 27, 사전학습 md5 `91726565…`, 토크나이저 id 일치, float16, grad ckpt 켬, fold = oof_v4 | 같음 | 멈춤, 원인 찾기 |
| R3 | 로짓 NaN/inf 0. Stage 2 fp16 overflow ≤ 3. Stage 1·1b overflow 수(보고) | 0 / ≤ 3 | 기록, Stage 2 > 3이면 S2에 알림 |
| R4 | 평가: H_V11 전체 SK 0.6446, M2 0.6420(±0.0005), G2 근사 BASE = `out/v12/H3/sim_runs.csv`(≤ 1e-9) | | 이 PC는 BLAS 차이로 M2가 어긋남(0.6431, H46) → 아래 서버 규칙 |
| R5 | 두 군의 Stage 1 0스텝 검증 손실·BA가 같음(같은 헤드 초기화, 같은 사전학습) | 차이 ≤ 1e-4 | 멈춤, 원인 찾기 |
| R6 | 평가 selftest: H49 = C로 넣으면 모든 Δ 정확히 0, 고침 = 망침 = 0 | 0 | 멈춤 |

### 5.4 P0 판정 (실행 전 고정)

| # | 조건 | 기준 | 어디 값 |
|:-:|---|---|---|
| **P0-1** | B1 단독 BA Δ̄ (H49 − C, 두 시드 평균) | **≥ 0** | 이 PC (argmax, BLAS 무관) |
| **P0-2** | B2 교체 블렌드 SK fold 0 Δ̄ | **> 0** | 이 PC paired (12-04 개정, 아래) |
| **P0-3** | B3 고침 vs 망침, 두 시드 합 | 고침 **>** 망침 | 이 PC paired (12-04 개정) |
| **P0-4** | B4 G2 경로 fold 0 근사 Δ̄_f0 | **≥ 0** | 이 PC paired (12-04 개정) |

- **P0 = 넷 다 참.** 하나라도 거짓이면 **기각**입니다.
- **P0-1이 거짓이면** 나머지와 관계없이 P0가 거짓이므로 서버 평가 없이 **기각**합니다(이 PC 값 B2~B4는 참고로 적음).
- P0-1이 참이면 P0-2~4는 **서버 값**으로 정합니다(이 PC는 R4 M2가 0.6431로 어긋남). S2가 서버 실행 스크립트(`run_h49_p0.sh`, `PY=${PY:-.venv/bin/python}`)와 옮길 파일 목록·md5를 W팀장에게 ask로 넘깁니다. 이 PC 값과 서버 값의 참/거짓이 다르면 서버 값을 씁니다.
- **12-04 워크플로우 개정(W팀장 전달, 사용자 승인, GPU 실행 중·결과 보기 전에 반영)**: 위 "서버 값" 규칙을 바꿉니다. 판정 문턱(5.4절 표의 기준)은 그대로이고, **P0-2~4도 이 PC에서 같은 조건으로 잰 paired 값(H49_s − C_s)으로 판정**합니다. 서버 재평가는 값이 문턱에서 1 SD 안일 때만, S1이 요청할 때만 합니다(SD = 같은 군 두 시드 Δ의 차이로 어림해 보고). 재현 R 점검은 이 PC 값으로 잡습니다(R4 M2 0.6431을 이 PC 기준값으로 기록). 보고에는 고침·망침 수를 함께 적고, Δ가 +0.007보다 작으면 "잡음 안"이라고 적습니다. 평가는 지금 코드(`h49_p0_eval.py`)로 하고, 공용 도구 `tools/eval/ntl_eval.py --mode replace --slot deb --allow-mismatch`로 군마다(H49_s, C_s) 한 번 재서 그 차이를 대조해 적습니다.
- P0 참 → W팀장에게 `worker_done`으로 "P0 통과, 5 fold 후보"를 올립니다(5 fold는 S1 결정, 7장). P0 거짓 → 기각으로 `worker_done`. (본 단계에서 "보류"가 나오면 "묶음 후보"로 적고 다시 돌리지 않습니다.)
- 삭제(개정 규칙): 판정 뒤 이 가설의 재개용 체크포인트(`*_ckpt*.pt`)·캐시·smoke/selftest 산출물은 승인 없이 지우고 경로·크기를 result.md "삭제함" 줄에 적습니다. Stage 1·1b 가중치, 로짓 npz, 로그, 곡선, result.md는 남깁니다(5 fold에 다시 씀). 사전학습 `base/deberta-v3-large/`(0.87GB)도 Stage 1 다시 하기용이라 남기고 삭제 후보로만 적습니다.
- P0 참이어도 B7(H49 − V11s1)이 음수면 그 사실을 함께 적습니다(같은 스텝에서는 낫지만 지금 v11 Stage 1보다는 못하다는 뜻이므로, 5 fold 판정 C2·C3가 V11 기준인 이유).

## 6. 본 단계 (5 fold, S1 결정 뒤에만)

- 학습(이 PC): 저장한 군별 Stage 1b 가중치에서 Stage 2 fold 1~4 × 시드 42·1042 × 군 2개 = 16번(약 5분씩, 약 1.5시간, 추정). fold 0은 P0 로짓 그대로. Stage 1은 다시 하지 않습니다.
- 산출물: `out/v14/H49/ntl_deb_v14h49_{H49,C}_{42,1042}_oof.npz`(`ntl_deb_v11h4_oof.npz`와 같은 형식: `oof`, `ids`, `y`, `fold`).
- 평가(서버, 판정용): `h49_eval.py`(`analysis_v14/H23_topic_grl/h23_eval.py` 복사), `sim_h49.py`(`sim_h23.py` 복사), `run_h49.sh`.

## 7. 본 단계 판정 기준 (실행 전 고정, S1 공통 LB 후보 기준)

| # | 조건 | 기준 |
|:-:|---|---|
| **C1 (주)** | Δ_SK(H49_42 − C_42), P(Δ > 0)(150프롬프트 paired bootstrap 1,000회), Δ > 0인 fold 수 | Δ ≥ **+0.004**, P ≥ **0.90**, ≥ **4/5** |
| **C2** | G2 test 경로 Δ̄(H49_42 − V11) — 실제로 바꿔 낼 비교 | **> 0** |
| **C3** | G2 test 경로 P7 최솟값(H49_42 − V11) | **≥ −0.003** |
| C4 | Δ_SK(H49_1042 − C_1042) — 시드 반복 | **> 0** |

- **채택(LB 후보)**: C1~C4 모두 참 → W팀장에게 `worker_done`으로 후보(커널·제출은 S1이 정함). **기각**: Δ_SK(H49_42 − C_42) ≤ 0 또는 C2 Δ̄ < −0.002. **보류**: 그 밖.
- LoRA(몫 0.6)판은 이 판정 뒤 S1 ask입니다(이번 범위 아님).

## 8. 파일·환경·비용

| 항목 | 위치 |
|---|---|
| 설계(S2) | `analysis_v14/H49_cleanpool/design.md`, S3 스펙 `spec_S3.md`, S2 사전 확인 `s2_quick_audit.py`·`s2_feas.py`, 로그 `logs/s2_*.log` |
| 코드(S3) | `p00_audit.py`(P0-0a·b), `h49_gpu.py`(모드 `p0` / `main`), `run_h49_gpu.sh`, `selftest_cpu.py`, `h49_p0_eval.py`(`analysis_v14/H35_wavg/h35_p0_eval.py` 틀), `run_h49_p0.sh`(서버용, `PY`로 파이썬 바꿈) |
| 결과 | `analysis_v14/H49_cleanpool/result.md`(숫자는 로그에서 그대로, 판정은 S2) |
| 산출물(git 제외) | `out/v14/H49/` |

- 환경: `/home/linux/jw/venv-ntl` (Python 3.12.16, torch 2.15.0+cu132, transformers 5.24.1, sklearn 1.9.1, numpy 2.5.5, pandas 3.1.1). **새 패키지 설치 없음.** 사전학습 가중치는 S2가 HF에서 받음(`microsoft/deberta-v3-large`, MIT, 로그인 계정 있음, `out/v14/H49/base/deberta-v3-large/`, `config.json`·`spm.model`·`tokenizer_config.json`·`pytorch_model.bin` 873,673,253바이트).
- 디스크: 설계 때 남은 공간 782GB. 가중치 4개 약 3.5GB + 체크포인트(한 번에 하나, 약 2.6GB, 끝나면 지움) + 사전학습 0.87GB. 판정 뒤 S3가 삭제 후보와 크기를 result.md에 적습니다(직접 지우지 않음).
- 대회 규칙: 외부 API 없음, train 지문을 외부로 보내지 않음, 로그·문서에 지문 원문을 옮기지 않음. 공개 데이터 라이선스: `nlm-matched-clean` MIT(행마다 원 출처 라이선스, `src`), Open Pool CC-BY-SA-4.0 — 학습 사용 허용(가중치는 비공개로만 둠, 배포 아님). 둘 다 Kaggle 공개 데이터셋이며 대회 측이 공개 커뮤니티 데이터 학습을 허용(Open Pool 설명서).
