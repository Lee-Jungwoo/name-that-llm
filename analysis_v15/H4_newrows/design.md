# 실험 15-H4 설계: 주 분기 8B L18A(H3m) Stage 1을 새 공개 행 38,193행으로 1 epoch 이어 학습 (이 PC RTX 3060)

작성: S2 "실험 설계 v15-H4 (WSL)" (task task_ea91b40ce9f7, 상위 W팀장 = 이 PC Orca 코디네이터, 그 위 서버 S1), 2026-12-05.
위임: `out/orchestration/wsl/inbox/H4_data.md`(S1, 본 스펙). 공통 규칙 `out/orchestration/spec_v15.md`, `common_v15_S2.md`, `PROTOCOL.md`, `spec_W_lead.md`.
**실행 전에 쓴 문서입니다. 5장(판정)의 숫자와 규칙은 결과를 본 뒤 바꾸지 않습니다.** 2장의 길이·겹침 값은 S2가 이 PC에서 잰 값이고 판정과 무관합니다.

외부 가중치: `Qwen/Qwen3-8B-Base`(Qwen 공식 원본, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`, `/home/linux/jw/models/Qwen3-8B-Base`) + 우리 H3m Stage 1 어댑터(`out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt`, md5 `9087ff0e8b1426e67f1b6b1ba90b0a82`)뿐. 남이 학습해 공개한 가중치·어댑터·임베딩·모델 조각 없음(사용자 결정 12-03/04/05). 새 행은 공개 **데이터**입니다. 유료 자원 없음. 학습 데이터 생성에 외부 API를 쓰지 않습니다.

## 1. 가설과 바꾸는 요소 (하나: Stage 1 데이터)

- 가설: H3m(Qwen3-8B-Base 앞 18층 attention LoRA, echo, 풀 전체 230,950행 Stage 1 → Stage 2 seed 42)의 Stage 1 어댑터를 **풀 밖 새 출처 행 38,193행**으로 1 epoch 더 학습하면, 블렌드의 lora 자리 교체 SK Δ가 H3m(+0.0052)보다 커집니다. 근거: H3m Stage 1 곡선이 끝까지 올랐고(75% → 100% +0.0297), 풀 밖 행(대리)에서 작은 예산 8B가 약했습니다(R7, −0.054). v14-H48(같은 풀 1 epoch 더, 기각)과 달리 **새 출처 행**입니다.
- 바뀌는 자리: 블렌드의 LoRA 자리(w 0.6)를 H4 OOF로 교체. n-gram v8, DeBERTa H4, 몫 0.2 / 0.6 / 0.2, 온도, 회사 게이트, Sinkhorn(ρ 0.35), test 후처리 G2는 v15 그대로(`tools/eval/ntl_eval.py --mode replace --slot lora`).
- 기대 이득(위임문, 추정): 4B로 데이터만 늘리는 예상은 게이트 뒤 +0.0063(R1, 직선 가정)으로 문턱 아래입니다. `mde.py --f 0.10 --expect 0.0063`: OOF 차이 SD 0.0061, 가릴 수 있는 최소 이득 +0.0151, 유의하게 보일 확률 0.27. 위임문이 이 일을 "재는 일"(예산 사다리 "예산 B + 새 데이터" 점)로도 적었으므로 그대로 돌립니다.
- 다른 점(H48과): H48은 같은 풀을 한 번 더, H4는 새 출처 행. 다른 점(H3m과): Stage 1 뒤에 새 행 1 epoch(Stage 1b)를 더할 뿐, 구조·Stage 2·평가는 같습니다.

## 2. 입력과 데이터 (S2가 이 PC에서 확인)

| 항목 | 값 |
|---|---|
| 새 행 | `out/v15/H4/h4_new_rows.parquet` md5 **`39fab83b6ee42043ab5fec22001ca586`**, 38,193행, 열 id·sha1·model·prompt_key·origin·text. S1이 넣은 입력: **지우거나 덮어쓰지 않음** |
| 본문 sha1 | `sha1(" ".join(text.lower().split()))`(R7 `make_proxy.py` `norm_sha1`)가 38,193행 모두 `sha1` 열과 같음. sha1·id 중복 0 |
| 라벨 | **17라벨**(qwen3.8-max 0행). gemini-3.7-flash 6,202 / claude-sonnet-5 5,114 / claude-opus-4-8 4,435 / claude-opus-4-6 4,403 / claude-opus-5 4,033 / gemini-3.8-flash 3,979 / claude-fable-5 2,764 / glm-5.3-flash 1,587 / gpt-5.6-luna 1,229 / glm-5.3 1,199 / gpt-5.6-sol 989 / gpt-5.6-terra 954 / gemini-3.6-flash 541 / gpt-5.5 378 / gemini-3.1-pro-preview 221 / gpt-6-astra 84 / kimi-k3 81 |
| 출처(origin) | claude_code_gen 13,279 / open_pool_20261130_new 12,695 / nlm_pool_v5 12,219. 프롬프트(prompt_key) 13,184개 |
| 겹침 | train 정규화 본문(`re.sub(r"\W+", " ", s.lower()).strip()`, train_h3.py와 같은 식)과 같은 행 **0**, 고정 풀(`data/open-pool/ntl_open_pool.parquet`, md5 10d1c13b…) 정규화 본문과 같은 행 **0**, prompt_key가 train prompt_id와 같은 행 0 |
| 길이 (Qwen3 토크나이저, 접두 없이) | 평균 147.7, 중앙 134, 99% 322, 최대 423, 383 넘는 행 5개(사본당 383으로 잘림, 기록만). 고정 풀 무작위 20,000행 평균 145.4·중앙 130과 거의 같음 → 초/스텝은 H3m과 같다고 봄(추정) |
| 이어 시작할 어댑터 | `out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt` (33MB, md5 9087ff0e8b1426e67f1b6b1ba90b0a82, H3m Stage 1 최종, LoRA 72개·norm·머리 8,241,170개). **읽기만** |
| 없는 것 | 위임문이 남는다고 적은 H3m 이어 하기 체크포인트 `run_main/ntl_lora_v15h3_stage1_ckpt.pt`(95M)는 H3m2 판정 뒤 삭제 규칙대로 이미 지워졌습니다(H3m2 result.md "삭제함"). 위임문이 lr을 Stage 1 최대 lr에서 cosine으로 **다시** 시작하라고 하므로 옵티마이저 상태는 필요 없습니다. **어댑터 가중치에서 이어 시작하고 AdamW 상태는 새로 만듭니다**(H3m Stage 1 끝 lr은 cosine으로 0이었으므로 이어 쓸 lr 상태도 없음) |

## 3. 학습 (H3m 그대로, 바뀌는 것만 적음)

코드는 `analysis_v15/H3_qwen8b_l24/train_h3.py`·`run_h3_gpu.sh`·`smoke_cpu.py`를 **복사**해 `analysis_v15/H4_newrows/train_h4.py`·`run_h4_gpu.sh`·`smoke_cpu_h4.py`로 만듭니다. H3 원본은 고치지 않습니다. `out/v15/H3/` 안의 파일은 읽기만 합니다.

| 항목 | H3m (그대로) | **H4에서 바꾸는 것** |
|---|---|---|
| 구조 | L18A: Qwen3-8B-Base 앞 18층 nf4, LoRA r16·α32·dropout 0.05 q·k·v·o 72개, 깊이 [2, 4, 6, 9, 12, 15, 18] 풀링, echo(접두 151643 + 지문 + 빈 줄 + 지문, 사본당 383), 두 번째 사본만 풀링, 학습 파라미터 8,241,170 | 같음 |
| 배치·정밀도 | 탐침이 고른 P3 = 마이크로 8 × 누적 1(실효 8), gradient checkpointing, bf16 autocast, GPU 상한 10.5GiB | **탐침을 다시 돌리지 않고 H3m `run_main/probe.json`(P3 8 × 1)을 복사해 그대로 씀**(설정이 H3m과 같게, 탐침 약 5분 아낌). 복사본 `out/v15/H4/run_main/probe.json` |
| Stage 1 시작점 | 백본에서 새로 | **H3m Stage 1 어댑터(md5 9087ff0e…)에서 이어 시작**, AdamW 새로 |
| Stage 1 데이터 | 고정 풀 230,950행 | **새 행 38,193행**(2장, 17라벨). 걸러내기(train 정규화 본문 같음, 고정 풀 정규화 본문 같음, 18라벨 밖)는 코드가 다시 하고 수를 T3에 적음(기대 모두 0행 빠짐) |
| 라벨 균형 가중치 | 행 수 / 있는 라벨 수 / 그 라벨 행 수 (평균 1) | 같은 식. 있는 라벨 17개라 **최소 0.362(gemini-3.7-flash) ~ 최대 27.74(kimi-k3)**. 그대로 씀(위임문 "Stage 1과 같은 라벨 균형 가중치"). 위험: kimi-k3·gpt-6-astra 행은 한 행이 손실의 큰 몫을 차지함(clip 1.0이 막음, 추정) |
| epoch·lr | 1 epoch, lr 2e-4(머리·norm × 5), warmup 5% + cosine, clip 1.0, label smoothing 0.05, wd 0.01 | 1 epoch, **lr 2e-4에서 cosine 다시, warmup 3%**(= max(1, ⌊0.03 × 스텝⌋) = 143스텝). 나머지 같음 |
| 스텝 | 28,869 | ⌈38,193 / 8⌉ = **4,775스텝** |
| 배치 순서 | seed 42 + epoch | 같음 |
| 체크포인트 | 30분마다, 남김 | 같음. 파일 `out/v15/H4/run_main/ntl_lora_v15h4_stage1_ckpt.pt`. **판정 입력이 나올 때까지 남김** |
| Stage 1 곡선 | 12.5%마다 fold 0 540행 검증 손실·BA 8점 | **0% 점(이어 시작 직후, 학습 전) + 12.5%마다 8점 = 9점** (중간 점검 4번 이상) |
| Stage 2 | fold 0~4, 시드 42, train(fold ≠ k) 2 epoch, lr 5e-5, warmup 5% | 같음(Stage 1b 가중치에서) |
| 파일 | tag v15h3, `out/v15/H3/run_main/` | **tag v15h4, 작업 폴더 `out/v15/H4/run_main/`, 산출 `out/v15/H4/`**, 로그 `out/v15/H4/h4_gpu_main.log`, 끝 표시 `== H4 MAIN GPU DONE ==`, 실패 `== H4 FAIL ==` |

- 새 CFG(`train_h4.py`): `lora_pool_mode="newrows"`, `h4_rows_path="out/v15/H4/h4_new_rows.parquet"`, `h4_rows_md5="39fab83b6ee42043ab5fec22001ca586"`, `h4_init="out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt"`, `h4_init_md5="9087ff0e8b1426e67f1b6b1ba90b0a82"`, `stage1_warmup_frac=0.03`(Stage 1에만; Stage 2는 H3m 그대로 ⌊n/20⌋), `h4_cap_per_label=None`(4장 기본값용), `main_budget_h=16.0`, `h3_expect_stage1_rows=38193`(cap이면 그 수).
- 어댑터 읽기: `load_lora`의 `lora_pool_mode` 일치 검사는 이어 시작에서는 저장값 `"full"`(H3m)을 기대하도록 따로 둡니다(구조 L18A·echo True·학습 파라미터 수·누락 키 0 검사는 그대로). Stage 2 이어 하기는 `"newrows"`.
- 이어 하기 순서: Stage 1b 가중치 파일(`ntl_lora_v15h4_stage1.pt`)이 있으면 그것을 읽고 Stage 2로, 없으면 H3m 어댑터를 읽은 뒤 Stage 1b 체크포인트가 있으면 그 상태(어댑터·옵티마이저·스케줄·난수)로 덮어씀.

### 3.1 학습 점검 (어긋나면 S3가 멈추고 S2에 알림)
| # | 점검 | 기대 |
|:-:|---|---|
| T1 | H3m과 같음 (fold = `oof_v4` fold, ids·y = `oof_v10`, fold 0 540행, Stage 2 학습 행에 그 fold 지문 0개) | True |
| T2 | H3m L18A와 같음 (남긴 층 18, Linear4bit 126, LoRA 72, 학습 파라미터 8,241,170, 누락 키 0, 남는 키 199) | True |
| T3 | 새 행 md5 39fab83b…, 본문 sha1 38,193행 일치, 걸러져 빠진 행 0(train 0 / 고정 풀 0 / 라벨 밖 0), **38,193행**, 17라벨, 라벨별 수가 2장 표와 같음, 가중치 최소 0.362·최대 27.74·평균 1.000 | True |
| T4 | Stage 1b 4,775/4,775스텝, **warmup 143**, 건너뜀 < 1%, 예산 미완료 없음. Stage 2 fold마다 540스텝 warmup 27 | True |
| T5 | H3m과 같음(train 잘린 지문 0, 첫 토큰 151643, 풀링 마스크 두 번째 사본만). 새 행 잘림 5개 기록 | True |
| T6 | bf16, GradScaler 없음, checkpointing, 첫 갱신 LoRA B grad norm > 0 | True |
| T7 | 상한 10.5GiB, P3 최대 ≤ 10.0GiB (H3m 5.61GiB) | True |
| T8 | 로짓 NaN/inf 0 | 0 |
| **T9 (새)** | 이어 시작: 어댑터 md5 9087ff0e…, 0% 점 fold 0 BA가 H3m 곡선 100% 점 **0.5630**과 차이 ≤ 0.01, 검증 손실이 **1.1614**와 차이 ≤ 0.01 (어댑터가 제대로 읽혔는지) | True |

## 4. 시간과 GPU 승인 (16시간 안)

- 실측 근거: H3m 본 실행 Stage 1 **2.7379초/스텝**(검증 뺌, 탐침 P3 2.348의 1.166배), 검증 한 번 약 0.94분, Stage 2 fold당 약 25.8분 + 예측 약 1.0분(H3m·H3m2 실측).
- 예상: Stage 1b 4,775 × 2.7379초 = **3.63시간** + 곡선 9점 0.14시간 + Stage 2 5 fold 2.15시간 + 예측 0.08시간 + 준비 0.1시간 ≈ **6.1시간**(추정, 위임문 약 6시간과 같음). 16시간 안이므로 `need` 없이 새 행 전부로 시작합니다.
- 다시 셈(위임문 "실측 비로 다시 셈"): 12.5% 점이 찍히면 S3가 (Stage 1b 경과 학습 분 ÷ 0.125) + 2.4시간을 셉니다. 코드도 같은 셈을 12.5% 점에서 로그에 찍고, **16시간을 넘으면** 체크포인트를 남기고 `== H4 OVER BUDGET ==`로 멈춥니다. 그때 S2가 `out/orchestration/wsl/outbox/H4_need_<시각>.md`(첫 줄 기본값: "새 행을 라벨당 최대 3,000행으로 줄임")를 쓰고 기본값으로 다시 시작합니다(`NTL_CFG='{"h4_cap_per_label": 3000}'`: 라벨마다 3,000행 넘으면 `np.random.default_rng(42)`로 비복원 3,000행, 원래 순서 유지 → 28,027행; 앞 실행의 이 가설 체크포인트·곡선은 이름을 바꿔 남기고 새로 시작).
- 코드 멈춤: Stage 1b 시간 예산 = 16 − (Stage 2·예측 2.3 + 0.5) = **13.2시간**(닿으면 체크포인트만 남기고 멈춤, 판정 안 함). 건너뜀 > 1%면 멈춤.
- 끊기면 같은 명령으로 이어 하고, 끊긴 시간은 GPU 사용 분에 넣지 않습니다.

## 5. 판정 (spec_v15.md "판정", 실행 전 고정)

평가는 모두 이 PC에서 `PY=/home/linux/jw/venv-ntl/bin/python`, `$PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch ...`(이 PC 기준 재현: 블렌드 0.6342 / 게이트 뒤 **0.6431**(서버 0.6420) / SK 0.6446). 로그는 `analysis_v15/H4_newrows/logs/`, `--save` 파일은 `out/v15/H4/eval/`.

| # | 후보 | 명령 꼬리 | 로그 | 쓰임 |
|:-:|---|---|---|---|
| **E1** | H4 | `--cand H4=out/v15/H4/oof.npz:oof --mode replace --slot lora --save out/v15/H4/eval/p_h4_replace.npz` | `h4_eval_replace.log` | **판정** |
| E2 | H3m 시드 42 (대조, 같은 기계·같은 Stage 2 seed) | `--cand H3m=out/v15/H3/oof.npz:oof --mode replace --slot lora --save out/v15/H4/eval/p_h3m_replace.npz` | `h3m_eval_replace_save.log` | 짝 비교 입력 (H3m 7장 값 +0.0052가 다시 나와야 함) |
| E3 | H4 − H3m 짝 | `$PY -I -W ignore analysis_v15/R6_8b_seed3/pair2.py H4=out/v15/H4/eval/p_h4_replace.npz:H3m=out/v15/H4/eval/p_h3m_replace.npz` | `h4_pair.log` | 판정 보조 |
| E4 | H4 더하기 | `--cand H4=out/v15/H4/oof.npz:oof --mode add --take lora --w 0.1,0.2,0.3` | `h4_eval_add.log` | 보고만 (nested 줄) |

### 5.1 주 판정 (E1, SK Δ = 교체 구성 SK − v15 기준 SK, 프롬프트 150개 paired bootstrap)
| 판정 | 조건 |
|---|---|
| **채택 후보** | SK Δ ≥ **+0.007** 이고 95% 구간 아래 끝 > 0 → 커널·제출 여부는 S1이 정함 |
| **묶음 후보** | 0 < SK Δ < +0.007 ("잡음 안") |
| **기각** | SK Δ ≤ 0 |

- **1 SD 표기**: s = E1 도구 출력의 "OOF 차이의 SD". |SK Δ − 0.007| < s 또는 |SK Δ| < s이면 "문턱에서 1 SD 안"이라고 적습니다(서버 재평가는 S1이 정함).
- 로그의 "판정 입력" 줄(`ntl_eval.py` 출력)을 그대로 result.md와 보고에 옮깁니다.

### 5.2 짝 비교 (E3, 보고·판정 보조)
- H4 − H3m(시드 42, 같은 Stage 2 seed, 같은 교체 구성)의 SK Δ, 95% 구간, P(Δ > 0), fold 수, 고침·망침.
- **P(Δ > 0) ≥ 0.90이면 "새 행이 더함"**, 아니면 "새 행이 더한다고 가리지 못함"이라고 적습니다. 주 판정(5.1)은 바꾸지 않습니다.

### 5.3 함께 보고 (판정에 안 씀)
1. E1의 고침·망침, f, P(Δ > 0), Δ > 0 fold 수, 게이트 뒤·블렌드 Δ, OOF 차이의 SD.
2. 작은 묶음 경로 Δ(m3·m2·m1 평균, LB 제출의 필요 조건으로만).
3. E4 nested 줄(Δ, 구간, 고침·망침, f)과 w별 Δ.
4. 단독 OOF BA와 fold별 BA를 H3m(0.6164; 0.6093 / 0.6148 / 0.6407 / 0.6117 / 0.6056)과 나란히. Stage-1만 fold 0 BA(Stage 1b 100% 점)를 H3m 0.5630과 나란히. 단독 1순위가 H3m과 다른 비율.
5. Stage 1b 곡선 9점(0% ~ 100%)과 마지막 1/4 오름폭.
6. `budget_ladder.md`에 넣을 한 줄(이 문서는 표를 고치지 않음, S1 몫): `| Qwen3-8B-Base 앞 18층 L18A, 풀 전체 + 새 공개 행 38,193행 1 epoch 이어 학습 (예산 B + 새 데이터) | Stage 1b만 fold 0 | 단독 fold 0 | 단독 OOF | v15-H4 (PC) |`.

## 6. 산출물·삭제·보고

- 산출물 `out/v15/H4/` (git 제외, S1이 `wsl_sync.sh pull out/v15/H4/`): `oof.npz`(키 oof (2699, 18), test (3, 18) = fold 5개 평균, y, fold, ids, test_ids, labels), `h4_gpu_main.json`·`.log`, `run_main/`(Stage 1b 가중치 `ntl_lora_v15h4_stage1.pt`, fold 0~4 가중치·조각, 곡선 `ntl_lora_v15h4_stage1_val.jsonl`, `stage1_rows.npz`, `probe.json` 복사본), `eval/p_*.npz`.
- **삭제(판정 입력 뒤, 승인 없이)**: 이 가설이 만든 이어 하기 체크포인트 `out/v15/H4/run_main/*_ckpt*.pt`와 smoke 산출물 `out/v15/H4/smoke*/`만. 읽는 작업이 없는지 먼저 봅니다(`fuser`, `ps`). 경로·크기를 result.md "삭제함" 줄에 적습니다.
- **남김**: 최종 가중치(Stage 1b, fold 0~4)·OOF·로짓·로그·곡선·`eval/`, `h4_new_rows.parquet`(S1 입력). `out/v15/H3/`(H3m·H3m2·run_p0) 전부, 백본 두 개(`Qwen3-8B-Base`, `Qwen3-4B-Base`), 다른 가설 파일은 건드리지 않습니다.
- 문서: 코드·로그·`result.md`는 `analysis_v15/H4_newrows/`, 실험 기록은 `EXPERIMENTS.md` "실험 15-H4"(존댓말, 짧은 문장, 표).
- 진행 보고: Stage 1b가 끝나면(곡선 9점) S2가 `out/orchestration/wsl/outbox/H4_p0_<시각>.md`(진행 보고, 판정 아님)를 한 번 씁니다.
- 판정 보고(S2 → W팀장 `worker_done`): 판정 제안 → 핵심 숫자 표(Δ, 95% 구간, 고침·망침, f, 작은 묶음 경로 Δ) → design·결과 커밋 해시 → "판정 입력" 줄 원문 → 삭제함 줄 → 서버로 가져갈 경로와 md5 → GPU 사용 분 → `budget_ladder.md` 한 줄.
