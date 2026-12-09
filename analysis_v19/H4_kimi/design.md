# v19-H4 Kimi-K3 우도 단계 — 시간·입력·이득 셈과 판정 제안 (CPU, push 없음)

- 세션: T1 실험 v19-H4 (task_ae316dba7a56, dispatch ctx_baa33c0c5c0d). 상위 S1(ctx_e33261833b1a). 스펙 `out/orchestration/spec_T1_v19_H4.md`.
- GPU 0, Kaggle 0. CPU 셈 6번(각 10초 안, 1코어, 1GB 아래). 가중치 다운로드 0. 받은 것은 특징표·코드·메타데이터(아래 표)뿐.
- 외부 가중치: **없음**(이 셈에서). 만든다면 Kimi-K3 UD-Q1_0 GGUF 조각(공개, 남이 양자화·분할) — 12-09 14:2x 사용자 허용 범위.

## 0. 판정 제안 (한 줄)
**닫음.** 시간: A′가 남기는 0.37h 안에 Kimi 글 **0행**(Kimi 고정 비용만 약 0.44h). 입력: A′ 47 + 최소 4 = **51**. 기대: 우리 OOF 대리 nested **+0.0004**(고침 2 / 망침 1), 후보 쌍 전부를 맞히는 상한조차 **+0.0059** — 문턱 +0.005에 못 미침.

## 1. 가설 한 줄
A 최종 확률에서 Kimi와 GPT/Claude가 상위 2인 글만 Kimi-K3 우도로 다시 가르면(V1 GLM 우도 단계와 같은 꼴) Kimi 재현율이 올라 BA가 +0.005 이상 오른다.

## 2. 공개 자료 (slug · 올린 사람 · 라이선스 · 판/날짜)
| slug | 내용 | 라이선스 | 판/날짜 | 접근 |
|---|---|---|---|---|
| `rameshln/ntl-kimi-k3-q3-store` | (카드에 적힌 저장) | — | — | **403**(`datasets files`, 목록 검색에도 없음; rameshln 공개 저장은 mistral7b·graphscent 둘뿐) |
| `naotaka1128/ntl-kimi-k3-int3-t4` | (카드에 적힌 저장) | — | — | **403**(naotaka1128 공개 저장 없음) |
| `xerneas/kimik3-q1-ntl-segs-a/b/c` | Kimi-K3 unsloth UD-Q1_0 GGUF, 93층을 **4층 조각 23개**(seg00 17.5GB, seg01~21 각 20.1GB, seg22 26.2GB, **합계 약 466GB**), 조각마다 `ntl.layer_start/end` 메타, + `ntl-kimi-k3-segrun.patch`(68KB) | other(Kimi K3 License, Moonshot AI; MIT 비슷, 큰 MaaS 사업만 조건) | a 11-16 19:23, b 11-16 20:03 | 공개(파일 목록 읽음) |
| `markbarney/kimik3-q1-ntl-segs-a/b/c` | 위와 같은 크기의 거울 | — | 11-30 | 공개 |
| `tbn12321/kimi-k3-int3-t4-p0..p7-mirror2` | Kimi-K3 INT3 T4, 8조각 약 1.07TB | — | 12-01 | 공개(목록만) |
| `kuongan/ntl-bin-kimi` | Kimi용으로 빌드된 `ntl-segrun` + libggml/libllama(.so, 63MB), `KIMI_OK` | other | 11-22 | 공개(목록만, 빌드 출처 불명) |
| `teddybrown414/kimi-k3-likelihood-name-that-llm` | Kimi-K3 train 우도: `kimi_k3_train_features.csv`(1,934행, 24특징), scores npz, `kimi_score_kernel.py`, `run_report.json` | **CC BY 4.0** | 11-23 00:39 | 받음(3.4MB, 특징·코드) |
| `yuna5577/ntl-reference-lm-likelihood-features` | Kimi-K3 특징 2,394행(라벨마다 133) + 기준 LM 5개(Qwen3.5-2B, Qwen3-4B/8B-Base, Llama-3.1-8B, Gemma-4-12B) 특징 2,699행 | **CC0-1.0** | 11-27 03:15 | 받음(7MB, 특징·코드) |

- 공개 노트북: `kernels list --search kimi`·`kimi-k3`·`kimi likelihood` 세 번에서 Kimi 우도를 test에 쓰는 공개 노트북은 **없음**(0.730 스택들은 GLM 우도만). 코드는 teddybrown414의 `kimi_score_kernel.py`(데이터셋 안)를 읽음.
- 올린 사람 결론(teddybrown414 설명): **"Kimi-K3 평균 로그확률로 줄 세우면 Kimi가 쓴 글이 18개 중 10번째"** — 자기 글을 알아보지 못함. 접두사 셋을 바꿔도(prefix_check 304글) 같음.

## 3. 같은 러너로 돌릴 수 있나 → **A의 V1 이진으로는 못 돎**
- A V1 단계(`kernel_Apack` 셀 28~31): `v1_stage.py`(셀 29 `prefix_variant_stage.py`)가 `run_pipeline.py --segs <glob>`로 `ntl-segrun`(sha `a9e071e1…`, llama.cpp b12247 + segment 패치)을 조각마다 부름. 선택은 `--select-classes`(기본 GLM 둘)의 질량 순, 머리는 GLM 전용(`fit_and_predict_pb115`의 y3 = GLM-5.3/Flash, `marginal_logodds`도 GLM 두 칸 고정).
- Kimi-K3 GGUF arch는 **`kimi-k3`**(run_report 메타: 93층, n_embd 7168, 전문가 896개 중 16개, KDA형 `ssm_*` 텐서 + attention + `*_res_score`). b12247 이진은 이 arch가 없음. 공개 실행은 **unsloth/llama.cpp `dsv41-mxfp8-pin` 가지 + xerneas 패치(fuzz 3) + NTL_OT1 텐서 넘기기**로 따로 빌드(빌드 **2,338초 = 0.65h**). 대안은 `kuongan/ntl-bin-kimi` 미리 빌드한 이진(입력 +1, 빌드 출처 확인 안 됨).
- `run_pipeline.py`의 상태 폭 계산도 GLM 메타 키(`glm5-next.*`, `glm-dsa.*`)만 읽어 Kimi에서는 `NTL_STATE_WIDTH` 환경값이 필요(공개 코드는 seg1 출력 14,336, 마지막 입력 64,512). 마지막 조각은 2×T4에 안 들어가 seq-batch 4 + 텐서 넘기기 필요.
- 조각 스트리밍 방식(조각 하나씩 읽고 모든 글을 통과) 자체는 같음. 따라서 "새 이진 + 새 머리(Kimi 대 짝) + 새 선택 규칙"이 필요하고 V1 코드 재사용은 파이프라인 뼈대뿐.

## 4. 시간 셈 (공개 실측)
- teddybrown414 run_report(2×T4, `--pack --prefetch --seq-batch 8`, 최대 192토큰): 묶음 a 900글 11,390s, 묶음 b 1,034글 12,833s → **12.66초/글**(평균). 두 점 직선: **글당 10.80초 + 고정 1,594초(0.44h)**(조각 23개의 절편 합, 466GB 읽기). yuna5577 설명: 약 7초/글(고정 비용 따로 없음).
- **이미 `--pack`을 쓴 값**이라 A′의 1.4배 같은 추가 가속 근거 없음.
- 후보 행(우리 v19 OOF 대리, H9 0.3 / V17 0.7 판독기 log 확률의 상위 2): **Kimi + GPT/Claude가 상위 2 = 7.41%**(200/2,699) → test 4,000글이면 **약 296글**. Kimi + 아무 라벨 9.63% → 385글.

| 쓸 시간 | 10.80s/글 + 고정 1,594s(teddy 직선) | 12.66s/글(고정 없음, 낙관) | 7s/글(yuna, 낙관) |
|---|---|---|---|
| A′ 남는 0.37h (1,332s) | **0글**(고정만으로 넘침) | 105글 | 190글 |
| D″ 뒤 0.12h (432s) | **0글** | 34글 | 62글 |
| 후보 296글 전부 | 4,790s = **1.33h** | 3,747s = 1.04h | 2,072s = 0.58h |
| + 이진 빌드(입력 대신) | +2,338s | | |
- V1 덮개를 24.5% → 15%로 줄여 약 0.36h를 더 내면(H5 design 표: 15% +0.030 vs 20% +0.0315, 약 −0.0015) 0.73h → teddy 직선으로 약 97글(후보의 33%).
- 디스크(추정): 상태 f32, 글당 약 212행 × 폭 64,512 × 4B → 300글 약 16GB(/kaggle/temp). A 단계들 뒤라 여유 확인 필요.

## 5. 입력 수
- A′ `kernel-metadata.json`: datasets 27 + kernel_sources 10 + model_sources 9 + competition 1 = **47**.
- 더할 것: 조각 저장 3개(a/b/c, 거울도 3개) + Kimi 이진 1(또는 0.65h 빌드) + train 특징표 1(CC0/CC BY, 3~4MB라 노트북 payload로 넣으면 0) → **최소 +4 = 51**, 빌드로 바꾸면 +3 = 50(대신 시간 +0.65h). 기준 LM 특징을 쓰려면 Qwen3-8B-Base는 A에 이미 있음(+0).

## 6. 이득 셈 (우리 OOF 대리, 추정) — `kimi_proxy.py`, 로그 `logs/kimi_proxy_*.log`
- 기준: v19 구성(R18) `ntl_eval --readers H9…:oof,V17…:oof --readers-w 0.3/0.7 --xslot clean3=… --save` → SK BA **0.690186**(`logs/v19_base_save.log`, 재현 맞음). Kimi 재현율 0.58, 정밀도 0.731. 놓친 63개: GPT 22, Claude 22, 그 밖 19.
- 한 행 고침 = BA +1/2,700(+0.00037). +0.005 = 순 고침 약 14행. **후보 쌍(GPT/Claude) 전부를 맞히는 상한 = BA 0.696115(+0.0059)**, 후보 296글 전부를 돌렸을 때.
- Kimi 머리: GroupKFold(prompt_id) 5겹 로지스틱(kimi 대 나머지), OOF 점수. 쓰는 규칙 둘: (가) 후보 쌍에서 판독기 log-odds + w·점수로 다시 고름, (나) **SK 고정 + 머리가 강하게 반대할 때만 뒤집기**(문턱 t를 4겹에서 고르고 5번째에 적용, nested).

| 특징 | 행(Kimi) | AUC Kimi 대 GPT+Claude | 후보 쌍 안 AUC (판독기 0.93~0.95) | (나) nested Δ (고침/망침) | 덮개 1로 늘린 값 |
|---|---|---|---|---|---|
| teddy Kimi 24특징 | 1,934(150) | 0.557 | 0.445 | **+0.0000** (0/0) | +0.0000 |
| yuna Kimi 24특징 | 2,394(133) | 0.525 | 0.500 | −0.0007 (0/2) | −0.0008 |
| **yuna Kimi + (Kimi − Qwen3-8B, Kimi − Llama-8B) 차이** | 2,394(133) | **0.818** | 0.811 | **+0.0004** (2/1) | **+0.0004** |
| 대조: Qwen3-8B-Base만 | 2,394 | 0.720 | 0.693 | −0.0004 (0/1) | −0.0004 |
| 대조: Llama-3.1-8B만 | 2,394 | 0.717 | 0.703 | −0.0004 (0/1) | −0.0004 |
- (가) 규칙은 판독기 대리가 SK보다 약해 w=0에서 이미 −0.0026이라 모두 음수(best 0.0000, nested −0.0011 ~ −0.0033). 표는 (나)만.
- 읽기: Kimi 우도만으로는 Kimi를 거의 못 가름(AUC 0.53~0.56, 토론 765135의 Qwen 27B 0.63보다 낮음). 기준 LM과의 차이를 넣으면 0.82까지 오르지만, 후보 쌍 안에서는 판독기(0.93~0.95)가 이미 더 세서 SK가 틀린 행을 새로 고치는 수가 2개뿐.
- **기대(A 위, 추정)**: 후보 전부를 돌려도 +0.0004(구간 없음, 고침 2 / 망침 1은 ±√3 안). 0.37h 안에서는 0글 → **+0.000**. V1 덮개를 깎아 97글이면 +0.0001 − 0.0015 ≈ **−0.001**.
- 대리의 한계(추정): A 최종 확률은 우리 v19보다 세다(LB 0.73 대 0.659). A에서 Kimi 재현율은 0.49(공개 OOF)로 v19 0.58보다 낮아 고칠 행이 조금 더 있을 수 있으나, 후보 쌍 안의 판독기 AUC가 높은 구조는 같다고 봄. 상한 +0.017(반성 15회)은 재현율 0.49 → 0.80 가정이고, 이 셈의 Kimi 신호로는 그 길이 보이지 않음.

## 7. 판정 기준 (S1 신호로 만들 경우를 위해 숫자로 적음)
- 만들 조건(스펙): 기대 ≥ +0.005 **그리고** 시간·입력이 맞음. 지금: 기대 +0.0004, 시간 0글, 입력 51 → **셋 다 안 맞음 → 닫음 제안.**
- 다시 열 조건(결과 전에 적음): (1) Kimi 우도 test 특징표(4,000글)가 공개되어 GPU 0으로 붙일 수 있을 때, 또는 (2) 공개 OOF에서 Kimi+기준 LM 머리가 nested 순 고침 ≥ 14행(+0.005)을 보일 때. 그때도 SK 고정 규칙(나)으로 `ntl_eval.py` 입력을 만든다.
- 커널 초안은 만들지 않음(만들 만하지 않음). 만든다면 뼈대: A′ 셀 31 뒤 셀 하나 — 후보(Kimi + GPT/Claude 상위 2, 질량 순) → Kimi 이진(`kuongan/ntl-bin-kimi` 또는 빌드) + `run_pipeline.py`(NTL_STATE_WIDTH, 마지막 조각 seq-batch 4·NTL_OT1) → 24특징 + Qwen3-8B-Base 기준 특징 → 고정 train 특징표(yuna CC0)로 맞춘 로지스틱 → SK 고정 뒤집기(t는 OOF nested 값).

## 8. 파일
- `kimi_proxy.py`(대리 셈), `logs/v19_base_save.log`, `logs/kimi_proxy_{ted,yuna,yuna_ref,ctrl_q3_8b,ctrl_llama8b}.log`, `data/kimi_proxy_*.json`, `data/v19_sk_base.npz`(v19 SK 예측, 2,699행), `data/teddybrown414_run_report.json`(CC BY 4.0, 시간 근거).
- 받은 특징표·코드는 scratchpad에만(저장소에 넣지 않음). 삭제함: 없음(체크포인트·캐시를 만들지 않음).
