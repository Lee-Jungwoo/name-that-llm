# 실험 v18-H4 (나) 설계: Qwen3-14B-Base 앞 27층 nf4 판독기, H11 레시피 그대로 **Stage 1 풀만 다른 데이터(풀 D)** — 데이터 축 (이 PC RTX 3060)

작성: S2 "실험 설계 v18-H4 (WSL)" (task task_6f94401ff269, dispatch ctx_05ea10a59723, 상위 W팀장 = 이 PC Orca 코디네이터, 그 위 서버 S1), 2026-12-08.
위임: `out/orchestration/wsl/inbox/H4v18_pc_plan.md`(S1, 12-08 04:5x)의 **(나)**, W팀장 추가 안내. (가) H5 Stage 2 진단은 v16-H5 S2 몫이라 이 문서 밖입니다(`analysis_v18/H4a_h5_s2diag/`, `out/v18/H4a/`는 건드리지 않음).
**결과 전에 쓰고 커밋하는 문서입니다.** 3장(데이터 기준)·6장(시간 규칙)·7장(멈춤)·9장(판정 재료)의 숫자는 학습 결과를 본 뒤 바꾸지 않습니다. 결과 뒤에 덧붙이는 것은 "실행 기록" 절(탐침 값 등 실행 정보)뿐입니다.

외부 가중치: **`Qwen/Qwen3-14B-Base` 공식 원본(revision `0b0bd3732e2c374d483664439ea334928b65f304`, H6·H11과 같음)만.** LoRA·norm·머리는 우리 데이터로 처음부터 학습합니다. H11·H6·H5 가중치를 초기값으로 쓰지 않습니다. 남이 학습해 공개한 가중치·어댑터·임베딩·모델 조각은 블렌드·초기값·진단 재실행·제출 어디에도 쓰지 않습니다(사용자 결정 12-03/04/05). 유료 자원·외부 API 생성 없음, train.csv 내용을 외부로 보내지 않음.
데이터: 공개 **텍스트** 데이터셋만(3장 표: MIT, CC BY-SA 4.0, CC BY 4.0). 새로 받은 데이터셋 없음(이 PC에 있던 것만).

## 1. 가설과 바꾸는 요소 하나

- **가설**: 같은 데이터·같은 레시피로 학습한 판독기들은 계열을 바꿔도 오류가 겹칩니다(v16-H6 Mistral: 1순위 불일치 H9와 0.2849·H11과 0.2738, Qwen끼리 0.2912보다 작지 않음 → "데이터가 오류를 정함", S1 추정). 그래서 가장 센 판독기 레시피(H11: 14B 앞 27층, 단독 OOF 0.6376)를 그대로 두고 **Stage 1 풀만 다른 데이터로** 바꾸면, H11과 오류가 덜 겹치는 14B 판독기가 나와 v18 앙상블(H9 + H11 + X)에 더할 몫이 생깁니다.
- 참고 근거(DeBERTa, 예산 같음): v14-H49에서 nlm_pool_v5 군(우리 풀과 81% 겹침)과 우리 풀 무작위 같은 수 군의 1순위 불일치가 0.248·0.257로, 같은 풀 시드끼리(0.111·0.115)의 두 배였습니다. 단독 BA는 −0.0065(잡음 안), 교체 SK는 +0.0046이었습니다(`analysis_v14/H49_cleanpool/result.md`).
- **바꾸는 요소**: Stage 1 풀(지금 풀 230,950행 → 풀 D 137,473행). 3060이라 nf4(H6·H5 PC 판)이고, 그 밖 학습 설정은 H11과 같습니다(4장 표).
- 기대(추정, S1 위임): 단독 OOF는 H11보다 조금 낮을 수 있음(행 수 60%), 앙상블 안 몫은 오류 겹침에 달림. 판정은 서버 S1(9장).

## 2. 백본 (다시 받지 않음, sha256 대조 `logs/s2_sha256.log`, 12-08 04:3x)

| 항목 | 값 |
|---|---|
| 위치 | `/home/linux/jw/models/Qwen3-14B-Base/` (H6가 받음, 지우거나 덮어쓰지 않음) |
| revision | `0b0bd3732e2c374d483664439ea334928b65f304` (H6 design.md 2.1절, H11과 같음) |
| safetensors sha256 8개 | **모두 H6 design.md 2.1절 값과 같음**: 00001 `fd1c6d2c…63662b3a` · 00002 `92dbde5d…fd09a5` · 00003 `60945918…c1a804` · 00004 `dc3757a8…f9fbb5` · 00005 `10d1be9a…6285ce` · 00006 `c046e2c2…bc8294` · 00007 `27a80e8c…b19ed2a` · 00008 `73bcc7f1…af160f` |
| 그 밖 md5 (H6와 같음) | config.json `9a3272cf…`, model.safetensors.index.json `00e27550…`, generation_config.json `d3b11cef…`, tokenizer.json `3f99a313…`, tokenizer_config.json `5a655ca7…`, vocab.json `613b8e4a…`, merges.txt `72dacf1d…` |
| 라이선스 | Apache-2.0 (Qwen 공식) |

## 3. 데이터: 풀 D 고르기 (가장 중요, 학습 결과 전)

도구 `data_select.py`(CPU, 4스레드, 최대 RSS 4.3GB, 1.9분, 로그 `logs/data_select.log`, 요약 `out/v18/H4/h4v18_data_select.json`). 지문 원문은 출력하지 않습니다.
정규화 norm = `re.sub(r"\W+", " ", s.lower()).strip()`(train_h5.py·H49와 같은 식). "겹침"은 norm이 같은 행입니다.

### 3.1 고르는 기준 (숫자, 학습 결과 전)

| # | 기준 | 풀 D 값 | 통과 |
|---|---|---|---|
| C1 행 수 | ≥ 100,000행이고, 6장 시간 추정(frac 1.0)이 48시간 안 | **137,473행**, 추정 합 약 37h(6장) | ✓ |
| C2 라벨 분포 | 18라벨 모두, 라벨마다 ≥ 3,000행, 라벨 균형 가중치 최대 ≤ 지금 풀의 최대(3.623) | 최소 gemini-3.1-pro-preview 3,201 / 최대 gemini-3.8-flash 11,763, 가중치 0.649 ~ 2.386 | ✓ |
| C3 OOF(train) 겹침 | train 2,699행과 본문 같은 행 0, train prompt_id 행 0 | 0 / 0 (고정판 행은 지금 풀 규칙으로 이미 뺌, 새 출처 행은 R7 후보 거르기·markbarney "train 프롬프트 아님") | ✓ |
| C4 대리 행 겹침 | 대리(H41 2,700 + R7 3,595 = 6,295행)와 본문·프롬프트가 겹칠 수 있는 행 0 | 0 (3.3절: 고정판 행은 대리 후보가 아니었음, 풀 밖 행은 S1이 대리와 같은 prompt_key까지 뺀 `h4_new_rows`만, 그 밖 출처는 대리 후보 출처와 본문·프롬프트 겹침 0) | ✓ (대리 파일 직접 대조는 파일이 오면 T3에서) |
| C5 대회 test 겹침 | test.csv 3행과 본문 같은 행 0 | 0 (숨은 test는 볼 수 없음) | ✓ |
| C6 "다른 데이터" | 풀 D 행 가운데 지금 풀에도 있는 비율 ≤ 75%, 지금 풀 가운데 풀 D에 들어간 비율 ≤ 50% | **70.8%**(97,310 / 137,473), **42.1%**(97,310 / 230,950) | ✓ |
| C7 품질·출처 | 라이선스를 아는 공개 텍스트만, 앞선 감사(docs/12, open pool 관리자)가 뺀 행 제외 | 3.2·3.4절 | ✓ |

- 지금 풀(H5·H11 230,950행, 행 md5 묶음 `58d29eed…`)과의 겹침: **풀 D의 70.8%가 지금 풀에도 있고, 지금 풀의 57.9%(133,640행)는 풀 D에 없습니다.** 풀 D의 29.2%(40,163행)는 지금 풀 밖 공개 행입니다.

### 3.2 풀 D 구성

| 출처 | 행 | 라이선스 | 무엇 |
|---|---:|---|---|
| nlm_pool_v5 ∩ 지금 Stage 1 풀 | 97,310 | `dhruvtibarewal/nlm-matched-clean` MIT (행마다 상류 라이선스 `src`), 같은 행이 open pool(CC BY-SA 4.0 등)에도 있음 | 공개 노트북 저자의 다른 정제(정확·근접 중복 제거, train 본문 제거, 채팅·트레이스 코퍼스 뺌, 라벨 모델이 train에서 안 쓰는 문장 부호를 쓰는 지문 뺌). 라벨이 지금 풀과 다른 행 0 |
| `h4_new_rows` claude_code_gen | 13,279 | `ystsuji/ntl-stage1-pool-union-meta` CC BY-SA 4.0 | 공식 Claude Code 생성 Claude 5종 (docs/12 2.3절 채택) |
| `h4_new_rows` open_pool_20261130_new | 12,695 | open pool v18 판, CC BY-SA 4.0 / 행별 source_license | 고정판(11-18) 뒤에 더해진 행 (c0nn1e Vertex 3.7·3.8 짝 등) |
| `h4_new_rows` nlm_pool_v5 (감사 제외 뒤) | 8,252 | MIT (상류 라이선스) | 고정판 밖 v5 행 (maniceet GLM 등) |
| markbarney five-models-1k (glm-5.3 low 뺌) | 3,840 | CC BY 4.0 (생성 텍스트는 제공처 약관) | gemini-3.7 Vertex·glm-5.3-flash·kimi-k3 high·qwen3.8-max, open pool 프롬프트 (docs/12: markbarney 3.7 저드리프트 채택) |
| adisak kimi-k3 reasoning high (F2 거름) | 2,097 | CC BY 4.0 | Moonshot 공식 kimi-k3 high (docs/12 2.1절 "역대 최고 충실도") |
| **합** | **137,473** | | 묶음 md5 `16128deebd481d00200e990b8861ff0d`, 파일 `out/v18/H4/h4v18_stage1_pool.parquet` md5 `a489cd3999c571696dd9f0e0e7344757` |

- `h4_new_rows` = `out/v15/H4/h4_new_rows.parquet`(md5 `39fab83b…`, 38,193행, S1 입력, 읽기만): R7 대리 후보(정제 뒤 52,077행)에서 **대리 6,295행과 그 prompt_key를 가진 행을 모두 뺀 것**(inbox `H4_data.md`). v15-H4는 이 행으로 H3m Stage 1을 **이어** 학습해 잊음이 났고(Stage-1만 0.5630 → 0.4370), "섞어서 처음부터"는 재지 않았습니다. 이번이 섞어서 처음부터입니다.
- 라벨별 행 수 (지금 풀 → 풀 D): gpt-5.5 14,315 → 7,347 · gpt-5.6-luna 18,874 → 10,205 · gpt-5.6-sol 14,720 → 8,319 · gpt-5.6-terra 15,697 → 8,647 · gpt-6-astra 11,841 → 6,236 · gemini-3.1-pro-preview 10,513 → 3,201 · gemini-3.6-flash 18,447 → 6,250 · **gemini-3.7-flash 3,541 → 5,322** · gemini-3.8-flash 23,537 → 11,763 · claude-fable-5 12,764 → 8,986 · claude-opus-4-6 11,168 → 7,679 · claude-opus-4-8 12,158 → 8,315 · claude-opus-5 9,880 → 6,801 · claude-sonnet-5 13,218 → 9,282 · **qwen3.8-max 4,566 → 4,714** · glm-5.3 12,450 → 6,855 · glm-5.3-flash 12,745 → 8,681 · **kimi-k3 10,516 → 8,870**. 라벨 균형 가중치(행 수 / 18 / 라벨 행 수)는 그대로 씁니다.
- 길이(Qwen3 토크나이저, 접두 없이): 풀 D 평균 146.6·중앙 130·99% 321·최대 538·383 넘는 행 24 / 지금 풀 145.7·130·321·538·39 → 스텝당 시간은 같다고 봄.

### 3.3 대리 행과 겹치지 않는 근거 (C4)

- 대리 행(H41 2,700 + R7 3,595)은 **고정판 밖** 공개 행(open_pool_20261130 새 행 + ystsuji union의 nlm_pool_v5·claude_code_gen)에서만 뽑혔습니다(`analysis_v15/R7_proxy_wide/design.md` 2장). 그래서 고정판 행 97,310행은 대리 행이 아닙니다.
- 고정판 밖 행은 **`h4_new_rows`에 있는 것만** 씁니다. S1이 대리 행과 같은 prompt_key까지 뺀 목록입니다.
- "대리 위험" 집합 = 대리 후보 출처(고정판 밖 open-pool-v13·nlm_pool_v5·ystsuji filtered_v14 네 파일) 가운데 `h4_new_rows`에 없는 행: 본문 45,784개·프롬프트 키 10,852개. markbarney는 이 프롬프트와 같은 126행을 뺐고, 풀 D의 고정판 밖 행 가운데 대리 위험 본문과 같은 행은 0입니다. adisak·markbarney 행은 open-pool-v13에도 없습니다(0).
- 남은 틈: 대리 파일(`out/v14/H41/proxy/h41_proxy.parquet`, `out/v15/R7/proxy/r7_proxy.parquet`)은 이 PC에 없습니다. 코드 T3가 파일이 있으면 본문 겹침 0을 확인하고, 없으면 "None(파일 없음)"으로 기록합니다. 파일 요청은 `need`(기본값: 없이 진행).

### 3.4 뺀 것과 이유 (결과 전)

| 뺀 것 | 행 | 이유 |
|---|---:|---|
| 지금 풀 가운데 nlm_pool_v5에 없는 행 | 133,640 | "다른 데이터"(C6). 같은 공개 출처의 다른 정제를 따름 |
| `h4_new_rows`의 nlm_pool_v5 출처 gemini-3.7·kimi-k3·src ayhampar/*·prvsiyan/* | 3,967 | docs/12 5번·2.3절 감사(nlm_v5 3.7 −0.0234 리라우팅 위험, kimi fid 0.303, ayhampar fid 0.33, prvsiyan). 이 가운데 2,219행은 open pool 관리자가 `gemini37_unverified`로 뺀 행과 본문이 같음. 풀 D 안 `gemini37_unverified` 본문 0 |
| ystsuji openai_codex_gen | 31,911 | docs/12: drift 0.81~0.86, gpt-5.6-sol·terra −0.0132, 학습 제외 |
| gemini37_unverified (open pool v18) | 11,001 | 관리자가 경로 미확인으로 뺌 |
| colajia v1·v2 | | docs/12: drift 0.94, 18클래스 학습 제외 권장 |
| markbarney glm-5.3 (reasoning low) | 998 | docs/12 4번: glm-5.3 low 충실도 0.678 |
| adisak low | 2,080 | docs/12 2.1절: fid 0.753, 짝 정확도 하락 |
| `data/response-corpus` (olegzholobov) | | 라이선스 "Other, mixed source licenses"로 행별 판단이 어려움 → 모르면 쓰지 않음 |
| `data/aug_pairs/gen_*` (S5 NIM 생성 등) | | 우리 S5가 외부 API로 만든 행, 이 PC 학습 데이터 생성 금지 규칙과 출처 단순화를 위해 안 씀 |

### 3.5 다른 후보 (고르지 않음)

| 후보 | 행 | 지금 풀에도 있는 비율 | 안 고른 이유 |
|---|---:|---:|---|
| A. nlm_pool_v5만(대리 안전 부분) | 109,529 | 88.8% | 지금 풀과 너무 비슷(C6) |
| B. 풀 밖 새 행만(`h4_new_rows` + adisak + markbarney) | 약 40,000 | 0% | 행 수 부족(C1), 17라벨 치우침(qwen3.8-max는 markbarney 967행뿐), Stage 1 약 5,000스텝이면 예산 A급 약한 판독기 |
| C. 지금 풀 + 새 행 전부 | 약 271,000 | 85% | 다르지 않음(C6), 48시간에 frac 약 0.6 |
| D. open-pool-v13(v18 판) 전체 | 245,586 | 94% | 다르지 않음 |
| **풀 D** | **137,473** | **70.8%** | 고름 |

## 4. 구조와 설정 (H11 대비 바뀌는 것, 결과 전)

코드: `analysis_v16/H5_llama8b_l24/train_h5.py`(이 PC에서 풀 전체·5 fold·nf4·발산 멈춤으로 돈 판)를 **복사**해 `train_h4v18.py`로 만들고, Qwen3 부분(접두·패딩 151643, Qwen3Model)은 H6 `train_h6.py`와 같게 했습니다. 원본은 고치지 않습니다. 바꾼 줄에 `H4v18:`.

### 4.1 바뀌는 것 표

| 항목 | H11 (Colab A100) | **v18-H4 (나) (PC 3060)** |
|---|---|---|
| **Stage 1 풀** | 지금 풀 230,950행 (묶음 `58d29eed…`) | **풀 D 137,473행 (묶음 `16128dee…`, 3장)** |
| 정밀도 | bf16 (양자화 없음) | **nf4** (double quant, compute bf16), 임베딩 bf16, LoRA A·B fp32 (H6·H5 PC 판) |
| 층 | 앞 27층 | 앞 27층, **메모리 분기면 25층**(4.2) |
| Stage 1 스텝 | 28,869 (⌈230,950/8⌉) | **17,185** (⌈137,473/8⌉), stage1_frac은 6장 규칙(기대 1.0) |
| 마이크로 배치 | 탐침(A100 P3 8×1) | 탐침(3060, P1 2×4 / P2 4×2 / P3 8×1 / P4 1×8, 모두 checkpointing, ≤ 10.0GiB, 5% 동률 P2 → P3 → P1 → P4) |
| GPU 상한 | | 10.5GiB (`set_per_process_memory_fraction`) |
| 멈춤 | 발산(2판: 검증 손실 + 학습 EMA), 50% 출구 | 7장 (발산 + 62.5% BA 출구) |
| 그 밖 | 깊이 [2,4,6,8,12,16,20,27], LoRA r16·α32·dropout 0.05 q·k·v·o 108개, echo(접두 151643 + 지문 + "\n\n" + 지문, 사본당 383, 두 번째 사본만 풀링), 머리 Linear(5,120 × 8 → 18) dropout 0.1, 깊이마다 LayerNorm, lr 1e-4(머리·norm × 5)·warmup 10%·cosine, CE label smoothing 0.05, AdamW wd 0.01, clip 1.0, 라벨 균형 가중치, 실효 배치 8, 1 epoch, 배치 순서 길이순 묶음 + seed 42, Stage 2 fold 0~4 seed 42 2 epoch lr 5e-5 warmup 5%, test = fold 5개 평균 | **같음** |

- T2 기대값(27층): Qwen3Model, hidden 5,120, 원래 층 40, 남긴 층 27, Linear4bit 189, LoRA 108, 학습 파라미터 **14,974,994**(= 524,288 × 27 + 10,240 × 8 + 5,120 × 8 × 18 + 18, H11과 같음), 누락 키 0, 남는 키 144.
- 패키지: 새로 설치하지 않음(torch 2.15.0+cu132, transformers 5.24.1, bitsandbytes 0.50.2, accelerate 1.16.0; venv `/home/linux/jw/venv-ntl`).

### 4.2 메모리 탐침과 25층 분기 (결과 전)

- 추정(H6 S2 탐침 18층 실측에서 층 비례): nf4 가중치 18층 4.34GiB → 27층 약 5.8GiB(임베딩 bf16 1.45GiB + 층당 약 0.16GiB). P2(4×2) 18층 6.27GiB → 27층 약 7.9GiB, P3(8×1) 7.99 → 약 9.7GiB. 위임 추정 9~10GiB와 맞음.
- **분기 규칙**: 27층 탐침에서 후보가 **모두 OOM이거나 최대 메모리 > 10.0GiB**이면 코드가 `== H4v18 LAYER25 ==`와 `out/v18/H4/LAYER25.json`을 남기고 종료 코드 8 → `run_h4v18_gpu.sh`가 같은 실행 안에서 **앞 25층**(깊이 [2,4,6,8,12,16,20,25], LoRA 100, 학습 파라미터 13,926,418, 남는 키 166, 작업 폴더 `out/v18/H4/run_main_l25`)으로 다시 시작합니다.
  - W팀장 안내의 "탐침 > 11.5GiB면 25층"과의 관계: 이 카드는 빈 메모리가 약 10.8GiB이고 상한 10.5GiB를 걸므로 11.5GiB는 OOM으로만 나타납니다. 그래서 같은 뜻을 "후보 모두 OOM 또는 > 10.0GiB(이 PC 탐침 규칙)"로 적었습니다. 하나라도 10.0GiB 안이면 27층입니다.
  - 25층이면 판정 보고에 "25층(분기)"을 적습니다. 바뀌는 요소가 둘(풀, 층)이 되므로 S1이 볼 수 있게 합니다.

## 5. 순서 (`run_h4v18_gpu.sh` → `train_h4v18.py --stage main`, S3가 `nohup`, 같은 명령으로 이어 함)

0. CPU smoke(10장)가 통과한 커밋에서만, **W팀장의 "v18-H4 시작" 메시지를 받은 뒤**(S2가 S3에 전함) GPU를 띄웁니다. v16-H5와 (가)가 GPU를 다 쓴 뒤입니다.
1. 백본 읽기(T2), 풀 D 읽기·T3, 탐침(4.2), 48시간 규칙(6장) → `run_main/probe.json`.
2. **Stage 1**: 풀 D 1 epoch(또는 6장 (b)의 frac), 30분마다 체크포인트 `run_main/ntl_lora_v18h4_stage1_ckpt.pt`(LoRA·옵티마이저·일정·난수·누적 학습 초·학습 EMA 기록), 곡선 8점(12.5%마다, train fold 0 540행)과 7장 멈춤 점검. 끝나면 `run_main/ntl_lora_v18h4_stage1.pt`, Stage-1만 fold 0 로짓 `run_main/ntl_lora_v18h4_stage1only_fold0.npz`. 체크포인트는 판정 입력까지 남김.
3. **Stage 2**: fold 0~4, seed 42, 2 epoch, lr 5e-5. fold마다 `run_main/ntl_lora_v18h4_fold{k}_s42.pt`(LoRA·norm·머리), `run_main/ntl_lora_v18h4_oof_fold{k}_s42.npz`. fold 0이 끝나면 로그에 fold 0 BA(문턱 0.6252와 나란히, 기록만).
4. 합친 OOF **`out/v18/H4/oof.npz`** — H3m·H5 oof.npz와 같은 키·모양(`oof` (2699, 18) fp32, `test` (3, 18) fold 5개 평균, `y`, `fold`, `ids`, `test_ids`, `labels`).
5. 로그 `out/v18/H4/h4v18_gpu_main.log`(끝 `== H4v18 MAIN GPU DONE ==`, 실패 `== H4v18 FAIL ==`), 점검 `out/v18/H4/h4v18_gpu_main.json`(T1~T8, 시간, 탐침, 곡선, 학습 EMA). 끊긴 시간은 GPU 사용 분에 넣지 않고 로그에 적습니다.

## 6. 시간과 48시간 규칙 (GPU 승인 48h, 결과 전 고정)

- **추정(실측 근거)**: H6(14B 앞 18층 nf4, 이 PC) Stage 1 실측 약 4.39 s/스텝(P2 4×2) × 층 27/18 = **약 6.59 s/스텝**(위임 추정 6.5와 같음).
  - Stage 1 17,185스텝 × 6.59 ≈ **31.5h**, Stage 2 5 × 540스텝 × 6.59 ≈ **4.9h**, 예측(곡선 8 × 540 + fold마다 540 + 540 + 3 = 9,735행, 약 3.6행/초) ≈ **0.7h**, 읽기·탐침 약 0.3h → **합 약 37.4h** (위임 추정 44h보다 짧음: 풀 D가 지금 풀의 60%라 stage1_frac 0.75 없이도 1 epoch가 들어감).
  - 62.5% 곡선 점은 Stage 1 시작 뒤 약 19.7h(스텝 10,741), 50% 점은 약 15.7h(스텝 8,593)(추정).
- **규칙** (코드가 탐침 값으로 셈):
  - 예상 합계 = (Stage 1 × stage1_frac + Stage 2 5 fold + 예측) 탐침 s/스텝 기준 × **r = 1.166**. r = max(H3m 실측/탐침 1.166, H5 3.806/3.274 = 1.162, H6 4.39/4.034 = 1.088).
  - (a) ≤ 48h → stage1_frac 1.0. 탐침 s/스텝 약 7.3 이하이면 여기입니다(추정).
  - (b) > 48h → 48h에 맞는 가장 큰 frac(0.05 단위 내림, 0.95 ~ 0.5)으로 다시 셈. 로그 `H4v18 BUDGET <frac>`. 배치 순서(seed 42)의 앞 ⌈frac × 17,185⌉ 갱신에서 Stage 1을 끝내고 warmup 10%·cosine은 줄인 스텝 수로 잡습니다. S2가 `H4v18_need_*`(첫 줄 기본값 "stage1_frac를 48h 안으로 줄임(코드가 고른 <frac>)")를 쓰고 그대로 계속합니다.
  - (c) frac 0.5로도 > 48h → 시작하지 않음(`== H4v18 FAIL ==`), S2가 `need`(기본값 "시작 안 함").
  - (d) Stage 1 시간 예산 = 48 − (탐침 기준 Stage 2·예측 추정 + 0.5)h. 닿으면 체크포인트만 남기고 멈춤 → `need`(기본값 "Stage 2 하지 않음, 미결(예산 부족) 보고").
  - 진행 중 점검: 50% 점에서 "쓴 시간 + 남은 스텝 × 실측 s/스텝 + Stage 2·예측"이 48h를 넘을 것이 보이면 S2가 W팀장에게 status "결정 요청"(기본값: 계속, (d)가 막음).

## 7. 멈춤 규칙 (결과 전 고정, R23′: 곡선은 멈춤에만)

곡선 점 j = Stage 1 스텝의 12.5% × j(풀 1 epoch면 2,149 · 4,297 · 6,445 · 8,593 · **10,741** · 12,889 · 15,037 · 17,185), train fold 0 540행(Stage 1에 안 쓴 지문) 검증 손실·BA. 곡선 파일 `run_main/ntl_lora_v18h4_stage1_val.jsonl`(점마다 학습 EMA 구간 평균 `train_ema_mean`·`train_ema_n`).

| 규칙 | 멈춤 조건 | 표시 |
|---|---|---|
| (a) 손실 NaN·inf | 검증 손실 NaN·inf 또는 검증 로짓 NaN·inf 행 ≥ 1. 학습 중 비정상 손실 마이크로 배치 연속 20개 또는 Stage 1의 1% 초과 | `== H4v18 DIVERGE STOP ==` |
| (b) 검증 손실과 학습 EMA가 같이 오름 | 검증 손실 두 점 연속 오름(l[j−2] < l[j−1] < l[j]) **이고** 학습 EMA 구간 평균도 점 j−2 → j로 오름(값이 없거나 NaN이면 오른 것으로 봄). 검증 손실만 오르면 "기록만 하고 계속" | `== H4v18 DIVERGE STOP ==` |
| **(e) 62.5% 점 BA** | **점 5의 BA < 0.5307** (H11 62.5% 점 0.5407 − 0.01) | `== H4v18 CURVE STOP ==` |
| 그 밖 | 곡선 값은 기록만(H11 같은 점과 나란히). H5의 "(c) 50% > 25%"는 쓰지 않음 | |

- 학습 EMA = 갱신마다의 손실 EMA(감쇠 0.98); 구간 평균 = 앞 점 < 스텝 ≤ 이 점의 평균(H11 2판의 "구간 평균"과 같은 뜻, 로그 줄 대신 갱신마다).
- 멈추면 종료 코드 6, 멈춘 자리는 체크포인트에 쓰지 않음(마지막 정상 30분 체크포인트가 남음), `run_main/H4v18_DIVERGED.json`이 있으면 같은 명령으로 이어 하지 않음. S3가 S2를 깨우고, S2가 W팀장에게 status "결정 요청: v18-H4 멈춤"(첫 줄 기본값 "**멈춘 채로 둠, GPU 더 안 씀, 판정 입력 없음**")과 함께 worker_done(판정 입력 없음).
- (e)의 위험(결과 전 적음): 풀 D는 지금 풀의 60%라 62.5% 점이 스텝 10,741로 H11 62.5% 점(18,044)보다 이릅니다. 일정(warmup·cosine)이 상대 비율이라 같은 비율 점끼리 비교하지만, 같은 스텝 수가 아니어서 H11보다 낮게 나올 수 있습니다(H11 37.5% 점 10,826스텝 0.4833). nf4도 다릅니다(H5 nf4 Llama 50% 점은 H3m보다 +0.017). 문턱은 위임 그대로 둡니다.
- Stage 2 fold 0 < **0.6252**(H11 fold 0 0.6352 − 0.01)이면 S1이 커널 틀을 만들지 않습니다(기록, S1 판단). PC는 멈추지 않고 fold 1~4를 끝내 5 fold 단독 OOF를 냅니다.
- 체크포인트 30분마다(`stage1_ckpt_min` 30).

## 8. 산출물 (`out/v18/H4/`, S1이 `wsl_sync.sh`로 가져감)

| 파일 | 내용 |
|---|---|
| `oof.npz` | 5 fold 단독 OOF 로짓 (H3m·H5 oof.npz와 같은 키) |
| `run_main/ntl_lora_v18h4_fold{0..4}_s42.pt` | fold 어댑터 5개 (Kaggle 추론용, LoRA·norm·머리; 14B 몸통 없음) |
| `run_main/ntl_lora_v18h4_oof_fold{k}_s42.npz` | fold 로짓 조각 |
| `run_main/ntl_lora_v18h4_stage1.pt` | Stage 1 최종 |
| `run_main/ntl_lora_v18h4_stage1_val.jsonl`, `…_stage1only_fold0.npz`, `probe.json` | 곡선 8점(학습 EMA 포함), Stage-1만 fold 0 로짓, 탐침 |
| `run_main/ntl_lora_v18h4_stage1_rows.npz` | **Stage 1 풀 행 목록**(행 md5·라벨, 코드가 씀) |
| `h4v18_stage1_pool.parquet`, `h4v18_data_select.json` | 풀 D 자체(본문·라벨·출처·지금 풀에 있는지)와 고르기 숫자 |
| `h4v18_gpu_main.log`, `h4v18_gpu_main.json` | 로그·점검 |

## 9. 판정 재료 (결과 전 고정, 판정은 서버 S1)

- **앙상블 판정은 서버 S1**(v18 기준 = H9 0.4 + H11 0.6 + clean3 X, nested). 이 PC에는 H9·H11 OOF·clean3 X가 없어 E1을 돌리지 않습니다.
- 이 PC가 내는 것:
  1. 5 fold 단독 OOF BA(2,699행)·fold별 BA를 **H11 0.6376**(fold 0.6352 / 0.6407 / 0.6370 / 0.6416 / 0.6333), H3m 0.6164, H5(v16-H5 결과)와 나란히.
  2. Stage 2 fold 0 BA와 문턱 0.6252.
  3. 곡선 8점(H11 같은 점과 나란히), Stage-1만 fold 0 BA(H11 0.5741).
  4. 참고(판정에 안 씀): `PY=/home/linux/jw/venv-ntl/bin/python; $PY -I -W ignore tools/eval/ntl_eval.py --allow-mismatch --cand H4v18=out/v18/H4/oof.npz:oof --mode replace --slot lora` → `logs/h4v18_eval_replace.log`. SK Δ, 95% 구간, P(Δ>0), 고침·망침, f, 작은 묶음 경로 Δ, "판정 입력" 줄 원문(도구의 규칙 줄은 v15 lora 교체 기준이라 참고). H11 교체 +0.0163(고침 181 / 망침 137, f 0.1178)과 나란히.
  5. H11과의 1순위 불일치(오류 겹침)는 H11 OOF가 이 PC에 없어 S1이 셉니다(요청 `need`, 기본값: 서버에서).
- 발산·(e) 멈춤이면 판정 입력 없음("멈춤"으로 보고). 6장 (d)로 Stage 1을 못 끝내면 "미결(예산 부족)".
- `budget_ladder.md` 예산 B 표에 넣을 한 줄(S1 몫): `| Qwen3-14B-Base 앞 27층 nf4 LoRA attention, echo, lr 1e-4·warmup 10%, **풀 D 137,473행** (L27A, 데이터 축) | <Stage-1만 fold 0> | <단독 fold 0> | <단독 OOF> | v18-H4 (나) (PC) |`.

## 10. CPU smoke (코드 경로만, GPU 전, `smoke_cpu_h4v18.py` → `logs/smoke_cpu.log`)

작은 무작위 Qwen3(40층, 은닉 64, 실제 Qwen3-14B 토크나이저, seed 0으로 새로 만듦, 남의 가중치 아님) + 실제 풀 D(T3 대조, 640행으로 자름). 4스레드, 하위 실행 최대 RSS 1.58GB. **결과: 점검 82개 통과, 48.5분**(12-08 06:22, `logs/smoke_cpu.log`).

| 칸 | 보는 것 |
|---|---|
| U1·U2·U3 | 27층 자르기(남는 키 144, 은닉 상태 = 40층 모델), T2 기대값 식(27층 14,974,994 / 25층 13,926,418), 48시간 규칙 (a)(b)(c) 식, 메모리 실패 = 25층 분기 조건, 풀링 마스크 |
| A·A0 | 설정 줄, T1·T2·T3(풀 D 137,473행·묶음 md5·train/test 0·지금 풀에도 있는 행 97,310)·T5(첫 토큰 151643), 탐침, 체크포인트(학습 EMA 기록 포함), T3 실패면 학습 전에 멈춤 |
| B·B2 | 이어 하기 → Stage 1 끝 → 곡선 8점(학습 EMA 구간 평균) → Stage 2 fold 0~4 → oof.npz 키·모양 = H3m, fold 0 문턱 줄, 다시 돌려도 다시 학습 안 함, ntl_eval이 읽음 |
| C | 48시간 규칙 (b) 실제 경로(frac 저장·이어 하기), (c) 시작 안 함 |
| D | (b) 검증 손실 두 점 오름 + EMA 오름 → 멈춤, EMA 내림 → 계속, (a) NaN → 멈춤, 학습 NaN 20개 → 멈춤, 멈춘 뒤 이어 하지 않음 |
| E | (e) 62.5% 점 BA 0.50 → CURVE STOP, 0.54 → 계속 |
| L·W | 25층 분기(27층 가짜 OOM → 종료 코드 8, LAYER25.json → 25층 T2), run_h4v18_gpu.sh 종료 코드 처리와 25층 다시 시작 |

끝 표시 `### H4v18 SMOKE 통과`. smoke 산출물은 `out/v18/H4/smoke/`(판정 뒤 삭제).

## 11. 지우기·보고

- **지움(판정 입력 뒤, 승인 없이, 이 가설이 만든 것만)**: `out/v18/H4/run_main/ntl_lora_v18h4_stage1_ckpt.pt`(이어 하기), `out/v18/H4/smoke/`. 지우기 전에 `ps`·`fuser`로 읽는 작업이 없는지 봅니다. 경로·크기를 result.md "삭제함" 줄에. 멈춤·미결이면 체크포인트를 남깁니다.
- **지우지 않음**: 최종 가중치·OOF·로짓·로그·곡선·풀 D 파일·result.md, 백본(Qwen3 셋·Llama-3.1-8B·OLMo-2), `data/` 전부, `out/v15/*`(H6 체크포인트 포함, 읽기만), `out/v16/H5/`·`analysis_v16/`, v18-H3·v17-H2·(가) 파일, `inbox_hold/`(H7 다시 시작 안 함).
- 문서: `analysis_v18/H4_14b_data/result.md`, `EXPERIMENTS.md` "실험 18-H4"(존댓말, 짧은 문장, 표).
- 보고: ready 뒤 S3 "v18 실험 H4 (WSL)"를 띄움(GPU는 W팀장 "v18-H4 시작" 메시지 뒤). GPU 시작하면 W팀장에게 status, 50%·62.5%에 `H4v18_curve_*`, 끝나면 worker_done(판정 제안 → 숫자 → 커밋 → 판정 입력 줄 → 삭제함 → 받을 경로·md5 → GPU 분 → budget_ladder 줄 → 외부 가중치 줄 → 데이터 줄).

## 실행 기록 (실행 정보, 판정 기준과 무관; 결과 뒤 덧붙임)
- 12-08 04:2x data_select.py 첫 실행은 감사 제외 전 판(141,440행, 최대 RSS 9.1GB — GPU 학습 중 6GiB 규칙을 넘었음, 기록). 감사 제외(3.4절)를 넣고 메모리를 줄여 04:4x 다시 실행(137,473행, 4.3GB). 첫 판 로그 `logs/data_select_v1_before_audit.log`. 학습 결과와 무관한 데이터 고르기 단계입니다.
- 12-08 05:3x CPU smoke 1회: 82개 중 2개 실패(D1x). 코드는 맞게 점 6에서 "기록만 하고 계속"했으나, smoke 칸이 점 7·8 가짜 값을 주지 않아 작은 모델의 실제 손실·EMA가 점 7에서 진짜 (b) 멈춤을 냄 → smoke 칸만 고침(점 7·8 가짜 값, 8점 모두 '계속' 확인). 코드는 고치지 않음. 1회 로그 `logs/smoke_cpu_run1_d1x_case_bug.log`. 다시 돌려 82개 통과(06:22).

## 덧붙임 (12-08 19:2x, R18, 결과를 보기 전): 주 입력 비교 기준 = v19 구성

S1 inbox `H4v18_v19_baseline.md`(12-08 19:2x, W팀장 전달)대로 덧붙입니다. S2는 이 절을 커밋하기 전까지 곡선 파일(`run_main/ntl_lora_v18h4_stage1_val.jsonl`, 이 시각 3점)과 학습 로그의 곡선 줄을 보지 않았습니다. 9장의 "v18 기준"은 아래 v19 기준으로 바뀝니다. 그 밖(3장 데이터, 6장 시간 규칙, 7장 멈춤과 62.5% 점 BA < 0.5307, fold 0 문턱 0.6252)은 그대로입니다.

- **주 입력 비교 기준 = v19 구성: H9 0.3 / V17H1 0.7 + clean3 X.** OOF 구성 SK **0.690186**, nested 바꾸기 **0.6880**. v17-H1 커널 LB 0.659로 v19가 시작됐습니다. 판정(앙상블 안 Δ)은 서버 S1이 이 기준 위에서 합니다. 규칙 원문은 서버 `out/orchestration/spec_v19.md`(= spec_v18을 이어받음)입니다.
- 카드 번호는 v18-H4 그대로입니다.
- 층 수: S1 문장에는 "25층"이라 적혔지만, 실제 실행은 **27층(L27A-Q14)**입니다. 탐침 P2 7.95GiB로 25층 분기(4.2절)를 타지 않았습니다(S3 시작 보고, 12-08 06:39). 설계는 27층 그대로 둡니다.
- 이 PC가 내는 판정 재료(9장 1~4)는 바뀌지 않습니다. `ntl_eval.py --mode replace --slot lora`는 이 PC의 참고값이며, v19 구성 위의 Δ가 아닙니다.

## 실행 기록 (멈춤)
- 12-08 06:39:49 GPU 시작(27층, P2 4x2 6.582 s/스텝, frac 1.0 규칙 (a), 예상 43.26h). 곡선 5점 모두 "계속"(62.5% 점 BA 0.5426 ≥ 0.5307). **사용자 지시로 12-09 03:26 Stage 1 10,802/17,185(체크포인트 저장 직후, W팀장 SIGTERM)에서 멈춤. 이어 하기는 Colab(S1).** GPU 약 1,247분. 미결이라 판정 입력이 없고, 체크포인트와 산출물은 지우지 않았습니다. 이어 하기 요건은 `out/orchestration/wsl/outbox/H4v18_stopped.md`에 있습니다.

## 덧붙임 (12-09, 결과 전): PC → Colab 이어 하기 (T1 "실험 v18-H4 이어 하기", task task_1f1a3dd80776)

사용자가 12-09 03:3x에 PC(WSL)를 내렸고, Stage 1은 10,802/17,185스텝 체크포인트(md5 `32d74760…`)에서 멈췄습니다(`out/orchestration/wsl/outbox/H4v18_stopped.md`). S1 지시(`out/orchestration/spec_T1_v18_H4colab.md`)대로 **같은 실험을 Colab에서 이어** 끝냅니다. 이 절은 Colab VM을 띄우기 전, 점 6 이후 결과를 보기 전에 씁니다. 3장 데이터, 6장 시간 규칙(Stage 1 예산 41.822h는 누적 train_sec), 7장 멈춤(점 6·7·8의 (a)(b), fold 0 문턱 0.6252), 9장 판정 재료(주 입력 = 위 R18 v19 기준 덧붙임 3a78d2a)는 그대로입니다.

### 바뀌지 않는 것 (S1 12-09)
- **nf4 그대로**(bitsandbytes `quant_4bit=True`, double quant, compute bf16, 임베딩 bf16, LoRA fp32). U3(Colab bf16)는 새 학습 대상 규칙이고, 이어 하기는 그 예외입니다. bf16 백본으로 바꾸면 새 실험이므로 하지 않습니다.
- probe.json은 다시 재지 않습니다(PC 값 P2 4 x 2, md5 `10c5f26f…`, `apply_probe` assert). 배치 4 x 2·stage1_frac 1.0·행 137,473·스텝 17,185는 체크포인트 assert가 봅니다. NTL_CFG는 쓰지 않습니다(늘 `{}`).
- 외부 가중치: 없음. 공식 `Qwen/Qwen3-14B-Base` revision 0b0bd373(VM이 받고 sha256 8개를 2장 값과 대조)과 우리 LoRA 체크포인트만.

### 실행 사본 (`make_h4v18c_run.py` → `train_h4v18c_run.py`, v15-H6c 틀, 원본 train_h4v18.py md5 `20360d93…`는 고치지 않음)
| 바꾼 것 | 내용 |
|---|---|
| 경로 | `H4C_ROOT`(VM `/content/repo`), 백본 기본 `/content/models/Qwen3-14B-Base`. 산출 `out/v18/H4/`, 작업 `run_main/`, tag v18h4 그대로 |
| VM 멈춤 | `NTL_STOP_AT`(VM_START + STOP_H) − 10분이면 Stage 1은 갱신 경계에서 체크포인트 저장 후 `== H4v18 VM STOP ==`(종료 코드 3). Stage 2는 fold 시작 전에 남은 분 < 필요 분(마지막 초/스텝 × 540 ÷ 60 × 1.15 + 8분, 없으면 60분)이면 VM STOP. 끝난 fold는 다음 VM에서 읽기만 |
| 이어 하기 점검 (S1 12-09) | 체크포인트 스텝이 10,802일 때(첫 Colab VM) 학습을 잇기 전에 그 가중치로 fold 0 540행 검증 손실·BA를 한 번 재서 **PC 62.5% 점(스텝 10,741) 1.2032 / 0.5426**과 비교. **손실 또는 BA의 |차이| > 0.02(추정 허용)**이거나 로짓 NaN·inf 행이 있으면 `== H4v18 RESUME MISMATCH ==`(종료 코드 4), 체크포인트를 새로 쓰지 않고 멈춘 뒤 S1에 알림(이어 하지 않음). 결과는 `run_main/H4c_resume_check.json`, gpu json `checks.H4c_resume`. bitsandbytes·torch 판 차이(nf4 커널)를 보는 점검입니다. 점 5와 61스텝 차이는 허용 안에 든다고 봄(추정) |
| 기록 줄 | 정밀도 줄(GPU·capability), Stage 1 배치 순서 해시(VM마다 같아야 함), 시작 줄의 NTL_STOP_AT |

### GPU
- **L4**(sm 8.9, 22.5GB; A100도 같은 bf16 경로라 됨). 최대 메모리 8.11GiB·상한 10.5GiB 그대로.
- **T4는 쓰지 않습니다**(S1 문장 "L4나 T4"와 다름): PC 코드가 bf16 autocast(sm ≥ 8)를 assert하고, T4에서 돌리려면 fp16 autocast + GradScaler로 바꿔야 해 nf4 compute dtype이 바뀝니다(bf16 → fp16, 마지막 norm을 쓰지 않는 은닉 상태라 넘침 위험). 그것은 "nf4 그대로 이어 하기"가 아니라 정밀도 변경이므로 하지 않습니다. 실행 사본은 T4에서 시작 assert로 멈춥니다.
- 세션: S4 **대기 4**. 12-12 00:00 전에는 ntl- 1세션(v18-H9 L4가 씀). 그 세션이 비면(H9 끝) 같은 L4 VM을 `vm_handover.py`로 넘겨 받으면 14B 베이스를 다시 받지 않아도 됩니다.
- VM: `STOP_H` 기본 **2.0h**(S1 "VM 2h 단위"). S4가 더 긴 VM(최대 3.7h)을 줄 수 있으면 그만큼 준비 몫이 줄어듭니다.

### 시간 추정과 GPU 상한 (VM 전 추정; 첫 VM 실측으로 다시 셈해 결과 전에 덧붙임)
- L4 초/스텝(추정): v15-H6c(14B 18층 nf4 4 x 2, L4) 실측 약 2.7 s/스텝 × 27/18 ≈ **4.05 s/스텝**(PC 3060 6.58의 0.62배).
- 남은 일: Stage 1 6,383스텝 × 4.05 ≈ 7.2h, 곡선 점 6·7·8 예측, Stage 2 5 fold × 540스텝 × 4.05 ≈ 3.0h, 예측 약 0.4h → **계산 약 10.6h**.
- VM 2h마다 준비(GPU·올리기·베이스 29.5GB 받기·sha256) 약 0.4h + 멈춤 여유 10분 → 쓸 수 있는 몫 약 1.4h. Stage 2는 fold 하나 약 50분이라 VM 하나에 fold 하나(추정). → VM 약 11개 × 2h ≈ **22h**, × 1.2 = **약 26h**(추정, 30h 안). 3.7h VM이면 약 5개 ≈ 18.5h(추정).
- 규칙: 첫 VM의 실측 초/스텝(로그 `[stage1] … 분`과 스텝 차이)으로 같은 식을 다시 셈하고 **셈 × 1.2를 GPU 상한**으로 이 절 아래에 결과 전에 덧붙입니다. 30h를 넘으면 S1에 status "결정 요청"(기본값: 계속).
- Stage 1 예산(설계 6장 (d)) 41.822h는 누적 train_sec(PC 20.577h)로 셉니다. Colab 몫은 남은 21.2h 안이라 걸리지 않습니다(추정).

### 데이터 확인 (12-09, 학습 결과와 무관)
- 대리 행 파일(3.3절의 남은 틈)은 서버에 있어 VM에 올립니다. 서버에서 미리 셈: 풀 D 본문(정규화)과 `out/v14/H41/proxy/h41_proxy.parquet` 2,700행 겹침 **0**, `out/v15/R7/proxy/r7_proxy.parquet` 3,595행 겹침 **0**. VM의 T3도 같은 값을 assert합니다.

### 산출·삭제 (8·11장에 더함)
- Colab 로그 `out/v18/H4/main.log`(VM마다 `vmlogs/main_vm<n>.log`), `vmlogs/`, `fetch.log`. PC 로그 `h4v18_gpu_main.log`는 그대로 둡니다.
- 첫 VM 전에 PC 파일(체크포인트·곡선·probe·gpu json)을 `out/v18/H4/pc_backup/`에 복사해 둡니다. 판정 입력 뒤 체크포인트와 함께 지웁니다(`pc_backup/`의 체크포인트, `out/v18/H4/smoke_h4c/`, `out/v18/H4/work/`). 미결·멈춤이면 남깁니다.
- CPU smoke: `smoke_cpu_h4c.py`(작은 무작위 Qwen3, 실제 풀 D T3, 이어 하기·어긋남·VM STOP·fold 앞 VM STOP·끝까지), 로그 `logs/smoke_cpu_h4c.log`, expq.

## 실행 기록 (멈춤 R20‴, 12-09 10:3x; 판정 기준과 무관)
S1 msg_cdc2c150f9f5(spec_v19 R20‴·R34, S8 반성 14회): Colab이 12-09 08:55부터 GPU를 거절해 held 카드는 S1이 다시 고를 때까지 **멈춘 채, 체크포인트 보존**. Colab 이어 하기는 **시작하지 않았습니다**(S4 대기 4, VM 0개, Colab GPU 0분, 이어 하기 점검·곡선 점 6 이후 결과 없음). 판정 입력이 없으므로 아무것도 지우지 않았습니다.

**체크포인트·입력 (서버, 그대로 둠)**
| 파일 | 바이트 | md5 |
|---|---|---|
| `out/v18/H4/run_main/ntl_lora_v18h4_stage1_ckpt.pt` (Stage 1 10,802/17,185, 옵티마이저·스케줄러·RNG·EMA·train_sec 20.577h) | 180,128,779 | `32d747608853b335ec9f31fbd4cebd27` |
| `out/v18/H4/run_main/ntl_lora_v18h4_stage1_rows.npz` | 18,696,830 | `d5cc19d5d8765143ae1f45290898fa48` |
| `out/v18/H4/run_main/ntl_lora_v18h4_stage1_val.jsonl` (곡선 점 1–5) | 1,419 | — |
| `out/v18/H4/run_main/probe.json` (P2 4 x 2) | 2,582 | `10c5f26fabff072a598990e1b4f363e5` |
| `out/v18/H4/h4v18_stage1_pool.parquet` (풀 D 137,473행) | 70,785,719 | `a489cd3999c571696dd9f0e0e7344757` |
| `out/v18/H4/h4v18_gpu_main.json` (PC) / `h4v18_gpu_main.log` | 5,854 / 20,299 | `144ac91871a86c8f8c2bfa9441de2c57` / — |
| 실행 사본 `analysis_v18/H4_14b_data/train_h4v18c_run.py` | — | `69572c6d45ec82e8bb3358d6efbff679` |
| smoke 산출 `out/v18/H4/smoke/`(작은 모델, smoke_h4c가 씀) · `out/v18/H4/smoke_h4c/` | 390,803,524 · 123,222,105 | 남김(판정 입력 뒤 지울 목록) |

**다시 고르면 이을 명령 (새 워커)**
1. S4에 `analysis_v18/H4_14b_data/req/s4_request_colab.md`(md5 `3832282f…`, 커밋 1863268)를 그대로 다시 냄: L4(A100도 됨, T4 안 됨), `GPUS="L4 L4"`, `STOP_H` 2.0(최대 3.7), NTL_CFG 없음, "외부 가중치: 없음". 절차는 `analysis_v18/H4_14b_data/colab/README.md`(`get_gpu.sh` → `bootstrap.sh` → `fetcher.sh`·`pinger.sh`, 같은 VM 넘겨받기 `vm_handover.py`).
2. `bootstrap.sh`가 실행 사본을 다시 만들어 대조하고, 첫 VM 전에 PC 파일을 `out/v18/H4/pc_backup/`에 복사(체크포인트 md5 `32d74760…` 확인)한 뒤 VM에서 `python -u /content/repo/analysis_v18/H4_14b_data/train_h4v18c_run.py --stage main --struct L27A-Q14`(H4C_ROOT=/content/repo)를 돌립니다. VM이 끝나면 `vm_chain.py`가 같은 명령으로 이어 갑니다(종료 코드 3 VM STOP → 다음 VM, 4 어긋남·6 곡선 멈춤·1 실패 → 멈추고 S1).
3. 첫 VM: `H4c 이어 하기 점검 … -> 맞음/어긋남` 줄(PC 62.5% 점 1.2032 / 0.5426, 허용 ±0.02)과 vm_setup의 판 줄을 읽고, 실측 초/스텝으로 위 덧붙임의 식을 다시 셈해 **GPU 상한 = 셈 × 1.2**를 결과 전에 덧붙임(30h 넘으면 S1 결정 요청, 기본 계속).
4. 이후 덧붙임의 곡선 점 6·7·8, Stage 2 5 fold(fold 0 문턱 0.6252 기록만), OOF → `tools/eval/ntl_eval.py`(주 입력 = R18 v19 기준 3a78d2a), result.md·EXPERIMENTS.md "실험 18-H4", 삭제(`pc_backup/` 체크포인트, `run_main/` 체크포인트, `smoke/`, `smoke_h4c/`).

**남은 GPU 셈 (추정, 실측 아님)**: Stage 1 6,383스텝 + 곡선 점 6·7·8 + Stage 2 5 fold × 540스텝 + 예측. L4 약 4.05 s/스텝(추정)이면 계산 약 10.6h, 2h VM 약 11개 ≈ 22h → × 1.2 ≈ **26h**; 3.7h VM이면 약 18.5h. 쓴 GPU: PC 3060 약 1,247분, Colab 0분. Stage 1 예산 41.822h 중 누적 train_sec 20.577h 씀.
