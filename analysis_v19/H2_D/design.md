# v19-H2 설계: D = A + 공개 27B 판독기 Run 6A-closest (몫 0.15 고정, 마감 가드)

작성: T1 "실험 v19-H2" (task_f1eb8faf29a4, dispatch ctx_faf133d0b51f), 2026-12-09 10:3x KST. 근거: `out/orchestration/reflection_20261209-1020.md` 1.2·3.2, `spec_v19.md` R31′·R34·R8″, 카드 `analysis_v19/hypotheses_v19.md` v19-H2 줄.

## 0. 한 줄

- **가설**: A(공개 0.730 사본, `analysis_v18/H6_public/kernel_A`)의 최종 확률에 공개 Qwen3.8-27B 판독기(Run 6A-closest, fold 0 0.711, 혼자 LB 0.648)의 확률을 몫 0.15로 섞으면 LB가 A보다 오른다.
- **바꾸는 요소 하나**: A 끝에 27B 칸 하나를 덧붙여 확률 공간에서 `P_D = 0.85 · P_A + 0.15 · P_27B`. A 부분 셀은 바이트까지 같습니다.
- **학습 GPU 0.** Kaggle 쿼터만 씁니다(smoke + D 커밋 ≤ 1.0h).
- **비교 대상**: 같은 날 같은 코드의 A 제출 LB(R31). OOF는 없습니다(A 스택의 OOF가 없음). 그래서 판정은 LB 띠로만 합니다(R31′).

## 1. 외부 가중치 (R34 기록 줄, 12-09 10:3x 메타데이터만 조회 — 가중치 받지 않음)

| 입력 | 올린 사람 | 라이선스 | 판(조회 시각 최신) | 쓰는 것 | 대회 규칙 |
|---|---|---|---|---|---|
| `tarunnn123/ntl-run6a-closest-fold0` | tarunnn123 (팀 Shilbii) | **Apache-2.0** | 파일 2개, 12-06 11:44 UTC 생성. `adapter_model.safetensors` 467,431,840 B, sha256 `6a1c5d675bebf6fd49b36bf548a6cde27cd190f1f42de3ac294948d8824ae229`(설명 글). `adapter_config.json` 481 B | LoRA r16·α32 + 머리 18 | 맞음(공개·모두에게 공유, 설명 글) |
| `nischaydnk/ntl-27b-nf4-shard1` | nischaydnk | Apache-2.0 | `model-00001-of-00004.safetensors` 3,967,729,345 B, 11-08 | NF4 몸통 1/4 | 맞음 |
| `nischaydnk/ntl-27b-nf4-shard2` | nischaydnk | Apache-2.0 | `model-00002…` 3,973,498,935 B, 11-08 | 2/4 | 맞음 |
| `nischaydnk/ntl-27b-nf4-shard3` | nischaydnk | Apache-2.0 | `model-00003…` 3,992,447,327 B, 11-08 | 3/4 | 맞음 |
| `nischaydnk/ntl-27b-nf4-shard4` | nischaydnk | Apache-2.0 | `model-00004…` 3,177,373,561 B, 11-08 | 4/4 | 맞음 |
| `takasuh168/qwen38-27b-nf4-name-that-llm` | takasuh168 | **unknown(적혀 있지 않음)** | `base/config.json` 5,227 B·`base/tokenizer.json` 19,989,339 B·`base/tokenizer_config.json`, 11-01 | config·토크나이저만(몸통 샤드는 안 씀) | **라이선스 없음 → S1에 status로 알림.** 쓰는 것은 공식 Qwen3.8-27B의 config·토크나이저 사본(Apache-2.0 원본)으로 봅니다(추정) |
| `lightningv08/ntl-olmo2-native24-final-inference-assets` | lightningv08 | other(구성품별 Apache-2.0·CC BY-SA 4.0) | **A에 이미 있음** | `qwen38-offline-linux/*.whl`(transformers Qwen3.8판) | A와 같음 |

- 몸통 합계 15,111,049,168 B(약 15.1GB, 4-bit NF4, 미리 양자화된 공개 샤드).
- 판 고정: Kaggle `dataset_sources`는 판을 못 박지 않습니다. 그래서 커널이 채점 때 어댑터 sha256·샤드 바이트 수를 다시 재서 로그에 남깁니다. 다르면 "MISMATCH" 줄을 찍고 계속합니다(A 출력으로 떨어뜨리지 않음 — 제출 1회를 날리지 않기 위해. S1이 로그로 판단).
- 저자 노트북 코드: `tarunnn123/ntl-27b-reader-on-2x-t4-run-6a-closest`(Kaggle 기본 Apache-2.0). 12-09 10:26 `kernels pull -m`으로 코드만 scratchpad에 받았고 실행하지 않았습니다. 그 노트북의 `docker_image`는 A와 같은 `sha256:2757e0c7…`입니다(우리는 고정하지 않음).

## 2. 저자 노트북 읽기 (코드 기준)

| 항목 | 저자 노트북 | D에서 |
|---|---|---|
| 4-bit 몸통 | 공식 원본을 커널 안에서 bnb로 양자화하지 **않음**. 미리 양자화된 공개 NF4 샤드 4개(`nischaydnk/ntl-27b-nf4-shard1~4`)를 심볼릭 링크로 모으고, 샤드 헤더로 `model.safetensors.index.json`을 만들고, config는 `takasuh168/…/base/config.json` | **그대로(재현이 먼저)**. 다만 R30′대로 샤드를 `/kaggle/tmp/d27b_nf4`로 `dd` 순차 복사(4스레드) 뒤 올림. 디스크 여유 < 15.1GB + 3GB면 저자 방식(8스레드 병렬 미리 읽기 → page cache)으로 떨어짐. 어느 길인지 기록 |
| 라이브러리 | `qwen38-offline-linux/*.whl`(≥ 6개)를 `--target /kaggle/temp/py38`로 깔고 sys.path 맨 앞 | 같음(대상 폴더만 `/kaggle/temp/d27b_py38`, 따로 띄운 하위 프로세스 안) |
| 모델 | `AutoModelForSequenceClassification` 매핑 클래스에서 `visual` 지움, fp16, sdpa, `FusedRMSNormGated = None`, 선형 어텐션 `causal_conv1d_fn = None` + 순수 PyTorch 삼각 해법 gated delta rule(float32) | 같음(코드 그대로) |
| 장 나누기 | 임베딩·rotary·층 0~29 → GPU 0, 층 30~63·norm·score → GPU 1 | 같음 |
| 어댑터 | PEFT 판 키를 **forward hook**으로: `out + 2.0 · (x Aᵀ) Bᵀ`, float32, 선형 층마다. `adapter_config.json`의 `labels == LABELS`, `task_type == SEQ_CLS` 단언 | 같음 |
| 머리 | `base_model.model.score.weight` [18, 5120], 편향 없음, float32 | 같음 |
| 풀링 | 마지막 진짜 토큰(최종 norm 뒤 `last_hidden_state`, 오른쪽 패딩) | 같음 |
| max_len | 512 토큰, `add_special_tokens=True`, 빈 글은 eos 1개 | 같음 |
| 배치 | 4, 길이 내림차순, OOM이면 반으로(1까지) | 같음. 반으로 줄인 횟수 기록 |
| 라벨 순서 | 머리 순서 = 알파벳 순 18개(`adapter_config.json` `labels`). 설명 글: "대회 페이지 순서가 아님, 이름으로 맞출 것" | 이름으로 A의 `labels`(= `sorted(train.model.unique())`, A 셀 32) 순서에 맞춤(`d_blend.map_columns`, 집합이 다르면 예외 → A 출력) |
| 시간 | 올리기 수 분(미리 읽기로 12 → 4분), **약 0.9초/글**, 4,000글 약 1시간 | 4,000행 약 1.0h, 6,000행 약 1.5h(추정) |
| 메모리 | 로그만 찍음(숫자 없음). NF4 27B 약 15GB를 T4 두 장(장당 14.56GiB)에 나눔 | smoke에서 장마다 최대 할당을 잼 |
| 시간 한도 | 자기 T0 + 8.4h 넘으면 남은 글을 최빈 라벨로 채움 | **남은 글은 A 그대로**(27B 칸에서 빠짐). 한도는 커널 시작 + (9.0 − 0.3)h |
| 정밀도 | NF4 대 BF16: 300글 중 4글(1.3%) 1위 바뀜, 평균 로짓 차 0.88(설명 글) | — |

## 3. 커널 D 구성

### 3.1 파일

- `make_kernel_d.py`: `analysis_v18/H6_public/kernel_A/ntl-v18-h6-a.ipynb`를 읽어 A 셀 37개를 그대로 두고 **셀 33(FAST_COMMIT 미리보기) 앞에 우리 셀 3개**를 끼웁니다: `%%writefile d27b.py`, `%%writefile d_blend.py`, 실행 셀. 셀 32(APEX 후처리)가 OUT과 `P_final`을 만든 바로 뒤이고, 셀 34(ID 순서 감사)가 D 출력을 다시 감사합니다.
- `d27b.py`: 27B 채점(저자 코드를 하위 프로세스 스크립트로 옮김). 하위 프로세스라 A 노트북 프로세스와 transformers 판이 섞이지 않고, 끝나면 GPU 메모리를 모두 놓습니다.
- `d_blend.py`: 라벨 사상·A 확률 맞추기·섞기·마감 가드(numpy만, CPU 단위 시험 대상).
- 변형: `kernel_D`(`ntl-v19-h2-d`, 몫 0.15), `kernel_D2`(`ntl-v19-h2-d2`, 같은 코드 예비, R31식 대기열 막힘용), `kernel_D30`(`ntl-v19-h2-d30`, 몫 0.30 — 상수 한 줄만 다름), `kernel_Dsmoke`(`ntl-v19-h2-dsmoke`). docker_image 고정 없음, `is_private: true`, 인터넷 끔.
- `dataset_sources` = A의 27개 + 새 6개(위 표, lightningv08은 이미 있음) = 33개. 입력 합 47 → 53개(Kaggle 입력 수 한도는 모름 — push가 거절되면 status로 알림).

### 3.2 A 확률 `P_A`

- A의 마지막 라벨은 셀 32가 쓴 OUT(`id, model`)입니다. 확률은 남기지 않습니다. 셀 32의 전역 `P_final`(형제 잔차 refine 확률, V1 고른 행은 V1 사후, 활자 불변식으로 0이 된 칸 포함)이 A의 "최종 블렌드 확률"에 가장 가깝습니다.
- 그런데 형제 odds·GLM 보호 때문에 일부 행은 OUT 라벨 ≠ argmax `P_final`입니다. 그런 행은 **OUT 라벨 칸과 argmax 칸의 값을 맞바꿉니다**(질량·나머지 칸 그대로). 그러면 argmax `P_A` = A 라벨이 모든 행에서 성립하고, 27B 몫이 0이면 D = A가 됩니다. 바꾼 행 수를 기록합니다.
- `P_final`이 없거나 행 수·ID가 다르면 섞지 않고 A 그대로(`== D SKIPPED (A kept) ==`).

### 3.3 섞기

- `P_27B = softmax(logits)`를 이름으로 A 순서에 맞춥니다.
- **A가 0으로 막은 칸(활자 불변식)은 27B 쪽도 0으로 막고 다시 정규화합니다.** 그래서 D가 A의 불변식을 깨지 않습니다. 막은 뒤 합이 0이면 그 행은 A 그대로입니다.
- `P_D = (1 − w) · P_A + w · P_27B`, `w = D_W`(커널 위 상수 하나; D·D2 0.15, D30 0.30). 27B가 못 채점한 행(시간 한도·비유한 로짓)은 A 그대로입니다.
- 새 라벨 = argmax `P_D`. 바뀐 행 수, 가족(claude/gemini/glm/gpt/기타) 안·밖 바뀜, 라벨별 분포를 로그에 남깁니다. OUT은 임시 파일에 쓴 뒤 `os.replace`로 바꿉니다(중간 실패 시 A 그대로).

### 3.4 마감 가드

- **채점 상한 9.0h**: Kaggle 코드 대회 노트북 실행 한도(A 셀 27 주석 "the limit is 9 h", V1 마감 `V1_DEADLINE_H = 8.8`).
- **A 소요**: H39 사본(같은 계열 v34) 채점은 제출 → 완료 확인 ≤ 7시간 31분(survey 3장). V22 셀 상수로는 V1이 8.8h까지 쓸 수 있지만, survey 3장은 V1이 40% 상한에 걸려 그보다 일찍 끝난 것으로 봅니다(추정). 그래서 A 뒤 남는 시간은 약 1.3h 이상(추정)입니다.
- 커널 시작 시각 `t0` = min(A의 `NB_T0`, 노트북 프로세스 시작 시각(`/proc/self` 시작 틱)). 경과 = 지금 − `t0`.
- **27B 칸은 경과 < 9.0 − 1.6 = 7.4h일 때만 시작합니다.** 아니면 건너뛰고 A 출력 그대로입니다.
- 시작하면 하위 프로세스에 마감 `t0 + 8.7h`를 줍니다. 마감이 지나면 남은 행을 채점하지 않고(그 행은 A), 하위 프로세스 자체도 `timeout = 마감 − 지금 + 120초`로 끊습니다.
- 27B 칸 안의 예외는 모두 잡아 A 출력으로 떨어집니다(최악 = A). FAST_COMMIT(커밋 실행)에서만 점검 실패를 예외로 올려 커밋을 실패시킵니다(입력이 안 붙은 채 제출하는 일을 막음).
- 예상: 27B 칸 = 설치 약 1분 + 복사 약 2분 + 올리기 약 2 ~ 4분 + 4,000행 × 0.9초 = **약 1.1h**(6,000행 약 1.6h). A가 7.4h 안에 끝나면 8.5h 안에 끝납니다(추정).
- **가드에 걸려 D = A가 될 수 있습니다.** A가 7.4h를 넘으면 그렇습니다(H39 7h31m은 제출 → 완료라 대기 포함, 실제 실행은 그보다 짧다고 봄, 추정). 가드에 걸렸는지는 채점 실행 로그를 볼 수 없으므로 LB가 A와 똑같으면(소수 셋째 자리까지) 걸린 것으로 봅니다(추정). 그때는 R31′대로 가드를 2.5h로 바꾸지 않고(그건 시간 초과 실패 때만) S1에 알립니다.

### 3.5 GPU 메모리

- A의 모든 GPU 단계(infer.py, V1 llama.cpp)는 하위 프로세스이고 셀 32는 CPU입니다. 27B 칸 시작 전 `nvidia-smi`로 장마다 사용량을 찍고, 하위 프로세스로 띄우므로 A 쪽 프로세스와 메모리를 나누지 않습니다.

### 3.6 FAST_COMMIT(커밋 실행)

- A와 같은 방식: 커밋 실행은 GPU를 쓰지 않는 짧은 길입니다. 27B 칸은 `d27b.py --check-only`(입력 6개 장착, 어댑터 config 라벨·sha256, 샤드 바이트·헤더, 토크나이저 파일, 휠 수)와 `d_blend.selftest()`만 돌리고 `== D CHECK OK ==`를 찍습니다.

## 4. smoke `kernel_Dsmoke` (12-10 00:00 뒤, S1 신호 뒤에만)

- 같은 `d27b.py`·`d_blend.py` 셀 + 실행 셀 하나. 입력: 대회 데이터 + 새 6개 + lightningv08(휠). A 입력은 없음.
- 행: 공식 train에서 라벨마다 2행(36) + 나머지에서 4행 = 40행(random_state 0). 이 중 약 80%는 어댑터 학습 fold 1~4에 들었으므로 정확도는 정직한 값이 아닙니다(라벨 순서 점검용).
- 찍는 것: 로짓 유한 여부, 40행 정확도·혼동 표(맞은 것 제외한 (참, 예측) 짝), 초/행(첫 배치 뺀 값과 전체 값), 장마다 최대 GPU 할당, 복사·올리기 시간, OOM 반감 횟수, 그리고 가짜 A(무작위 디리클레 `P_final`)에 `d_blend.apply_to_submission`을 돌린 결과.
- **통과 기준(결과 전 고정)**: (1) 로짓 모두 유한, (2) 40행 정확도 ≥ 0.40(우연 1/18 = 0.056의 7배; 이항 p=1/18에서 16/40 이상일 확률 < 1e-8), (3) 초/행(첫 배치 뺀 값) ≤ 1.3, (4) 치명적 OOM 없음(배치 1까지 반감 뒤에도 OOM이면 실패), (5) 이름 사상 뒤 A 순서로 바꾼 argmax 이름 = 머리 순서 argmax 이름(40행 모두). 다 맞으면 `== D SMOKE PASS ==`, 아니면 `== D SMOKE FAIL: <사유> ==`.
- 쿼터 ≤ 0.5h(예상 약 0.2h: 설치 1분 + 복사 2분 + 올리기 4분 + 40행 1분).

## 5. 판정 띠 (결과 전 고정, R31′ 그대로)

| D − A (Public LB) | 판정 제안 |
|---|---|
| ≥ +0.005 | 채택 후보(U2, LB로 확인) |
| −0.002 < Δ < +0.005 | 몫 0.30(`kernel_D30`)으로 한 번 더(U2: LB 한 번으로 기각 안 함) |
| ≤ −0.002 | D30을 내지 않음, 계열 닫기 제안 |
| D와 D30 둘 다 ≤ A | "공개 판독기 더하기" 계열 닫음 |

- LB 차이는 `tools/workflow/mde.py`의 예상 SD와 몇 SD인지를 함께 적습니다(S1). D = A(완전히 같은 LB)이면 가드에 걸린 것으로 보고 판정하지 않습니다(3.4).
- 채점이 시간 초과로 실패하면 가드 1.6h → 2.5h로 바꿔 한 번만 다시 냅니다(R31′).
- 기대: A 위 +0.000 ~ +0.010(추정, 카드).

## 6. CPU 점검 (오늘, 결과는 7장에 덧붙임)

1. 라벨 순서 사상 단위 시험: 무작위 순열·알파벳 순·대회 순(`sample_submission` 없이 A `labels`)으로 사상 → 되돌림이 같은지, 집합이 다르면 예외인지.
2. A 확률 맞추기·섞기 단위 시험: 맞바꾼 뒤 argmax = A 라벨, 몫 0이면 D = A, 막힌 칸이 0으로 남는지, 못 채점한 행 = A.
3. 마감 가드 단위 시험(가짜 시계): 경과 7.39h → 시작, 7.40h → 건너뜀, `t0` 고르기, 하위 프로세스 timeout 계산.
4. `d27b.py --check-only`를 가짜 입력 폴더(작은 가짜 샤드·config)로 CPU에서 돌려 경로 찾기·점검이 서는지.
5. kernel_D·D2·D30·Dsmoke의 A 부분 셀이 kernel_A와 바이트까지 같은지(셀 source 문자열 비교 + 끼운 셀 3개만 다름), D·D30 차이가 상수 한 줄인지, metadata 차이가 id·title·code_file·dataset_sources 6개뿐인지.

## 7. 비용·예산

- 오늘: CPU 2시간 안, Kaggle push 0.
- 12-10 00:00 뒤: smoke 약 0.2h(≤ 0.5h) + D 커밋(FAST_COMMIT, A 커밋과 같은 길 + 점검 1분) 약 0.2 ~ 0.4h(추정) → 합 ≤ 1.0h. 넘을 것 같으면 결정 요청. 채점 재실행은 쿼터에 잡히지 않습니다(R8′).

## 8. 위험

- 입력 수 53개가 Kaggle 한도를 넘으면 push 거절(한도 모름, 추정). 그때 status로 알림.
- takasuh168 라이선스 미기재(1장).
- 가드 건너뜀 → D = A(3.4).
- 디스크: 채점 때 A가 `/tmp/llama-3.1/8b`(16GB) 등 남긴 파일 때문에 지역 복사를 못 하면 미리 읽기 길로 떨어집니다(저자 실측 올리기 약 4분).

## 9. CPU 점검 결과 (12-09 11:xx KST, design 커밋 90f42c0 뒤, 외부 가중치·Kaggle push 0)

로그: `logs/make_kernel_d.log`(42 PASS, `== MAKE KERNEL D PASS ==`), `logs/cpu_checks.log`(56 PASS, `== D CPU CHECKS PASS ==`).

| 점검 | 결과 |
|---|---|
| A 부분 바이트 일치 | D·D2·D30: A 셀 37개가 source·type·metadata·outputs까지 같음, 끼운 셀은 33·34·35 세 개뿐, 노트북 metadata 같음 |
| D vs D30 | 줄 하나만 다름: `D_W = 0.15` → `D_W = 0.3` |
| D vs D2 | 노트북 셀 전부 같음(ipynb sha256 `86207cb2fd62…` 둘 다), 메타 id·title·code_file만 다름 |
| 메타 차이(대 A) | `code_file`, `dataset_sources`(A 27개 + 새 6개 = 33), `id`, `title`. docker_image 없음·비공개·인터넷 끔·T4 |
| 요청서 차이(대 commit_A) | `download_dir`, `fail_marker`(`D FAIL`), `job_id`, `kernel_dir`, `outputs`, `requester_*`, `title`. done_marker는 A와 같은 `== H6 KERNEL DONE ==` |
| expq validate | 지금(12-10 00:00 잠금): 출처 오류 1건(맞음, 안전장치). 해제 가정(open 2020): 오류 0 — 4개 요청서 모두 |
| 라벨 사상 | 머리 순서 = 알파벳 순 = A `labels`(sorted). 무작위 순열 5개·거꾸로 순서: 칸별 이름 일치·되돌림·argmax 이름 같음. 집합 다름·중복·칸 수 다름 → 예외 |
| A 확률 맞추기 | 500행 중 라벨 ≠ argmax 60행 → 60행 맞바꿈, 모든 행 argmax = A 라벨, 질량 보존, 동률 행도 A 라벨 |
| 섞기 | 몫 0 → D = A, 몫 0.15 = 0.85 A + 0.15(A 지지로 막은 27B), 막힌 칸 D에서도 0, 못 채점·비유한 행 = A |
| 마감 가드(가짜 시계) | 7.39h 시작, 7.40h·8.5h·8.71h 건너뜀, 2.5h 판 6.49h 시작·6.50h 건너뜀, t0 = 이른 쪽, 하위 프로세스 timeout = 마감 − 지금 + 120초 |
| 채점 루프(가짜 판독기) | 가짜 시계 마감 → 40행 중 24행에서 멈춤·나머지 0. OOM 두 번 → 배치 4 → 2 → 1, 모두 채점. 배치 1에서 OOM → 예외 |
| d27b 가짜 입력 | check-only 통과, 엄격 크기에서 가짜 샤드 → 예외, dry 채점 npz 꼴·ids 순서 맞음, 지역 복사 길 → 끝나고 복사본 지움, 여유 부족 → 미리 읽기 길, 어댑터·샤드 빠짐·휠 3개·라벨 순서 다름 → 예외, sha 불일치는 기록만 |
| **D 실행 셀을 CPU에서 그대로 실행**(가짜 OUT·P_final, d27b dry) | 적용 길: `== D APPLIED ==`, OUT 라벨 = 손 계산 argmax(0.85 A + 0.15 27B)(30행 중 1행 바뀜). 가드 7.45h·P_final 없음·labels 이상·27B exit 3·npz 없이 0·ids 순서 다름 → 모두 `== D SKIPPED (A kept) ==`, OUT = A, 예외 밖으로 안 나감. FAST_COMMIT: `== D CHECK OK ==`, 점검 실패 → `== D FAIL` + 예외(커밋 실패) |

- 점검 중 고친 것 하나: 실행 셀이 27B 하위 프로세스 전에 옛 npz(`/kaggle/temp/d27b_test.npz`)를 지우게 함(남아 있으면 npz 없이 0으로 끝난 경우 옛 확률을 섞을 수 있었음, 시험 "npz 없이 0으로 끝남"이 잡음).
- GPU 경로(NF4 올리기, hook, 초/행, 메모리)는 CPU로 잴 수 없습니다. smoke(4장)가 잽니다.

## 10. 12-10 00:00 뒤 칠 명령 (S1이 "D smoke 내라" status를 보낸 뒤에만)

저장소 루트에서, `Q=".venv/bin/python tools/exp_queue/expq.py"`.
1. `$Q submit --file analysis_v19/H2_D/req/smoke_D.json` → 작업 id 기록, 1분 안 `out/orchestration/cpu_queue.md` 줄 확인.
2. 끝나면 `out/v19/H2/smoke_out/smoke_d.json`·로그에서 `== D SMOKE PASS ==`, 4장 통과 기준 숫자를 result.md에 옮김.
3. 통과 → `$Q submit --file analysis_v19/H2_D/req/commit_D.json`. push 뒤 20분 넘게 QUEUED면 `commit_D2.json`(같은 코드, 새 슬러그)을 나란히 냄(R31식), 먼저 RUNNING인 쪽을 씀.
4. 커밋 끝(`== D CHECK OK ==`, `== H6 KERNEL DONE ==`, `out/v19/H2/kernel_out_D/submission.parquet` 3행) → S1에 커널 ref·버전과 함께 알림. **제출은 S1.**
5. `commit_D30.json`은 D 결과가 −0.002 < Δ < +0.005일 때 S1이 정하면 냄.
6. 12-10 06:00까지 smoke가 통과하지 못하면 멈추고 status(하루 미룸, R31′).

## 11. 덧붙임: config·토크나이저 공식판 대조 (S1 msg_c6e3eba3d3ee, 12-09, 결과 전)

- S1 요청: takasuh168 config·토크나이저가 공식 Qwen3.8-27B와 같은지 smoke 로그에 한 줄. **통과 기준에는 넣지 않고 기록만** 합니다(D 판정 띠는 그대로).
- 공식판: HF `Qwen/Qwen3.8-27B` rev `37561816`. config.json(4,312 B)은 `official_qwen38_27b_config.json`으로 smoke 셀에 박아 넣습니다(md5 `0ecc077f…`). tokenizer.json(12,809,320 B, HF LFS sha256 `0997f410…`)은 **우리 비공개 데이터셋** `blkbeansoymilk/ntl-qwen38-27b-t32-p1`의 사본입니다. 이 데이터셋을 smoke 입력에만 더했습니다(우리 계정, 12-08 업로드).
- takasuh168 쪽은 크기가 다릅니다(config 5,227 B, tokenizer 19,989,339 B). 그래서 md5는 기록만 하고, **내용**을 비교합니다:
  - config: 양자화 키(`quantization_config`·`torch_dtype`·`dtype`·`transformers_version`·`architectures`)와 vision_config를 뺀 모든 키.
  - tokenizer.json: vocab, merges, added_tokens, normalizer·pre_tokenizer·post_processor·decoder.
  - smoke 40행을 두 토크나이저(`tokenizers` 라이브러리)로 인코딩한 id가 같은지.
- 로그 줄: `D TOKCFG SAME|DIFF|UNKNOWN {…}`(`smoke_d.json`의 `tokcfg`).
- CPU 시험 `test_tokcfg.py`(`logs/test_tokcfg.log`, 4 PASS): 빌드한 smoke 노트북의 셀 코드를 그대로 씁니다. 결과는 다음과 같습니다.
  - 공식 파일을 다시 직렬화하고 양자화 키를 더함 → SAME(config 차이 0, 40/40 id 같음).
  - 층 수를 바꿈 → DIFF, `text_config.num_hidden_layers` 키가 나옴.
  - 어휘 두 개를 맞바꿈 → DIFF(id 32/40 같음).
  - p1이 안 붙음 → UNKNOWN, 예외 없음.
- 다시 돌린 점검: make 42 PASS, CPU 56 PASS. D·D2·D30 노트북은 바뀌지 않았습니다(smoke 노트북만 바뀜).

## 12. GLM 장착 이름 고침 (12-09 15:4x, S1 요청 msg_b68f03ebf55f)

- 원인: Av20b v1이 1분 만에 ERROR. A의 장착 점검 셀 2(FAST_COMMIT)·5·6의 `_SLUGS` 목록에 철회된 jamesliebel `glm53-*-mirror` 이름이 남아 있는데, 메타는 jinghengwu/ntl-glm53-iq3xxs-segs-a·-b·ntl-flash-iq3xxs-segs를 붙임. D·D2·D30도 A 셀을 그대로 써서 같은 버그.
- 고침: `make_kernel_d.py`에 S1의 `analysis_v19/H3_pool20/fix_glm_names.py`와 같은 바꿈(`GLM_MAP`, `_SLUGS` 셀의 목록 항목만)을 넣고, A 사본을 고친 뒤 D 셀 3개를 끼움. `_m={...}` 정렬용 사전 키(셀 7·23·29)는 순서만 정하므로 그대로(S1 도구와 같음).
- 점검: 바꾼 셀 = 2·5·6만, 바뀐 줄마다 mirror 이름 → jinghengwu 이름만, 나머지 A 셀 바이트 같음. 새 kernel_D ipynb = 옛 kernel_D에 S1 도구를 돌린 결과와 바이트 같음(cmp). D2 = D. kernel_Dv20과 다른 곳은 여전히 셀 2·5–7(pool v20)뿐. Dsmoke는 A 셀이 없어 해당 없음.
- expq 출처 잠금이 12-09 14:20으로 당겨져(b46591e) "지금 validate = 출처 오류만" 점검을 "지금 오류 0"으로 바꿈. make_kernel_d 49 PASS, CPU 점검 PASS.

## 13. D′ = Dv20p: 27B를 V1 앞에 (12-09 16:3x, S1 요청 msg_b10063e60ed4, S8 반성 15회 3.2)

### 13.1 무엇이 다른가
- 바탕: A(GLM 장착 이름 고친 판) → Open Pool만 우리 v20 사본(`blkbeansoymilk/ntl-open-pool-v20`, 셀 7 앞 245,586행 assert 셀; `analysis_v19/H3_pool20/make_v20.py`의 상수·ASSERT_CELL을 그대로 가져다 씀).
- 우리 셀 4개: 리더 스택 제출 점검 셀(A 셀 26, `print('total', …)`) 바로 뒤·V1 상수 셀(A 셀 27) 바로 앞에 `%%writefile d27b.py`, `%%writefile d_blend.py`, **27B 단계 셀**; APEX(P_final) 셀 뒤·미리보기 셀 앞에 **섞기 셀**(D_W = 0.15).
- 27B 단계 셀: **시작 가드 없음**. 언제나 시작하고, 커널 시작 + `D27_STOP_H = 8.0`h에 채점을 멈춤(못 간 행 = A). 하위 프로세스 timeout = 마감 − 지금 + 120초. 끝나면 성공·실패 상관없이 로컬 샤드 복사 폴더(`/kaggle/tmp/d27b_nf4`)를 지움(죽은 하위 프로세스가 15 GB를 남기지 않게), 앞뒤 nvidia-smi 기록. 예외는 모두 잡음(채점 실행), FAST_COMMIT에서는 `d27b --check-only` + selftest, 실패면 `== D FAIL` + 예외(D와 같음).
- 섞기 셀: 27B 단계가 rc 0·npz 있음일 때만 `apply_to_submission`(D와 같은 함수). 아니면 `== D SKIPPED (A kept) ==`. 즉 가드는 "27B가 끝나지 않으면 A 출력"만 남음.
- GPU: A의 리더 스택(셀 25)은 `infer.py` 하위 프로세스로 돌고 노트북 프로세스는 torch를 GPU에 올리지 않음(코드 grep: 셀 7·24·25·26에 in-process torch/cuda 없음). 그래서 셀 26 뒤에는 GPU가 비어 있음. 27B도 하위 프로세스라 끝나면 V1 앞에서 GPU를 돌려줌.
- 슬러그 `blkbeansoymilk/ntl-v19-h2-dv20p`, 요청서 `req/commit_Dv20p.json`(requester S1, job `v19_h2_dv20p_commit`, 내려받기 `out/v19/H2/kernel_out_Dv20p`).

### 13.2 V1이 자기 마감·40% 상한으로 멈추는가 — 코드 근거
- 셀 30: `_deadline = time.monotonic() + (NB_T0 + V1_DEADLINE_H * 3600 - time.time())`, `V1_DEADLINE_H = 8.8`(셀 27) → **경과 시간(NB_T0 기준) 8.8h가 마감**. `--max-cover 0.40`, `--priority-order --shrink`(V1_ROBUST).
- `v1_stage.py`(셀 29 V1_PAYLOAD 안, 우리가 풀어 읽음): `left() = deadline − now − reserve_s(180초)`. 고를 글 수 `n_sel = min(시간 추정으로 들어가는 글 수(10% 여유), int(0.40 × 전체))`. 50글(`--min-texts`) 미만이면 `fallback_s10`(S10 제출 그대로, exit 0).
- Flash·GLM-5.3 각 단계에 `--budget-s = left() − reserve`를 줌. `run_pipeline.py`는 ntl-segrun 호출마다 남은 시간을 timeout으로 주고, 넘을 것 같으면 `--shrink-min 50`으로 상위 글만 남김. 예산 초과(exit 3)면 S10으로 돌아감(exit 0). GLM-5.3 단계 전에 `left()`로 다시 계획.
- 그래서 V1은 27B가 시간을 먹어도 **자기 마감 안에서 덮는 글 수를 줄이거나 S10으로 돌아갈 뿐**, 9h를 넘기지 않습니다. 단 V1이 아닌 뒤 셀(APEX·섞기·감사)은 V1 마감 뒤 180초 예비 안에서 돎(A와 같음).

### 13.3 시간 비용(추정) — V1 덮개가 줄어듦
- V1 비용(셀 27 상수, train 길이로 계산): 고정 1.1 × (638 + 1,326) + 180 ≈ 0.65h, 글마다 1.1 × 0.0312 × 154행 ≈ 5.3초.
- 시험 약 4,000글, S10 약 6.7h(v1_stage 설명 글). A: V1 창 8.8 − 6.7 = 2.1h → 약 980글(≈ 24%, 40% 상한 아래).
- Dv20p: 27B 약 1.1h → S10 + 27B ≈ 7.8h → V1 창 1.0h → **약 240글(≈ 6%)**. 리더 스택이 7.0h까지 가면 27B가 8.0h에 멈추고(약 0.9h분 채점) V1 창 0.8h → 약 100글(≈ 2.5%).
- 그래서 Dv20p − Av20 = 27B 몫 효과 − V1 덮개 감소. V1은 train OOF에서 15% 덮개가 +0.030(v1_stage 설명 글)이라 덮개가 크게 줄면 손해가 클 수 있습니다(추정). 판단은 S1.

## 14. D″ = Dv20pp: 27B를 V1 앞에서 예산 0.25h로, 고른 행에만 (12-09 16:3x, S1 요청 msg_0320b70fbb53)

S1 판단: D′(Dv20p)는 V1 덮개 손실(약 24% → 6%)이 커서 제출하지 않음(파일은 남김). 대신 D″.

### 14.1 무엇
- `kernel_Dv20pp`(슬러그 `ntl-v19-h2-dv20pp`), 요청서 `req/commit_Dv20pp.json`(requester S1, job `v19_h2_dv20pp_commit`). 셀 배치는 D′와 같음(27B 단계 셀은 A 셀 26 뒤·V1 앞, 섞기 셀은 APEX 뒤, 몫 0.15). 우리 셀 4개를 빼면 S1 `kernel_Av20b`와 source 전부 같음(빌드 점검).
- 27B 단계 셀(D″):
  1. **예산** `D27_BUDGET_H = 0.25`: 이 셀 시작부터 잼(휠 설치·샤드 복사·올리기 포함). 마감이 지나면 남은 행은 채점하지 않음. 하위 프로세스 timeout은 마감 + 120초.
  2. **행 고르기**: A 리더 스택의 최종 로짓(`FINAL_LOGITS` = `/kaggle/temp/final-logits.npz`, V1이 읽는 것과 같은 파일)에 **V1 자신의 규칙**을 그대로 적용합니다. GLM 두 라벨 질량 순, `1.1 × (고정 1,964초 + 0.0312초 × 누적 row) ≤ 남은 시간`, 상한 40%. 남은 시간은 "V1이 지금 시작한다면"(NB_T0 + 8.8h − 지금 − 180초)으로 셉니다. 실제 V1은 27B 뒤에 시작해 더 적게 고르므로 위쪽 어림입니다. 이 규칙으로 V1이 고를 글을 빼고, 나머지를 A 스택 확률 top1 − top2 여백이 작은 순으로 `d27b --priority-ids`에 넘깁니다. d27b는 우선순위를 64행 묶음으로 자르고, 묶음 안에서만 긴 것부터 채점하므로 마감은 목록의 끝을 자릅니다.
  3. **섞기**: 채점한 행에만 0.15. 나머지 행, 실패, final logits가 시험과 맞지 않을 때는 A 그대로.
- V1 규칙 상수는 `d_blend.V1_SEL`에 있고, 빌드가 A 원문과 대조합니다. 셀 27 `V1_COST`·`V1_DEADLINE_H`, 셀 28(`prefix_variant_stage.py`, 실제로 쓰이는 V1 단계)의 선택 식 줄, 셀 30 `--max-cover 0.40`, 셀 29 payload의 `ll_model.json` tok_per_char·max_text_tokens·prefix_rows가 모두 같음.
- d27b.py 바뀜: `--priority-ids`·`--chunk`를 더함(D″만 씀). 안 주면 예전 길과 같습니다(길이순 전체). 그래서 D·D2·D30·Dv20p·Dsmoke 노트북의 d27b 셀 바이트가 바뀌었습니다. 다만 **지금 돌고 있는 smoke v1은 바뀌기 전 d27b**이고, 바뀐 것은 기본값이 꺼진 새 옵션뿐입니다.

### 14.2 V1 덮개 셈 (추정, 시험 4,000글·S10 6.7h 가정)
| | V1 창 | V1 글 | 덮개 | R(c)(coverage.md 대리) |
|---|---|---|---|---|
| A | 2.1h | 약 980 | 24.5% | 0.963 |
| D″ 0.25h | 1.85h | 약 810 | 20.3% | 0.897 |
| D″ 0.40h | 1.7h | 약 708 | 17.7% | 0.870 |
- S1 추정 "약 700글"은 0.4h일 때와 맞습니다. 0.25h이면 약 810글입니다.
- V1 손실 ≈ G_V1 × (R(A) − R(D″)) / R(0.40). G_V1 = 0.010일 때 0.25h −0.0007, 0.4h −0.0009. G_V1 = 0.030일 때 −0.0020, −0.0028.

### 14.3 27B가 그 행에서 얻을 것 — 근거와 한계
- 27B OOF는 없습니다. 공개 근거는 저자 노트북의 fold 0 balanced accuracy 0.711뿐입니다(A는 LB 0.730).
- 대리(우리 OOF, `dpp_budget.py`, `logs/dpp_budget.log`): A 대리 = v18 판독기(0.4 H9 + 0.6 H11, BA 0.653), 둘째 판독기 대리 = v9 LoRA OOF(BA 0.607; A보다 약한 정도가 27B 0.711 vs A 0.730과 비슷). V1 후보(상위 24.5%)를 빼고 여백 작은 순으로 0.15를 섞었습니다.
  - 섞기로 라벨이 바뀌는 행은 V1 후보 밖 2,038행 중 **41행뿐이고, 전부 여백 하위 10% 안**입니다(5%에서 35행, 10%에서 41행, 그 뒤로는 그대로).
  - 대리의 BA 변화는 −0.0007입니다(둘째 판독기가 약해서 바뀐 행의 득실이 약간 손해).
- 그래서 27B 효과는 **여백 하위 약 10% 안에서 거의 다 결정되고, 그 위 행을 더 채점해도 바뀌는 것이 없습니다**(대리). 크기는 27B가 A보다 그 행에서 얼마나 나은지에 달렸고, 근거가 없어 (추정)입니다. 대리처럼 약한 둘째 판독기면 0 근처나 약간 손해입니다.

### 14.4 예산 고르기: 0.25h (결과 전 고정)
- 0.25h: 올리기 약 0.12h(설계 3.5 추정) 뒤 약 0.13h × 3600 / 0.9초 ≈ **520행(13%)**. 대리에서 섞기가 바꾸는 행(하위 10%)을 다 덮습니다.
- 0.4h: 약 1,120행(28%). 더 덮는 행에서 바뀌는 것은 없고(대리), V1 손실만 약 100글 더 큽니다.
- 순(대리 27B 효과 − V1 손실): G_V1 = 0.010일 때 0.25h −0.0014, 0.4h −0.0017. G_V1 = 0.030일 때 −0.0027, −0.0035. 두 경우 모두 **0.25h가 큼**.
- 위험: 올리기가 0.25h에 가까우면 채점 행이 거의 없어 D″ ≈ A − V1 손실이 됩니다. smoke가 올리기 시간(`load_s`, 복사 시간)을 잽니다. 올리기가 0.15h를 넘으면 S1에 알립니다.
- 솔직한 기대: 대리 기준 순효과는 약간 음수입니다. 27B가 그 저여백 행에서 대리보다 확실히 나아야 양수가 됩니다(추정). 판단은 S1.
