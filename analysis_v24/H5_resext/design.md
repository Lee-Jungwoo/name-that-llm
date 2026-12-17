# v24-H5 R101 새 데이터(R3g-01): den42pin `pngy_residual.Residual`을 pool v22 무리 행으로 fit → LB 한 칸 — design (결과 전)

- T1 v24-H5(task_d97f8b785bd9, dispatch ctx_b6592c024ffa), 2026-12-18 00:0x KST. 근거: 웹 조사 7회차 `out/orchestration/research/R3_external_data_20261217-2353.md` R3g-01, 규칙 `out/orchestration/spec_v24.md` 덧붙임 1 R101.
- 비교 기준(R18): **v24 = den42pin**(커널 `blkbeansoymilk/ntl-v23-h4-den42pin` v1, 빌드 `analysis_v23/H4_pinned/make_h4.py`, ipynb sha 10eb5a53…, 제출 59953643 **LB 0.744**).
- 가설 한 줄: den42pin 셀(code 34)의 `Residual(labels).fit(train_df.text, train_df.model)`은 무리별 52 문체 특징 LR(C 0.03, balanced)을 train 2,699행(무리마다 클래스당 150행)으로만 맞춥니다. pool v22의 같은 무리 행을 클래스당 최대 8k 더하면 특징 → 버전 지도가 50배 넘는 행으로 추정되어, `refine()`의 gate(상위 2 차 < 0.65) × 0.10 섞기가 더 맞는 쪽으로 기웁니다.
- **바꾸는 요소 하나**: Residual fit 자료(train 2,699 + pool v22 무리 행). `pngy_residual.py`(셀 code 8) · `refine()` 숫자(0.10 · 0.65) · 그 밖의 단계는 바이트 그대로(R94).

## 1. 외부 자료 칸

| 항목 | 값 |
|---|---|
| slug | `crtproduction/name-that-llm-open-pool` |
| 판 | README "Open Pool v22"(12-15) = **Kaggle 데이터셋 판 24**(2026-12-15 05:39, dataset id 12862556; 판 23 04:11, 판 22 12-08). 커널 입력은 `crtproduction/name-that-llm-open-pool/24`로 고정 |
| 받은 파일 | `ntl_open_pool.parquet` 250,200,449 B, sha256 `6058ccda7beef2b5…`(받은 곳 `data/open-pool-v22/`, 서버 확인용. 커널은 Kaggle 입력으로 읽음) |
| 행 수 | 478,404(README · per_model.csv와 같음), 34 칸, 행마다 `w` = match_weight × w_both × src_w × panel_w |
| 라이선스 | CC BY-SA 4.0(묶음), 행마다 원 라이선스 `source_license`(CC BY 4.0 · CC BY-SA 4.0 · CC0) |
| 외부 가중치 | 없음(새 가중치 · 모델 0). 나머지 입력은 den42pin 그대로(데이터셋 13 · 모델 20 · 커널 1, 판 고정) |
| 우리 데이터셋 올리기 | 0(공개 pool을 입력으로만). train.csv 글 외부 전송 0 |

## 2. 쓰는 행 · 표집 · 겹침 제거 (커널 셀 안 코드 = `resext_block.py`, P0도 같은 함수를 exec)

1. 무리 4개(claude 5 · gpt 5 · gemini 4 · glm 2 = 16 라벨)의 행만. kimi-k3 · qwen3.8-max는 den42pin에서도 Residual 밖(`len(columns) < 2`)이라 안 씀.
2. 빼는 행(표집 전):
   - `w` 결측 · ≤ 0.
   - `source_dataset`에 `ystsuji`(50,103행) — R52(그 출처를 뺀 대조 없이 쓰지 않음)라 통째로 뺌.
   - `flag_kb_proxy_after_ruling`(22,941행) — 호스트 #752084(10-28) 뒤 proxy 생성분. 그 전 proxy 행은 공개 자료라 씀(10-29 판단, 메모 그대로).
   - `flag_near_train_prompt`(2,309행) · `flag_train_prompt_regen`(0행) — pool 작성자가 train 요청과 같다고 표시한 행 = **같은 요청 짝 제거**(train에는 요청 글이 없고 prompt_id뿐이라 이 표시를 씀). test는 요청이 없어 아래 글 겹침으로 거름.
3. 표집: 클래스마다 Efraimidis–Spirakis 키 `log(u) / w`(seed 166) 큰 순 = `w` 비례 비복원 표집. 앞 1.5 × 8k + 500 후보를 차례로 보며 아래 겹침 행을 건너뛰고 **8,000행에서 멈춤**(모자라면 있는 만큼).
4. 겹침 제거(행마다, 커널 안에서 train 2,699 + **실제 test 글** 기준):
   - 같은 글: 소문자 · 공백 정규화 문자열이 train ∪ test와 같으면 뺌.
   - 겹친 글: 단어 8-gram 중 train ∪ test 8-gram 집합에 든 몫 ≥ 0.5면 뺌.
   - 셈(제외 수)은 커널 로그 `resext pool rows … {…}` 한 줄에 찍힘(커밋 런은 test = 공개 미리보기 3행, 채점 런은 실제 test).
5. fit: `Residual(labels).fit(train 글 + 외부 글, train 라벨 + 외부 라벨)`. Residual 코드는 그대로라 `class_weight="balanced"`, 표본 가중 없음(표집에서 `w`를 이미 씀). 결과적으로 무리 LR의 행은 train 클래스당 150 + 외부 ≤ 8,000.

## 3. 라벨 이름 맞추기 표

pool `model` 칸이 이미 대회 라벨 이름입니다(per_model.csv 18개 = train 18개, 철자 같음). 맞추기는 항등이고 커널은 무리 라벨 목록에 든 행만 고릅니다.

| 무리 | pool `model` = 대회 라벨 | pool 행 |
|---|---|---|
| claude | claude-fable-5 · claude-opus-4-6 · claude-opus-4-8 · claude-opus-5 · claude-sonnet-5 | 31,147 · 30,608 · 32,375 · 27,229 · 34,452 |
| gpt | gpt-5.5 · gpt-5.6-luna · gpt-5.6-sol · gpt-5.6-terra · gpt-6-astra | 23,770 · 38,751 · 32,921 · 35,942 · 30,964 |
| gemini | gemini-3.1-pro-preview · gemini-3.6-flash · gemini-3.7-flash · gemini-3.8-flash | 19,052 · 25,847 · 10,912 · 31,248 |
| glm | glm-5.3 · glm-5.3-flash | 18,841 · 27,588 |
| (안 씀) | kimi-k3 · qwen3.8-max | 20,941 · 5,816 |

## 4. 빌드 (R100 고정, make_h4 꼴) — `make_h5.py`

- den42pin ipynb 원문 바이트에서 문자열 바꾸기 2곳(각 대상이 원문에 정확히 한 번):
  1. 셀 code 34 맨 앞(`if not FAST_COMMIT:` 앞, 경로는 den42pin `located()`와 같은 두 꼴 + 파일 크기 250,200,449 B 확인)에 `resext_block.py` 본문을 넣음 — **커밋 런에서도 돕니다**(FAST_COMMIT이면 Residual 단계 전체가 건너뛰어지므로, 표집 · 경로 · 겹침 코드를 커밋 런에서 실제로 시험하려는 것). 커밋 런의 test는 미리보기 3행.
  2. fit 한 줄: `train_df.text …, train_df.model` → `list(train 글) + RESEXT_TEXT, np.r_[train 라벨, RESEXT_MODEL]`.
- `kernel-metadata.json` = den42pin 것(docker `2757e0c7…` · pinning original · 입력 판 고정 · T4 · 인터넷 끔)에 `dataset_sources` 끝에 `crtproduction/name-that-llm-open-pool/24` 하나 더함. 바뀌는 키: `id` · `title` · `code_file` · `dataset_sources`(+1). 슬러그 `blkbeansoymilk/ntl-v24-h5-resext`.
- R80 CPU 점검: 코드 diff = 셀 34의 넣은 줄 + fit 1줄뿐, markdown · notebook metadata 같음, 파이썬 셀 파싱, `FAST_COMMIT` 있음, **넣은 셀 34를 서버에서 그대로 리허설**(`/kaggle/input`을 서버 경로로 바꾼 것만 다름, pool 판 24 파일 · 로컬 train · 가짜 test = train 글로 표집 → Residual fit → 가짜 base에 predict까지), 걸린 시간 · 메모리. diff는 result.md에 넣음.

## 5. 런 시간 추정 (결과 전)

- 특징 계산 실측(서버, 로컬 pool v20 3,000행): **0.46 ms/행**. fit 행 ≈ 2,699 + 16 × 8,000 = 130,699 → 약 60 s(Kaggle CPU가 2배 느리면 약 2분). test 4k행 predict는 den42pin과 같음.
- 표집: parquet 두 칸 읽기(메타 · 글 약 250 MB) + 후보 약 20만 행 8-gram 검사 → 약 1 ~ 2분(추정). LR 4개(≤ 40k × 52) 수 초 ~ 수십 초.
- **늘어나는 시간: 커밋 런 · 채점 런 각각 약 3 ~ 5분(추정).** 커밋 런은 den42pin 약 6분 → 약 10분(0.3h 한도 안). 채점 런 장부: den42pin 428분 + 약 5분 = **약 433분**(9h = 540분, 여유 약 107분). 메모리: 글 칸 약 0.5 ~ 1 GB를 표집 뒤 버림.

## 6. P0 (선택, 제출 관문 아님) — `p0_h5.py`

- 대리 바탕 Cq(v21-H54 `cq_base.py`, train OOF, BA 0.7302) 위에 den42pin `refine()`을 그대로 걸고, Residual을 fold ≠ k의 (a) train만 (b) train + 같은 표집 함수의 외부 행으로 맞춰 fold k 행에 씀. 18-way BA · 무리 안 BA(refine 뒤) · LR evidence 단독 무리 안 BA를 적음.
- 쓰임(결과 전): **무리 안 BA(refine 뒤)가 어느 무리든 (b) − (a) < −0.02면 빌드 · 표집 버그를 의심하고 S1에 결정 요청**(기본값: 제출하지 않음). 그 밖에는 숫자만 적고 그대로 push · 제출(R101: LB로 잼).

## 7. 실행 · 제출

- Kaggle: 우리 커널 RUNNING · QUEUED 2개면 push 기다림(앞쪽 `until … sleep 60` 루프, Bash 9분). 커밋 런 > 0.3h면 멈추고 status. 실패면 같은 바이트 1번 더.
- COMPLETE · `submission.parquet` 있음 · 로그에 `resext pool rows` 줄(외부 행 수 > 0) → 제출 1칸(메시지 'R101 R3g-01 Residual fit + pool v22 rows, den42pin base'). 제출 직전 그 UTC 날 우리 제출 수를 셈: **4 이상이면 다음 UTC 날로 미룸**(autopilot 1칸).

## 8. 판정 (결과 전, R101 · 지시서, 고치지 않음)

| LB | 판정 |
|---|---|
| **≥ 0.745** | 새 바탕 후보(S1이 표에 적음), 다음 손잡이는 그 위 |
| **= 0.744** | 같은 방향 한 칸 더(R3g-02 Gemini strength · gate) 판은 S1이 정함 |
| **= 0.743** | 기준보다 한 칸 아래(R74 잡음 0.002 안) → 닫음 쪽 제안, S1이 정함 |
| **≤ 0.742** | 닫음(R3g-01 방향, 이 자리 외부 행) |
| 제출 오류 | 셀 34 예외 또는 시간 넘김 → 다시 내지 않고 S1에 알림 |

- 카드 값은 Δ와 순위(공개 LB 동점 수)로 함께 적습니다(R102). 기대: 대리 E×p +0.0005(R3 7회차, p 0.25).
- R74: 0.745 한 번은 잡음 안. 두 번 읽기는 이 카드 승인(제출 1) 밖이라 S1 몫.

## 9. 예산
- 서버 CPU: 리허설 · P0 약 15 ~ 30분, 감시 루프. 받기 250 MB(≤ 3 GB). Kaggle GPU 커밋 런 ≤ 0.3h 1판(실패 시 같은 바이트 1번). 제출 1칸.
