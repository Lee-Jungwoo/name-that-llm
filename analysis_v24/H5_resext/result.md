# v24-H5 R101 R3g-01: den42pin Residual fit + pool v22 무리 행 — result

- T1 v24-H5(task_d97f8b785bd9, dispatch ctx_b6592c024ffa). design 커밋 **778b9fa**(결과 전), 빌드 커밋 d1a50b7.
- 기준: v24 = den42pin(LB 0.744, 제출 59953643).

## 1. 더한 행 (커널 로그 = 서버 리허설 = P0, 셋 다 같은 셈)

`resext pool rows /kaggle/input/datasets/crtproduction/name-that-llm-open-pool/ntl_open_pool.parquet` (커밋 런 로그 `out/v24/H5/kernel_out/ntl-v24-h5-resext.log`, 블록 20 s):

| 단계 | 행 |
|---|---|
| pool 판 24 전체 | 478,404 |
| 무리 4개(16 라벨) | 451,647 |
| `w` > 0 · ystsuji 뺌(R52) | 401,544 |
| − `flag_near_train_prompt`(같은 요청 짝) | −2,302 |
| − `flag_train_prompt_regen` | −0 |
| − `flag_kb_proxy_after_ruling` | −22,941 |
| 표집 중 같은 글(train ∪ test 정규화 일치) | −0 |
| 표집 중 8-gram 겹침 ≥ 0.5 | −0 |
| **더한 행** | **128,000 = 16 라벨 × 8,000** |

- 클래스별: claude-fable-5 · opus-4-6 · opus-4-8 · opus-5 · sonnet-5 / gpt-5.5 · 5.6-luna · 5.6-sol · 5.6-terra · 6-astra / gemini-3.1-pro · 3.6 · 3.7 · 3.8 / glm-5.3 · 5.3-flash 모두 8,000(모자란 클래스 0).
- 겹침 셈은 커밋 런(test = 미리보기 3행)과 서버(test 자리에 train 2,699행)의 값입니다. **채점 런의 실제 test 4k행 기준 셈은 채점 로그에만 있어 볼 수 없습니다**(같은 글 · 8-gram 규칙은 채점 런에서 실제 test로 돎). train 기준 0이라 test 기준도 적을 것으로 봅니다(추정).

## 2. 빌드 · R80 (`logs/make_h5.log`, MAKE H5 PASS)

- `kernel_H5/ntl-v24-h5-resext.ipynb` sha256 `b6d205dc48e7cda64f2d0e6a63a41473b9f427e5e30130fe0ea9195cf1958d30` (바탕 den42pin 10eb5a53).
- 코드 셀 51개 중 **셀 34만** 다름. diff = −1 +52: 맨 앞에 `resext_block.py` 본문 51줄(+), fit 1줄 바꿈:
  ```
  -    post_model = Residual(labels).fit(train_df.text.fillna("").astype(str), train_df.model)
  +    post_model = Residual(labels).fit(list(train_df.text.fillna("").astype(str)) + RESEXT_TEXT, np.r_[train_df.model.to_numpy(dtype=object), np.asarray(RESEXT_MODEL, dtype=object)])
  ```
  (넣은 51줄 = `analysis_v24/H5_resext/resext_block.py` 그대로, `make_h5.py`가 `cn[34] == BLOCK + cb[34].replace(FIT_OLD, FIT_NEW)`로 확인.)
- markdown · notebook metadata 같음. kernel-metadata는 id · title · code_file · dataset_sources(+ `crtproduction/name-that-llm-open-pool/24`)만 다름. docker 2757e0c7 pinning original(push 뒤 `pull -m`에서도 2757e0c7), 비공개 · T4 · 인터넷 끔.
- 서버 리허설(셀 34 블록 + fit 줄 그대로, `/kaggle/input` 뿌리만 바꿈): 표집 18 s, fit(130,699행 특징 + LR 4개) 54 s, predict 2,699행 1.1 s, 최대 RSS 1.28 GB → 채점 런 늘어남 약 1.5 ~ 3분(추정, design 3 ~ 5분 안).

## 3. P0 (선택, 제출 관문 아님; `logs/p0_h5.log`, 서버 1분 42초)

Cq 대리(train OOF 2,699행, BA 0.7302) 위 den42pin `refine()`, fold ≠ k로 Residual 맞춤:

| 팔 | 18-way BA | claude 무리 안 | gpt | gemini | glm | LR 단독 claude | gpt | gemini | glm |
|---|---|---|---|---|---|---|---|---|---|
| 단계 없음 | 0.7302 | 0.8103 | 0.7640 | 0.7133 | 0.9467 | — | — | — | — |
| (a) train만 | 0.7302 | 0.8090 | 0.7667 | 0.7133 | 0.9467 | 0.4016 | 0.3813 | 0.4183 | 0.5367 |
| (b) + pool 128k | 0.7302 | 0.8103 | 0.7680 | 0.7117 | 0.9467 | 0.4617 | 0.3667 | 0.4400 | 0.5500 |

- 18-way BA (b) − (a) = −0.0000 [−0.0011, +0.0011], 고침 1 / 망침 1; (a) − 단계 없음 = +0.0000.
- 무리 안 BA 최저 Δ (b − a) = −0.0017 → **버그 징후 없음**(문턱 −0.02).
- 읽기: LR 단독 무리 안 BA는 claude +0.060 · gemini +0.022 · glm +0.013 · gpt −0.015로 오르지만, gate × 0.10 섞기라 Cq 위 18-way에서는 이 단계 자체가 거의 움직이지 않습니다. den42pin 위 LB 효과도 작을 것으로 봅니다(추정).

## 4. 커밋 런 · 제출

- expq `v24_h5_resext`: push 12-17 15:0x UTC → COMPLETE, **걸린 시간 5분 33초**(한도 0.3h 안), 1판. `submission.parquet` 3행, 로그에 `resext pool rows … added 128000`.
- 제출 직전 UTC 12-17 우리 제출 수 = 2(H3 60016539 · H4 60016601) < 4 → 제출. expq `v24_h5_resext_submit`, **제출 ref 60016836**, 메시지 'R101 R3g-01 Residual fit + pool v22 rows, den42pin base'. 남은 칸 2.

## 5. LB · 판정

(채점 중)
