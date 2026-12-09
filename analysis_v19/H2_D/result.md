# v19-H2 결과

## 1. D smoke (12-09 16:31 → 16:36 KST, `blkbeansoymilk/ntl-v19-h2-dsmoke` v1, job `v19_h2_smoke_d`, 5분 8초) — **PASS**

| 기준(결과 전 고정, design 3.7) | 값 | 판정 |
|---|---|---|
| 로짓 유한 | 40/40 | ✔ |
| 40행 정확도 ≥ 0.40 | **0.90** (틀린 4: gemini-3.7→3.8-flash, glm-5.3→opus-5, glm-5.3→fable-5, kimi-k3→glm-5.3). 약 80%는 어댑터 학습 fold라 라벨 순서 점검용 | ✔ |
| 초/행(첫 배치 뺌) ≤ 1.3 | **0.645** (전체 0.838, 첫 배치 10.3초) | ✔ |
| 치명적 OOM 없음 | 반감 0 | ✔ |
| 이름 사상 argmax = 머리 argmax | 같음, 머리 순서 = 정렬 순서 | ✔ |

- 시간: 휠 설치 16초, 샤드 복사 63.5초(15.1GB, 디스크 여유 2.7TB), 올리기 44.5초(LoRA 496층) → **시작 뒤 2.8분이면 채점 시작**. 벽시계 209.8초.
- GPU 최대 할당 8.49 / 6.87 GiB(올린 뒤 8.07 / 6.45). torch 2.11.0+cu130, transformers 5.14.1, bitsandbytes 0.50.2, T4 × 2.
- 입력: 어댑터 sha256 카드와 같음, 샤드 바이트 4개 같음.
- 가짜 A에 섞기(0.15) 40행 중 9행 바뀜(가짜 A가 무작위라 의미 없음, 경로 점검).
- **D TOKCFG DIFF** (기록만, 통과 기준 아님): 토크나이저 vocab·merges 같고, 40행을 두 토크나이저로 인코딩한 id가 모두 같음. 다른 것은 config의 분류 머리 메타(id2label·label2id·problem_type)와 text_config의 pad_token_id·use_cache·partial_rotary_factor(rope_parameters 안 0.25는 같음; 값은 로그에 20개까지만 남아 이 셋의 값은 모름), tokenizer.json의 pre_tokenizer·decoder 표기. 정확도 0.90으로 보아 영향 없다고 봅니다(추정).
- 산출: `out/v19/H2/smoke_out/smoke_d.json`, `d27b_smoke.npz`, 로그 `ntl-v19-h2-dsmoke.log`(커밋 안 함).

## 2. Dv20pp(D″) 커밋 실행

- 1차(job `v19_h2_dv20pp_commit`, 16:37): `kaggle kernels push` 400 Bad Request(1초). 입력이 대회 포함 53개(dataset 33 + kernel 10 + model 9 + 대회 1)였고, Av20b 47은 push됨 → Kaggle 입력 한도 50으로 추정(S1).
- 고침: 27B 쪽 6개 입력을 우리 비공개 데이터셋 **`blkbeansoymilk/ntl-27b-run6a-bundle`** 하나로 묶음 → 48개.
  - 바이트 그대로 복사했습니다. 어댑터 sha256 `6a1c5d67…ae229`, 샤드 크기 4개, base config·tokenizer md5가 smoke의 takasuh md5와 같음.
  - SOURCES.md에 출처·라이선스 6줄을 적었습니다(tarunnn123 Apache-2.0, nischaydnk ×4 Apache-2.0, takasuh168 base/ 라이선스 표기 없음·Qwen3.8-27B Apache-2.0 파생).
  - 올리기 12-09 16:52 → 17:00, Kaggle ready, `base/` 폴더가 그대로 풀린 것 확인.
  - d27b `locate()`는 묶음이 붙어 있으면 묶음을, 없으면 공개 6개를 씁니다(smoke·D·Dv20p는 그대로).
- 2차(job `v19_h2_dv20pp_commit_r2`, 17:00:37): push 됨(v1).
- r2 `ntl-v19-h2-dv20pp` v1은 Kaggle QUEUED가 이어짐(17:00 → 17:36). S1 지시로 바이트 사본 **`ntl-v19-h2-dv20pq`**(노트북 바이트 같음, 메타는 id·title·code_file만 다름)를 job `v19_h2_dv20pq_commit`으로 17:28:52에 둘째 칸에 냄. 먼저 RUNNING이 되는 쪽을 쓰고, 다른 쪽은 expq cancel + kernels delete.
- 12-09 17:2x S1이 디스크 89% 경고로 `out/v19/H2/bundle_up`(15GB)을 지움(묶음은 Kaggle에서 ready).
- 18:26 S1 결정(msg_0eb1be8b4ba4): dv20pp(77분 QUEUED)는 expq cancel + `kaggle kernels delete -y`로 지움. 같은 바이트 새 슬러그 **`ntl-v19-h2-dv20pr`**(job `v19_h2_dv20pr_commit`)를 18:26:32에 냄. dv20pq는 그대로 둠.
- **dv20pr: 18:27 RUNNING → COMPLETE(약 1분), expq done 18:32.** dv20pq(QUEUED 59분)는 expq cancel + kernels delete.
  - 로그 표식: `H3 Open Pool files: [.../blkbeansoymilk/ntl-open-pool-v20/ntl_open_pool.parquet] rows: [245586]`, `== D27B CHECK OK ==`(묶음에서 어댑터 467,431,840 B·sha 맞음, 샤드 4개 바이트 맞음, 키 3,331), `D27 record {"budget_h": 0.25, "check_rc": 0, "selftest": {"ok": true, ...}}`, `== D CHECK OK ==`, `== H6 KERNEL DONE ==`.
  - `out/v19/H2/kernel_out_Dv20pr/submission.parquet`: 3행 × [id, model](공개 샘플).
  - 커널 `blkbeansoymilk/ntl-v19-h2-dv20pr` v1. 제출은 S1.

## LB 판정 (S1, 12-10 02:2x)

- D″(`blkbeansoymilk/ntl-v19-h2-dv20pr` v1) 제출 59594702 → **LB 0.727**. 비교 Av20c 59590262 = 0.729 → **Δ = −0.002**.
- R31′ 띠(결과 전): Δ ≥ +0.005 채택 후보, −0.002 < Δ < +0.005 몫 0.30 다시, 두 번 다 ≤ A면 계열 닫음 → 채택 후보도 다시도 아님. D30은 내지 않음.
- 흔들림(±0.002) 안이고 대리 셈(−0.0014)과 맞음. 27B 1,100행 × 0.15의 효과는 이 LB로 가릴 수 없음. 27B 계열은 v19-H8 AS27(탄력 약 2,070행, 몫 0.15) 한 번으로 마지막 판정(조건 D″ − Av20c ≥ −0.002 충족). AS27w2(D″ − Av20c > 0 조건)·ApackD(D″ ≥ Av20c 조건)는 내지 않음.
