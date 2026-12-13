# v21-H55 design: 정직 OOF 없는 공개 fold 어댑터에 OOF 만들기 (Colab · PC) — 결과 전 커밋

- T1 v21-H55 (task task_c6dda609c57e, dispatch ctx_35e0d7947b4f), 12-13 10:53 ~ KST. S1 10:5x 아이디어 T1(R72 · R82).
- 비교 기준(R18): v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 대리 = H34 · H44 틀 **B = H5 M1b 0.7109 · Bq = B + q38r4_oof 0.7309**(nested 몫 2.0 1.4 1.4 2.0 1.3, H37 q38r 채택 뒤 바탕). A 겹침 가드 = Bq + A `lora24_public` OOF(H44 0.7335).
- 승인: 서버 CPU 1h(`nice -n 10`), GPU 0(스크립트 준비만), 제출 0. GPU 실행은 S1이 PC(W) 또는 Colab(S4)로 띄움.

## 1. 찾은 것 (12-13 11:0x Kaggle 검색 · 파일 목록 · 메타; 받은 코드 실행 0)

| 후보 | 백본 · 크기 | fold 어댑터 | 공개 행별 OOF | 저자 OOF BA | 라이선스 | 우리 저장소 grep |
|---|---|---|---|---|---|---|
| **mathleteutd/ntl-two-stage-lora24-members-q8-glm9** `q8v7_f0..f4` | Qwen3-8B-Base, 24층 LoRA24(A l24_predict 꼴) | 5 + full | **없음** | 0.621 | other(설명: 어댑터는 베이스 라이선스 = Apache-2.0) | 0회 |
| 같은 데이터셋 `glm9v3_f0..f4` | GLM-4-9B-0414 앞 25층(keep 20) LoRA24 | 5 + full | **없음** | 0.597 | other(베이스 MIT) | 0회 |
| prvsiyan/ntl-own-expert-l24-filtered-20261123 | Qwen3-8B L24 ctr(자체 형식 safetensors + json) | 5 | 없음(oof_report 요약뿐) | 0.5746 | CC BY-SA 4.0 | 0회 |
| prvsiyan/ntl-qwen8b-comp-only-v4-folds-1122 | Qwen3-8B L24 ctr, 공식 행만 | 5 | 없음 | 0.4577 | CC BY-SA 4.0 | 0회 |
| gougou1/ntl-9bop10k-adapters | Qwen3.5-9B PEFT, 709 + Open Pool | 5 | fold 0 + 1만(`ntllm-9b-soft`) | ? | CC0 | 0회 |
| gougou1/ntl-4b-oof5-adapters | Qwen3-4B PEFT | 5 | 있음(`ntllm-4b-soft` oof_4b.csv) | ? | CC0 | 0회 |
| cedricyux/ntl-v33-m6-d04-adapters-public | Qwen3-14B(ky8ori 사본) D04, 24층 | 5 + 머리 | 없음 | ? | unknown(설명 "Apache-2.0") | R3-4 카드만 |

- 뺀 것(task): H34 · H44에서 잰 것(q38r4 · q14_seth · halley 4종 · WeMM · modernbert · deberta · validation-cache), A 안 L24 셋(q8v5 · q14v5 · ll8v5 = v20-H7 · kaushik 정직 OOF 있음), 27B(T4 1h 밖).
- R75: `q8v7` · `glm9v3` · `mathleteutd` 어댑터 이름은 Av734p20 노트북 코드에 0회(감사 글 credits에만 mathleteutd 이름). A의 `glm9b`는 lucasboesen 인코더 특징(twin · gauss 칸, 얼린 GLM-4 평균 특징)뿐 — **LoRA로 학습한 GLM-4 판독기는 A에 없음**. 새 칸 카드라 "켜져 있는 레버" 확인 대상 아님.
- R73 grep: H44(e858704) halley `glm9b_p4`(GLM-4-9B LoRA, 단독 0.587) Bq 위 −0.0037 FAIL · WeMM-4B 0.621 Bq 위 −0.0015 FAIL — **같은 크기 · 같은 계열 판독기가 Bq 위에서 모두 0 아래**였다는 것이 이 카드의 가장 큰 반대 근거. H23(52dfd9b) L24 머리 OOF 다시 맞춤 닫힘은 A 안 머리 이야기라 다른 칸. H34(b15b84f) q38r4 PASS는 27B.

## 2. 이번 T1에서 짓는 GPU 카드 (K1 q8v7 · K2 glm9v3) — 바꾸는 요소 하나: "그 fold 어댑터의 정직 OOF를 Bq에 한 몫 더함"

### 2.1 실행물 (R80 CPU dry-run 먼저)
- `probe_l24.py` = v20-H7 `probe_v5.py`(A l24_predict 사본, 코드 일치 argmax 0.999 확인된 것) + 바꾼 곳 넷(머리말: 로컬 경로 · meta.json cfg · 임베딩 CPU · keep 밖 키 건너뜀). `pipe.py` = Av734p20 셀 12 바이트 그대로.
- `run_pc55.sh <q8v7|glm9v3>`: PC 3060, fp16 몸통 + 임베딩 CPU, bs 4, 5 어댑터 × 2,699행 × 4 쿼터 = 20단위(단위마다 로그 · npz 저장 = 중간 점검 20번), 시계 1.0h(watchdog, 끝난 쿼터 보존), 하드 1.25h, df < 80 %, GPU < 1.5GB 기다림 최대 2h. glm9v3는 HF `zai-org/GLM-4-9B-0414` rev `645b8482`(MIT)의 shard 1 · 2만 받음(약 10GB, embed + 0 ~ 19층 = keep 20에 필요한 전부; lucasboesen trunc25의 원본과 같음 — trunc_info.json `source zai-org/GLM-4-9B-0414`, fp16 변환은 우리 로드도 같음).
- `dryrun_h55.py`(R80, 서버 CPU): 두 멤버 × 5 fold의 LoRA 키가 모두 keep 안 베이스 모듈에 대응, meta cfg 5 fold 같음, heads.pt 있음, sha 20줄 → **PASS**(`logs/dryrun_h55.log`).
- 판정 사슬(서버 CPU): `analysis_v20/H7_v5fold/judge.py out/v21/H55/pc/<m>_lp.npz out/v21/H55/judge_<m>` (fold 정체: 공식 → B0 → GK → 복원 R, 문턱 그대로 차이 ≥ 0.10 · 순도 ≥ 0.95; 출력 파일 이름은 judge.py 고정 `q8v5_oof_<split>.npz`) → `measure_h55.py <m> [<m2>]`.
- `measure_h55.py` selftest: A 안 q8v5 B0 OOF를 후보로 넣으면 B 위 0.0000 · Bq 위 −0.0022 → FAIL(이미 든 칸은 PASS 안 함, `logs/selftest_measure.log`).
- 시간(추정): PC 8B 약 0.15 ~ 0.2 s/통과(H24 atlas8w 실측 근거) × 13,495 통과 = 34 ~ 45분 + 적재 3분. Colab T4(fp16, 임베딩 GPU)는 v20-H7 Kaggle T4 실측 0.045 ~ 0.056 s/행 기준 12 ~ 15분(+ 베이스 받기). **glm9v3는 받기 10GB가 더 들어 PC 약 1h 또는 Colab 1h.**

### 2.2 P0 관문(결과 전 숫자)
1. **재현 관문 G1**: judge가 분할을 찾고(공식 · B0 · GK · R 중 하나 맞음), 그 분할 OOF 단독 BA가 저자 OOF BA ±0.03 안(q8v7 0.591 ~ 0.651, glm9v3 0.567 ~ 0.627). 못 넘으면 "재현 FAIL"(토크나이저 · 베이스 · 머리 읽기 문제) → 대리 안 잼.
2. 시간 정지로 끝난 쿼터가 2 미만이면 미결(행 부족) — 같은 스크립트 다시(npz 이어 쓰기 없음, 처음부터).

### 2.3 판정 (H44 2.2와 같은 문턱, 주 줄 = 멤버 하나씩)
- **PASS** = Bq 위 Δ ≥ 2 SD ∧ 95 % 구간 아래 > 0 ∧ 누수 경보 없음(단독 ≤ 0.76) ∧ A 겹침 가드(Bq + lora24 위 Δ) > 0.
- **묶음** = 0 < Bq 위 Δ < 2 SD(R74 재료, 다시 안 돌림). **FAIL** = Bq 위 Δ ≤ 0.
- 참고 열(판정 안 바꿈): B 위 Δ, Bq 위 낮은 확신 25 % 행만, Gemini 4종 · GLM 2종 무리 안 BA Δ, 두 멤버 평균(`pair_mean`).
- 기대(추정): K1 q8v7 — 같은 베이스 q8v5 · q14v5가 B 척추에 있어 겹침 큼, p(PASS) ≈ 0.10, PASS면 대리 +0.004 ~ +0.006 → LB 약 +0.0015(H34 환산 1/4 ~ 1/3) → **E × p ≈ +0.00015**. K2 glm9v3 — 다른 백본이나 H44 glm9b_p4가 −0.0037, p ≈ 0.08 → E × p ≈ +0.00012. 정보 값: "≤ 9B LoRA24 공개 fold 어댑터" 갈래를 한 시간씩으로 닫음.

### 2.4 PASS 뒤 (R51 · R43 · R54, 결과 전)
- A 칸: 같은 구조 l24 멤버 줄 하나 추가(셀 27 `{"name": "q8v7", "type": "l24", "adapters": [f0..f4], "keep": 24, …}`, fold 평균) — R51 '같은 구조 · 같은 출력 꼴'. 입력 +1(mathleteutd 데이터셋), glm9v3는 + GLM 베이스 1(lucasboesen trunc25는 이미 A 입력).
- R43 장부: 8B L24 5 어댑터 × 4,000행 2×T4 dp ≈ 0.045 s/행 × 5 × 4,000 / 2 ≈ 0.13h + 적재 0.08h → 약 0.2h. A 여유 0.44h(TRPRE 포함) 중 q38r 칸이 0.28 ~ 0.34h를 먼저 씀 → **낮은 확신 25 % 행만(약 0.05h)** 판으로만 들어감. check_swap + 확신도 분포 가드(R54).

## 3. 자원 · 삭제
- 서버 CPU: 검색 · 메타 · dry-run · selftest 약 3분. 받은 것: 어댑터 10개 1.1GB(`out/v21/H55/pc_in/`, gitignore), 메타 json 몇 KB.
- GPU 0(이 T1). PC 1h × 1 ~ 2(S1이 띄움). 제출 0.
- 삭제: 판정 입력이 나오면 PC의 GLM shard(10GB)는 지움(FAIL · 묶음이면), pc_in 어댑터 1.1GB는 PASS 아니면 지움. selftest 산출물(`out/v21/H55/judge_selftestq8v5/`)은 결과 커밋 때 지움.
