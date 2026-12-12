# v21-H12 design: GPT class LM v2 — sanpier 어댑터에 adisak 완전 패널 이어 학습 P0 (Kaggle T4×2, 결과 전 커밋)

- 날짜: 2026-12-12 23:3x KST. T1 v21-H12 · H13 빌드(task task_9207ca0a2702, dispatch ctx_d3d368f83ed6). 카드: v21-H6 카드 1(`analysis_v21/H6_clmdata/result.md`, 56edc4e). S1 23:1x 승인: Kaggle T4 P0 ≤ 3.6h, stop 4.5h.
- 기준(R18): v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 이 칸의 현재 판은 sanpier `ntl-classlm-gpt4` v1입니다. 오프라인 head 단독 4-way BA는 0.672이고, 스택 + head는 4-way +0.035 / 18-way +0.0067입니다(sanpier 노트북 셀 0). P0 비교 기준 = **같은 커널에서 sanpier 어댑터로 다시 읽은 값**이고, 단계 흉내의 기준은 A 근사 OOF **A_w**(v20-H7 L24 세 칸 B0 정직 OOF, 3/2/1, 18-way BA 0.6428)입니다.
- **가설 한 줄**: sanpier GPT 4-tag LM(39개 데이터셋, 완전 패널 8,690)을 그 학습에 없던 adisak GPT 넷 완전 패널로 이어 학습하면, 공식 GPT 600행 head 4-way BA가 오르고 마지막 단계 이득이 커진다.
- **바꾸는 요소 하나**: 학습 데이터(adisak 패널 4,000개를 더해 이어 학습). 베이스 · LoRA 꼴(r16, 252 투영, scale 2.0) · 태그 `Model: {c}\n` · 288토큰 · 54특징 · head(C 격자) · 결정(w 0.5, 바뀜 > 25 % 건너뜀)은 그대로입니다. PASS 뒤 Av734p20에서는 `ntl-classlm-gpt4` 입력을 우리 어댑터 · head로 바꾸고 hash 가드 값만 고칩니다(R51 같은 구조 · 같은 출력 꼴).
- **v20 다섯 FAIL과 다른 점(숫자, v21-H6 1장)**: (i) sanpier 39개 목록(queue-ramp 셀 73)에 adisak이 없습니다. adisak 완전 패널 7,831개는 원 학습의 0.90배이고, 이 P0는 그중 4,000개를 씁니다. (ii) 이 LM은 공식 글을 학습하지 않아 "추가 행 단계가 공식 단계를 덮어씀"(native −0.059, #4 −0.080) 구조가 없습니다. (iii) H20(Gemini, 0에서, 완전 패널 291)과 달리 레시피가 LB로 증명된 무리이고, 잘 도는 어댑터에서 시작합니다. CPU 대리 + adisak GPT Δ +0.0467 [+0.017, +0.078]입니다(교정 관문 FAIL이라 참고만).

## 1. 외부 자료

| 무엇 | slug | 올린 이 | 라이선스 | 판 |
|---|---|---|---|---|
| 시작 어댑터 · head · 참고 행 | `sanpier/ntl-classlm-gpt4` | sanpier (Saner Turhaner) | Apache 2.0 | 판 1 (12-11). `ntl_classlm_adapter.safetensors` sha256 `5920b178ca9f226a71c684f1d700ac083ee3c161b6f911fa9ff14fa7c9f6e171`(커널이 assert) |
| 학습 행 | `adisak/name-that-llm-generated-passages-18-models` | adisak | CC BY 4.0 | 12-03 판, sha256 38013e04… (우리 행 `out/v20/H18/ds/rows_h18_adisak.parquet`, reroute 표시 뺀 109,060행) |
| 베이스 | `qwen-lm/qwen-3/Transformers/4b-base/1` (Qwen/Qwen3-4B-Base) | Qwen 팀 | Apache 2.0 | Kaggle 모델 판 1 |
| 우리 데이터셋 | `blkbeansoymilk/ntl-v21h12-data`(비공개, CC BY 4.0): `rows_gpt4.parquet` 7,430,537 B, sha256 `a6221f51…` | 우리 | CC BY 4.0 | 판 1 (12-12 23:30) |

## 2. 데이터

- `make_rows.py h12`(로그 `logs/rows_h12.json`): adisak에서 같은 prompt_group에 GPT 넷이 모두 답한 묶음 7,831개를 골랐습니다. train 2,699글과 TF-IDF(단어 1–2gram) cos ≥ 0.3인 글은 0개였습니다(p99 0.075). `RandomState(0)`로 dev 200 묶음(800글), train 4,000 묶음(16,000글, 클래스당 4,000)을 뽑았습니다. 대회 train 글은 넣지 않았습니다.

## 3. 커널 `blkbeansoymilk/ntl-v21-h12-gptp0` (`make_kernel.py`, 비공개 · 인터넷 끔 · T4×2 · docker 고정 없음)

1. sanpier 어댑터 sha256 assert → sanpier 어댑터로 train 2,699행 4태그 읽기(두 장, 약 7분) → `sib/train_feats_sanpier.npz`.
2. `sibtrain.py --init_adapter <sanpier>`: DDP 두 장, lr 5e-5, 1 epoch, cosine · warmup 3 %, 실효 배치 16글(micro 1 × accum 8 × 2), 1,000 step. dev 400글 4-way BA를 0 · 25 · 50 · 75 · 100 %에서 5번 점검합니다. 스스로 멈춤은 노트북 시작 + 3.9h입니다.
3. 우리 어댑터로 같은 읽기 → `sib/train_feats_ours.npz`. 노트북 hard 4.5h(stop 4.5h 승인 안), expq timeout 5.0h. 끝 표시 `== H12 P0 DONE`, 실패 `== H12 FAIL`.
- 시간(추정): H20 실측 0.184 s/시퀀스(T4×2) × 64,000 시퀀스 = 3.3h + 읽기 2 × 약 0.12h + 적재 약 0.1h → **약 3.6h**.
- CPU 점검(결과 전, 작은 베이스 Qwen2.5-Coder-0.5B, `out/venv_torch`): init 왕복 max|Δ| 0, step 0 dev CE가 시작 어댑터와 같음(2.7221), ckpt 재개 max|Δ| 0. 노트북 실행 셀을 가짜 /kaggle 뿌리에서 흉내 냈습니다(`logs/smoke_sim.log`).

## 4. 판정 (결과 전 고정, `judge_h12.py`, S1 23:1x 문턱)

- **(1) 재현 관문**: sanpier 특징 head 4-way OOF BA(공식 GPT 600행, B0 프롬프트 묶음 5 fold 교차 맞춤, C 격자 {0.01, 0.03, 0.1, 0.3, 1}는 안쪽 CV) = **0.672 ± 0.02**. 어기면 '재현 FAIL'로 적고 판정하지 않습니다. 참고: sanpier 참고 행 8개의 특징 최대 차도 적습니다.
- **(2) 주 지표**: 우리 − sanpier head 4-way BA **Δ ≥ max(0.025, 2√(f/600))**(f = 행 단위 정답 바뀜 (고침 + 망침)/600) **그리고** 프롬프트 묶음 paired bootstrap 2,000회 **95% 구간 아래 > 0**.
- **(3) A_w 흉내**: fold마다 head를 fold ≠ j GPT 행으로 맞추고, A_w 답이 GPT 넷인 fold j 행에 `argmax_4(log p_A + 0.5 log p_head)`를 적용합니다(바뀜 > 25 %면 그 fold 건너뜀). 이것을 sanpier 특징과 우리 특징으로 각각 해서 **18-way Δ(우리 단계 − sanpier 단계) > 0 그리고 고침 > 망침**이어야 합니다.
- **PASS** = (1) ∧ (2) ∧ (3) → 남은 3,831 패널 이어 학습(약 3.2h) → head 600행 다시 맞춤 → Av734p20 사본 입력 하나 교체 FAST_COMMIT → R69 1회 제출. R43 시간 장부는 같은 4태그 · 같은 토큰이라 +0이고, V1 덮개도 그대로입니다.
- **FAIL** = (2)의 Δ ≤ 0 → GPT 데이터 길을 닫습니다. **묶음** = 그 사이 → 다시 돌리지 않습니다.
- 학습이 deadline으로 멈췄고 마지막 1/4 dev BA 오름폭 > 0.02이면 "미결(예산 부족)"로 적습니다.
- 자기 대조(결과 전): 같은 특징 → Δ 0, 18-way Δ 0. 정답 누설 특징 → head Δ +0.392, 단계 Δ +0.0026(판정 길이 행을 바꿈). A_w BA 0.6428을 재현했습니다.

## 5. R73

- `grep -n "class LM\|classlm\|adisak" analysis_v2[01]/hypotheses_v2*.md` → v20-H20 FAIL(035d802, Gemini · 0에서), v20-H18(985fdc1, adisak · q8v5 판독기 · push 안 함), R65(판독기 warm-start 닫음). GPT class LM 데이터 늘리기는 닫힌 적이 없습니다.

## 6. 삭제

- 판정 뒤 FAIL이면 우리 어댑터(132MB)를 지웁니다. 남김: 두 train_feats npz, curve, meta, 로그. smoke 산출물 `out/v21/H12/smoke/`는 커밋 뒤 지웁니다.
