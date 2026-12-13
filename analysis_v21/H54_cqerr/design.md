# v21-H54 design: Cq 바탕 남은 오류 → GPU 1h 카드 (아이디어 T1, S1 12-13 10:5x, ctx_396f1bc1495d)

- 비교 기준: v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 지금 강한 판 Av734q38(H37, 59782111 채점 중).
- 대리 바탕(R78): **Cq = Bn + 1.2 · q38r4 · [Bn 1 · 2위 차 낮은 25 %]**, Bn = log_softmax(B/3)(`cq_base.py`, H49 weight_h49.py 줄 그대로, BA 0.7302 assert).
- 승인: 서버 CPU 1h(nice 10), GPU 0(스크립트만), 제출 0.

## 1. 남은 오류 표(탐색, 문턱 없음) — `tab_h54.py` → `logs/tab_h54.log`
라벨별 재현율 · 무리 안/밖 BA 몫 · 짝 상위 20 · Bn 확신 4분위 · 정답 순위 · q38r 덮개 넓히기 곡선(정직 OOF q38r4 전 행; 고정 w 1.2 · nested w) · 다른 OOF가 Cq 오류에서 맞히는 몫.
덮개 넓히기(카드 K1)는 탐색 숫자라 판정 문턱이 없음 → "카드 안 지음/지음" 제안만(R74: 단독 탐침 문턱 2 SD · 0.002).

## 2. 카드 K2(Colab 무료 T4 1h): 27B 베이스(LoRA 끔) 중간층 탐침 → Gemini · GPT 무리 안 head
- 가설: q38r 베이스(Qwen3.8-27B NF4)의 **중간층** pooled 상태(사전학습만, 정직)가 마지막 층 미세조정 head(q38r4)보다 형제판(3.7 ↔ 3.8, 5.6 셋)을 더 잘 가른다.
- 바꾸는 요소 하나: Cq 위에 무리 안 head 하나(층은 안쪽 CV로 고름) — Gemini · GPT 무리 행만.
- 데이터: train 1,395행(참 라벨 ∈ {gemini, gpt} ∪ Cq top1 ∈ 그 무리, `rows/rows_h54_gg.txt`), 층 4 · 8 · … · 60 · 63, max_len 256, masked mean(첫 토큰 뺌).
- 외부 가중치: greghavens/Qwen3.8-27B-bnb-4bit rev 26157380225e(Apache-2.0, 7 샤드 sha256 = `analysis_v21/H37_q38r/greghavens_shards.sha256`; A에 붙은 lightningv08 qwen38-27b-nf4와 같은 바이트, H37). LoRA 안 씀.
- 코드: `feat_h54.py`(H37 `q38r_split.py` 두 토막 그대로, POOL_LAYERS · MAX_LEN만 바꿈) · `vm_run_h54.sh`(vm_run_h37t.sh 꼴) · CPU 시험 `test_feat_h54.py` → `logs/test_feat_h54.log` **PASS**(작은 무작위 64층: 모양 · id 순서 · pooled = 통째 hidden_states[l] masked mean, rel 4.2e-4).
- 시간(추정): 받기 + sha 6.5분 · 토막 2.7분 · 올리기 2 × 5분 · 1,395행 × ≈ 0.55 s(H37t off 0.76 s @384 → 256) ≈ 13분 → **약 33분**(하드 55분).
- **판정(결과 전 고정, `judge_h54.py`)**: 무리마다 바깥 fold k; 층 = fold≠k 안쪽 4 fold 무리 안 BA 최고(8 · 16 · … · 56 · 63), head = Scaler → PCA 128 → LR(C 0.05), add = log p − 행 평균을 Cq top1 ∈ f 행의 f 열에, w = 안쪽 OOF로 격자 0 ~ 2. 대조 = 무리 안 라벨 행 단위로 섞은 같은 길.
  - **PASS(전부)**: Δ ≥ max(2 SD, **+0.006**) ∧ 95 % 아래 끝 > 0 ∧ 고침 > 1.3 × 망침 ∧ Δ − Δ_섞음 ≥ 2 SD. 묶음: 0 < Δ < 문턱. FAIL: Δ ≤ 0.
  - +0.006 근거(추정): A에 넣으면 q38r 셀의 같은 두 토막 올리기에 LoRA 끔 job 하나 더(올리기 공유, 25 % 행 ≈ 1,000 × 0.55 s ≈ 0.15h) → V1 덮개 손실 약 −0.001 ~ −0.002(H49 장부 기울기) + R74 잡음 0.002 × 2.
  - 가짜 특징 smoke: `logs/judge_h54_fake.log`(무작위 특징 → gpt +0.0004 1/0, gemini 0 — 판정 아님).
- 끝 표시: `out/run_h54.log`의 `== H54 DONE` / `== H54 FAIL: <까닭>`. 결과 `out/feat_gg.npz` → 서버 `out/v21/H54/feat/feat_gg.npz` → `judge_h54.py`.

## 3. 카드 K4(PC 3060, R2C-03d 뒤): 같은 길을 Claude · GLM · Kimi · Qwen 무리 행(1,394행)
- `run_pc54.sh`(PC에 남은 greghavens 베이스, sha 재확인, 토막 끝에 지움), 판정은 K2와 같은 `judge_h54.py`(무리 claude · glm · kimi · qwen3.8 각각, 같은 문턱).

## 4. R73 · R75 · R80
- R73 grep(hypotheses_v21 `bdf5f13`, v20 `0332a12`): 무리 안 head 닫힌 길 — v20-H20 Gemini 4-tag class LM FAIL(head 4-way 0.555), v21-H22 DeBERTa 무리 안 head 묶음 → 닫음(+0.0033), H13 gpt-5.5 ↔ kimi 짝 태그 LM FAIL, H10 · H28 · H40 · H53 우도 통계 닫음, H17/H19 n-gram head 묶음. **27B 베이스 은닉 상태 탐침은 없음**(우도 통계 아님 · 미세조정 인코더 아님).
- R75: A(Av734q38)에 이 칸 없음(새 칸 = 무게 0에서 더함). 바꾼 행 수는 판정 출력의 고침 + 망침 + 안 바뀐 변경으로 잼.
- R80: P0는 Colab · PC(커널 아님). PASS 뒤 Kaggle 빌드 때 q38r 셀 dry-run에 LoRA 끔 job을 더한 CPU 판을 design 덧붙임에 붙임.
