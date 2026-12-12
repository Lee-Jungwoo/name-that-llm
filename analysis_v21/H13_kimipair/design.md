# v21-H13 design: gpt-5.5 ↔ kimi-k3 짝 태그 LM P0 (PC 3060, 결과 전 커밋)

- 날짜: 2026-12-12 23:4x KST. T1 v21-H12 · H13 빌드(task task_9207ca0a2702, dispatch ctx_d3d368f83ed6). 카드: v21-H6 카드 2(`analysis_v21/H6_clmdata/result.md`, 56edc4e). S1 23:2x "H13 PC 먼저".
- 기준(R18): v21 = Av734p20(LB 0.734). P0 비교 기준 = A 근사 OOF **A_w**(v20-H7 L24 세 칸 B0 정직 OOF, 무게 3/2/1, 18-way BA 0.6428). A 전체 OOF는 없습니다.
- **가설 한 줄**: A_w에서 가장 큰 무리 밖 짝(gpt-5.5 ↔ kimi-k3 35행: gpt-5.5 → kimi 18, kimi → gpt-5.5 17)을 2-tag class LM으로 다시 고르면 고침이 망침보다 많다.
- **바꾸는 요소 하나**: Av734p20 결정 맨 끝(GPT 넷 단계 뒤)에 같은 꼴 단계 하나를 더함 — A 답이 gpt-5.5 또는 kimi-k3인 행만 `argmax_2(log p_stack + 0.5 · log p_head)`, 바뀜 > 25 %면 건너뜀. 새 판독기라 H20과 같은 R47 예외.
- **외부 가중치**: 베이스 `Qwen/Qwen3-4B-Base`(HF 공식, Qwen 팀, Apache 2.0, 받는 시점 main; Kaggle 판 `qwen-lm/qwen-3/Transformers/4b-base/1`과 같은 모델) + 시작 어댑터 `sanpier/ntl-classlm-gpt4` v1(sanpier, Apache 2.0, `ntl_classlm_adapter.safetensors` sha256 `5920b178ca9f226a71c684f1d700ac083ee3c161b6f911fa9ff14fa7c9f6e171`, 12-11 판). PC의 Qwen3-8B-Base는 쓰지 않습니다. sanpier 어댑터가 4B용이고, Av734p20 노트북에도 4B가 이미 붙어 있어 단계를 붙일 때 입력이 늘지 않기 때문입니다.
- **데이터**: `out/v21/H13/ds/rows_pair.parquet`(sha256 `c9b3a176…`, `analysis_v21/H12_gptclm/make_rows.py h13`, 로그 `logs/rows_h13.json`). 같은 프롬프트에 두 클래스가 모두 답한 묶음 10,573개(adisak 6,916 · pool 판 20 3,657; pool은 kb_proxy_after_ruling · max_cos_train ≥ 0.3 · max_sim_train_prompt ≥ 0.3 뺌). train 글 TF-IDF cos ≥ 0.3인 묶음은 0개(p99 0.081)였습니다. `RandomState(0)`로 dev 150 묶음(300글), train 5,000 묶음(10,000글, 클래스당 5,000, adisak 3,242 · pool 1,758)을 뽑았습니다. 출처: `adisak/name-that-llm-generated-passages-18-models`(adisak, CC BY 4.0, 12-03 판 sha256 38013e04…), `crtproduction/name-that-llm-open-pool` 판 20(CC BY-SA 4.0). 대회 train 글은 학습에 없습니다.
- 대리 근거(v21-H6, 교정 관문 FAIL이라 참고만): TF-IDF 대리 짝 BA 0.713 → 0.763(+ adisak), A_w 짝 안 강제 BA 0.847.

## 1. 학습 · 읽기 (PC 3060 12GB)

- 코드: `analysis_v21/H12_gptclm/sibtrain.py`(v20-H20 sibtrain + `--init_adapter` · `--ckpt_every` 재개; CPU smoke에서 init 왕복 max|Δ| 0, 재개 max|Δ| 0), `sibscore.py`(H20 그대로, clm_member 읽기 꼴).
- 학습: sanpier 어댑터에서 시작, 태그 {gpt-5.5, kimi-k3}, 판별 CE, 288토큰, fp16 베이스 고정 + fp32 LoRA r16 scale 2.0, 1 epoch, lr 1e-4(새 태그 kimi-k3를 배워야 해서 H20 값), cosine · warmup 3 %, 실효 배치 8글(micro 1 × accum 8), 1,250 step. 중간 점검은 dev 300글 2-way BA로 0 · 25 · 50 · 75 · 100 %에서 5번 합니다.
- 읽기: train 2,699행 전부를 2태그로 읽어 특징 25개(12 × 2 + 쌍 1)를 냅니다(`train_feats.npz`).
- 실행: `run_pc.sh`(S1이 ssh nohup으로 띄움). 순서는 df < 70 % → 입력 sha256 → 4B 받기(없을 때만, 약 8GB, 40분 상한) → GPU 비었는지(< 1.5GB) → **5분 smoke**(같은 배치, 3 step) → 학습(ckpt 100 step마다, 다시 띄우면 재개) → 읽기입니다. **상한 3h**: 스크립트 시작부터 재고, 학습은 3h − 25분에 스스로 멈춰 그때까지 학습한 어댑터를 저장하고 읽기로 넘어갑니다.
- 시간(추정): H20 실측 0.184 s/시퀀스(T4×2) → 3060 한 장 약 0.3 ~ 0.37 s/시퀀스 → 20,000 시퀀스 1.7 ~ 2.1h. 점검 5 × 600 시퀀스 약 5분, 읽기 5,398 시퀀스 약 8분, 받기 10 ~ 20분 → 합 2.2 ~ 2.7h.
- 입력을 PC로 옮기기(서버, 이 T1이 해 둠): `tools/workflow/wsl_sync.sh push out/v21/H13/ds/rows_pair.parquet out/v21/H12/sanpier/ntl_classlm_adapter.safetensors`.

## 2. 판정 (결과 전 고정, `judge_h13.py`)

- head: StandardScaler + 다항 로지스틱, C 격자 {0.01, 0.03, 0.1, 0.3, 1}은 안쪽 프롬프트 묶음 CV logloss로 고릅니다. 공식 정답 {gpt-5.5, kimi-k3} 300행으로 맞추고, B0 fold 교차 맞춤(fold ≠ j로 맞춰 fold j에 적용)을 합니다. LM이 공식 글을 안 봤으므로 2,699행 전체 Δ가 정직합니다.
- 단계: A_w 답이 둘 중 하나인 행만, W 0.5, fold마다 바뀜 > 25 %면 그 fold를 건너뜁니다.
- **PASS**: 18-way Δ(단계 − A_w) ≥ 2√(f/2,699)(f = (고침 + 망침)/2,699) **그리고** 고침 > 망침 × 1.5 → S1에 "Kaggle 커널에서 full head 맞춤 뒤 Av734p20 사본에 단계 붙여 R69 1회 제출" 제안(R43 장부: A가 둘 중 하나로 답한 test 행 약 4,000 × 300/2,699 ≈ 450글 × 2태그 ≈ 2분).
- **묶음**: 0 < Δ < 문턱 또는 고침 ≤ 망침 × 1.5 → 다시 돌리지 않음.
- **FAIL**: Δ ≤ 0 → 이 짝 닫음.
- 학습이 deadline으로 멈췄고 마지막 1/4 구간 dev BA 오름폭 > 0.02이면 "미결(예산 부족)"으로 적습니다.
- 참고(판정 밖): head 단독 2-way BA vs A_w 짝 안 0.8467, dev 곡선.
- 자기 대조(결과 전, `--selftest`): w 0 → Δ 0 · 고침 0 · 망침 0, 무작위 특징 → Δ 0(FAIL), 정답 누설 특징 → Δ +0.0019(고침 5 / 망침 0, PASS) — 판정 길이 행을 실제로 바꿉니다.
- 위험: 실제 A 스택(native · GSQ · V1 · GPT 단계)이 이 짝을 A_w보다 이미 잘 가를 수 있고, A 전체 OOF가 없어 P0로 다 볼 수 없습니다(추정).

## 3. R73

- `grep -n kimi analysis_v19/hypotheses_v19.md` → v19-H4 Kimi-K3 우도 단계 닫음(44126d1, 실제 Kimi 가중치 저장 403 · 시간 0글). 이 카드는 실제 Kimi 가중치가 아니라 4B 베이스 위 태그 대리 LM이라 다른 길입니다. v20-H20(035d802)은 Gemini 넷 · 0에서 학습 · 완전 패널 291개였습니다. 이 카드는 짝 10,573묶음이고, 잘 도는 어댑터에서 시작합니다.

## 4. 삭제

- 판정 뒤 PC `out/v21/H13/sib/ckpt.pt`(재개용, 약 0.4GB)는 run_pc.sh가 끝에 지웁니다. smoke 폴더도 바로 지웁니다. 남김: adapter(약 132MB, PASS면 다음 단계 재료, FAIL이면 지움), train_feats.npz, curve · meta · 로그. Qwen3-4B-Base는 다른 카드가 쓸 수 있어 지우지 않습니다(W팀장 규칙).
