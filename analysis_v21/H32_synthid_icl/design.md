# v21-H32 design: Gemini SynthID 흔적 CPU 검사(K5) + 조건부 우도 ICL P0 설계(K4) (결과 전 커밋)

T1 (S1 12-13 05:2x, task_ea3b081e30da / dispatch ctx_c660a3a0f9c6). 근거 카드: `out/orchestration/research/R2_papers_20261213-0517.md` K5 · K4.
비교 기준: **v21 = Av734p20**(`ntl-v20-h19-av734p20` v1, LB 0.734). 대리 = B0 A 근사 OOF(`analysis_v20/H20_sibclm/judge_h20.py` `load_base`, L24 세 칸 평균, BA 0.6402, 2,699행).

## 0. 첫머리 줄 (R75 · R76 · R73)
- **R75**: K5 · K4 모두 A의 기존 단계를 바꾸지 않고 **새 칸**(무리 안 결정에 더하는 head)을 제안함. A에 SynthID · ICL 단계는 없음(무게 0 · 바뀐 행 0은 "없는 단계"라서임). 가장 가까운 기존 칸 = H19 CPU 셀 무리 안 head(W 0.25, 고침 97 / 망침 65)와 꺼진 ATLAS 단계(`--atlas_mode off`, R2 F1; 바뀐 행 0). 이 카드는 그 둘을 켜거나 바꾸지 않음.
- **R76**: K5는 외부 산출물을 A 로더에 넣지 않음(서버 CPU 통계만). 토크나이저 = `google/gemma-4-E4B` @ 11b8250 `tokenizer.json` sha256 `7b512484…320a`(Apache-2.0, v12-H10 캐시 `out/v12/H10/tokenizers/gemma/`, 서버에서 sha 확인함). K4는 HF 공식 `Qwen/Qwen3-8B-Base`(Apache-2.0, PC `/home/linux/jw/models/Qwen3-8B-Base`, v21-H10이 받은 판)를 HF transformers로 직접 읽음 — A의 GGUF · segrun 로더를 안 거침. A에 넣는 단계(PASS 뒤)에서는 Kaggle `qwen-lm/qwen-3/Transformers/8b-base/1`(A model_sources에 이미 있음)의 config.json(architectures · vocab_size · num_hidden_layers · torch_dtype)과 tokenizer.json sha를 PC 판과 CPU로 대조한 표를 먼저 붙임.
- **R73 grep**(HEAD 1e0cb04): `grep -i "ICL|in-context|watermark|synthid|조건부 우도|kNN-LM"` → hypotheses_v20 0줄, hypotheses_v21은 이 카드 줄(62행)뿐, EXPERIMENTS 0줄. 닫힌 이웃: v21-H9 F1 · v21-H10(조건 **없는** 열린 LM 우도 통계, 18-way, FAIL), v20-H20 · v21-H12 · H13(class 태그 LoRA **학습** LM), v21-H28(같은 회사 우도 비, 무리 안). K4는 학습 0 · 조건 = 같은 class 실제 글, K5는 우도가 아니라 같은 문맥 뒤 다음 토큰 치우침.
- 외부 가중치 칸: K5 없음(토크나이저 파일만). K4 `Qwen/Qwen3-8B-Base`(Qwen 팀, Apache-2.0, HF main 12-12 받은 판 — 실행 로그에 config sha 기록). 유료 API 0, train 글은 서버 · PC 밖으로 안 보냄.

---

## K5. Gemini SynthID-Text 흔적 (CPU, 복권)

### K5-1 가설 한 줄
Gemini 글에 SynthID-Text(Dathathri et al., Nature 2024; 토너먼트 표집, 앞 H 토큰 문맥 + 비밀 열쇠로 정한 g 값) 흔적이 있으면, **같은 4토큰 문맥 뒤 다음 토큰이 글을 넘어 같은 쪽으로 치우치고, 그 치우침은 문맥 맨 앞 토큰 하나만 바뀌어도 사라진다**(열쇠 해시가 바뀜). 이 "문맥 해시 민감도"가 Gemini 판에서만 튀고, 판마다 열쇠가 다르면 Gemini 넷이 갈린다.

### K5-2 데이터 · 바꾸는 요소
- Open Pool 판 20(`out/v20/T/pool20/ntl_open_pool.parquet`, 245,586행, CC BY-SA 4.0, 우리 사본 `blkbeansoymilk/ntl-open-pool-v20`) 18 라벨 **모두**, 라벨마다 같은 글 지우고 seed 0으로 4,500행 + 공식 train 그 라벨 행(150, 서버 안에서만). 18 라벨을 같은 Gemma 토크나이저 · 같은 행 수로 잼 → Gemini 아닌 14 라벨이 "열쇠 없는 모델들의 자연 퍼짐" 대조.
- 글마다 앞 256토큰(special 없음). 사건 = (문맥 h토큰, 다음 토큰), **같은 글 안에서 같은 문맥은 첫 번만**(SynthID context history masking과 같은 꼴, 반복 구 부풀림 제거).
- 공개 구현 참고(알고리즘 확인용, 실행 안 함): HF transformers 5.24.1 `SynthIDTextWatermarkingConfig`(Apache-2.0, 기본 `ngram_len=5` = 앞 4토큰 문맥). 키 있는 판별기는 열쇠가 없어 못 씀 → 키 없는 통계만.

### K5-3 통계 (h = 4가 주, h ∈ {3, 5}는 참고)
- 문맥 k의 다음 토큰 개수 n_kj, n_k = Σ_j n_kj.
- **같은 문맥 일치** Cw(k) = Σ_j n_kj(n_kj − 1) / (n_k(n_k − 1)) (n_k ≥ 5).
- **뒤 h−1토큰이 같고 맨 앞 토큰만 다른 문맥 쌍 일치** Cx(k1, k2) = Σ_j p_k1j p_k2j (n ≥ 5인 문맥끼리).
- 뒤 h−1토큰 묶음 s마다(n ≥ 5인 문맥이 2개 이상) W_s = 평균 Cw, X_s = 쌍 평균 Cx. **R = Σ_s X_s / Σ_s W_s.** 열쇠가 h토큰 문맥 전체에 걸리면 Cw만 오르고 Cx는 안 올라 **R이 낮아짐**.
- 카드 통계(참고): n_k ≥ 9인 h = 4 문맥의 top-1 몫 평균 T.
- 불확실도: 라벨마다 행을 20묶음으로 나눈 delete-one jackknife SD.
- **Gemini 라벨 g의 z** = (mean_{14 비 Gemini} R − R_g) / √(SD_between(14 비 Gemini R)² + jk_g²).

### K5-4 판정 (결과 전 숫자)
- 자기 점검(먼저, 실패면 중단): 합성 2차 Markov 말뭉치(어휘 60, 4,000글 × 120토큰)에 4토큰 문맥 열쇠 치우침(δ = 1.5, 어휘 절반 green)을 넣은 판의 R이 안 넣은 판보다 낮고 그 차의 z ≥ 4. 또 열쇠 없는 두 seed 판 R 차는 |z| < 3.
- **조건 1(흔적 있음)**: h = 4에서 Gemini 넷 중 하나 이상 z ≥ 4 **그리고** 그 라벨 R이 14 비 Gemini 라벨 R 최솟값보다 낮음. **거짓이면 바로 닫음(FAIL)**.
- **조건 2(판이 갈림)**: (a) 조건 1을 넘은 Gemini 라벨과 z < 2인 Gemini 라벨이 함께 있음, 또는 (b) 넷 모두 넘었으면 판 사이 같은 문맥 일치비 Q(g1, g2) = Σ_k Σ_j p_g1,kj p_g2,kj / √(Cw_g1 Cw_g2)(공통 문맥 평균)의 Gemini 6쌍 평균이 GPT · Claude 형제 20쌍 평균보다 2 SD(형제 쌍 사이 SD) 넘게 낮음.
- **PASS(조건 1 ∧ 2)** → 카드: 판별 문맥 → 토큰 치우침 표를 무리 안 Gemini head 특징으로(H17 결정 꼴 대리 Δ, S1이 정함). **조건 1만** → 흔적은 있으나 판을 못 가름 → 닫음(회사 구분은 A가 이미 함). 참고 표: Gemini 행 gen_route 갈래(vertex · AI Studio · proxy · 빈칸)별 R(행 ≥ 1,500인 갈래만).
- 사전 메모: Gloaguen et al.(arXiv 2405.20777)은 Gemini 1.5 Flash **API** 글에서 흔적을 못 찾았음 → p 0.03(카드).

### K5-5 자원
서버 CPU, expq(`nice -n 10`, OMP 2), 추정 15 ~ 30분 · RAM 약 3GB, timeout 1.5h. GPU 0, 제출 0, 받기 0. 코드 `synthid_probe.py`, 산출 `out/v21/H32/k5/`, 로그 `analysis_v21/H32_synthid_icl/logs/`.

---

## K4. 같은 class 글을 문맥에 둔 조건부 우도(Bayesian ICL, arXiv 2410.21716) — P0 설계만(학습 0)

### K4-1 가설 한 줄
A가 무리(GPT · Claude · Gemini) 안에서 망설이는 행은, 열린 베이스 LM에 **그 class 실제 글 4편을 앞에 두고** 잰 대상 글 우도 log p(x | 예시_c)로 무리 안 순위를 고치면 맞는 쪽으로 간다. 예시 class를 뒤섞은 대조보다 이득이 커야 한다.

### K4-2 바꾸는 요소 하나 · 데이터
- LM: `Qwen/Qwen3-8B-Base` NF4(bnb, bf16 계산), PC RTX 3060 12GB(v21-H10과 같은 적재: GPU 12.6 GiB 최대). Colab 무료 T4는 같은 스크립트 `--budget_min 50`(대체 길).
- 대상 행: B0 fold 0 중 A 근사 argmax가 무리 F ∈ {GPT 5, Claude 5, Gemini 4}인 행(GPT 157 · Claude 156 · Gemini 120 = 433). 그중 **무리 안 top-2 logA 차 < log 2인 행 = 주 대상**(GPT 31 · Claude 11 · Gemini 27 = 69, 서버에서 셈).
- 예시: 공식 train 중 fold ≠ 0(대상과 prompt 겹침 0), class c 행에서 대상 글과 TF-IDF(word 1–2, sublinear, train 전체로 맞춤) cosine 상위 4편, 덜 비슷한 것부터 놓음(가장 비슷한 글이 대상 바로 앞). 예시는 Qwen 토큰 128개로, 대상은 192개로 자름.
- 틀(고정): `Below are several texts written by the same AI model.\n\n### Text 1\n{e1}\n\n### Text 2\n{e2}\n\n### Text 3\n{e3}\n\n### Text 4\n{e4}\n\n### Text 5\n{target}` — 대상 토큰 log p만 셈. s_c = 대상 토큰 평균 log p.
- **팔 A(주, 카드)**: 위 주제 맞춤 예시. **팔 B(참고 · 배치 꼴)**: class마다 고정 예시 4편(fold ≠ 0 그 class 행 중 class TF-IDF 무게중심에 가장 가까운 4편) — prefix KV 캐시를 나눠 쓸 수 있어 test 장부가 약 4배 싸짐. **U(참고)**: 예시 없이 `### Text 1\n{target}` 우도(ICL이 우도를 올리는지만 봄).
- 실행 순서(시간 가드 55분, 끝난 단계까지 저장): ① 주 대상 69행 팔 A → ② 같은 행 U → ③ 같은 행 팔 B → ④ 나머지 무리 행(GPT → Gemini → Claude) 팔 A.

### K4-3 결정 · 판정 (결과 전 숫자)
- 무리 안 점수: z_c = (s_c − mean_{c∈F} s) / σ_F, σ_F = 그 무리 채점 행 전체의 중심화 점수 SD(정답 안 씀, test에서도 같게 셀 수 있음).
- 결정: 대상 행만 `argmax_{c∈F} logA[c] + W·z_c`, **W = 0.5 고정**. 무리 · fold 0에서 바뀐 행이 그 무리 A 답 행(전체 routed)의 25 %를 넘으면 그 무리 건너뜀(H20 MAXCH).
- 짝 차이: `judge_h20.paired` 꼴(fold 0 540행, prompt 묶음 bootstrap 2,000), 2 SD = 2√(f/540).
- **P0 PASS(→ A 칸 카드, S1)**: 주 대상(69행, 팔 A) Δ ≥ 2 SD ∧ 95 % 아래 끝 > 0 ∧ 고침 > 1.3 × 망침 ∧ Δ − Δ_shuf ≥ 2 SD. Δ_shuf = 행마다 class ↔ 점수 열을 무작위 뒤섞은(같은 무리 안) 결정 Δ의 20 seed 평균.
- **묶음**: 0 < Δ < 2 SD. **FAIL**: Δ ≤ 0 또는 Δ − Δ_shuf < 2 SD 이고 Δ < 2 SD.
- **미결(예산 부족)**: 고침 + 망침 < 6(주 대상에서 판단할 행이 너무 적음) → ④까지 끝난 전체 routed 행으로 같은 문턱을 다시 잼(사전 규칙, 이 경우 그것이 주 입력).
- 자기 대조: W = 0 → Δ ≡ 0(아니면 중단). 참고(판정 아님): W 0.25 · 1.0, 팔 B Δ, 무리별 고침 · 망침, head 단독 무리 안 정확도 vs A, U 대비 평균 우도 오름(ICL 효과 크기), PC 토큰/초.

### K4-4 R43 장부 (test 약 4,000행, 9h 상한, PASS일 때만 A에 넣음)
- 대상 = 무리 안 저마진 행 ≈ 12.8 %(fold 0 69 / 540) → 약 510행 × 평균 4.6 class ≈ 2,350 열(팔 A, 열당 약 740토큰 ≈ 1.75M 토큰).
- 2×T4 처리량 = PC 실측 토큰/초 × 0.5(추정, T4 NF4) × 2 GPU. PC 450 tok/s(v21-H10 26.7분 → 추정)이면 1.75M / 450 ≈ **65분 ≈ V1 덮개 −10 %p ≈ LB −0.01(R43 환산)** → 팔 A 그대로는 이득(+0.006 기대)보다 비쌈. 팔 B(class prefix KV 캐시, 대상 192토큰만) ≈ 2,350 × 200 ≈ 0.47M 토큰 ≈ 17분 ≈ 덮개 −3 %p.
- 그래서 P0 PASS여도 **A 칸 카드는 팔 B Δ도 2 SD 이상일 때 팔 B로**, 팔 A만 PASS면 "비용 높음 — 덮개 20 % 아래로 가는지 장부 다시"를 S1 결정으로 올림. 실측 토큰/초는 result에 적어 장부를 다시 셈.

### K4-5 실행 (띄우기는 S1)
- PC: `analysis_v21/H32_synthid_icl/run_pc32.sh`(nohup, df < 80 % 확인, timeout 60분, 끝 표시 `== H32 ICL DONE` / 실패 `== H32 FAIL`). 입력: PC의 `data/name-that-llm/train.csv` + 서버가 만든 `out/v21/H32/k4/icl_plan.json`(행 id · 예시 id만, 글 없음). 출력 `out/v21/H32/k4/icl_scores.npz` → 서버로 받아 `judge_k4.py`.
- PC는 v21-H21이 쓰는 중 → 끝난 뒤 S1이 띄움. Colab 대체: 같은 `icl_lik.py --budget_min 50`(무료 T4 1h, S4 요청서는 S1이 정하면 씀).
- GPU 추정: PC 3060 ≤ 1h(① ~ ③ 약 25분 추정, ④는 남는 시간). 학습 0, 제출 0.

## K5-6 덧붙임(05:3x, 결과 전 — Gemini 값은 아직 안 봄)
- 검정력 점검(대조 라벨 gpt-5.5 하나만, 판정 아님): N 4,500 · n_k ≥ 5에서 h = 4 뒤 3토큰 묶음이 46개뿐(R 0.633) → 검정력 없음. N 6,900 · n_k ≥ 2에서 2,326개(R 0.523). 그래서 **NMIN 5 → 2, N 4,500 → 6,900**으로 바꿈. pool 행이 N보다 적은 라벨(qwen3.8-max 4,566)은 대조에서 뺌(13 비 Gemini 대조). Cw는 n(n−1) 꼴이라 n ≥ 2에서도 치우침 없음.
- 시간: jackknife(20묶음)는 주 통계 h = 4에서만, h ∈ {3, 5}는 점 추정(z 분모 = 라벨 사이 SD만). 판정 문턱(K5-4)은 그대로. selftest(NMIN 2) z(wm) 12.37 · 열쇠 없는 seed z 0.42 → PASS.
