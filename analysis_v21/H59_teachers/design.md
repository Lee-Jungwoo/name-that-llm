# v21-H59 design: 한 바탕 여러 선생 증류 우도 대조 (PC P0, T1 task_1aa977c6057e · ctx_a5323349d71d, S1 12-13 12:4x)

- **R75 첫 줄**: A(Av734p20 · Av734q38)에 이 칸 없음 → 새 칸(무게 0에서 더함). 바뀐 행 수는 판정 출력의 고침 + 망침 + 안 바뀐 변경으로 잼.
- 비교 기준: v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 대리 바탕(R78) = **Cq = Bn + 1.2 · q38r4 · [Bn 1 · 2위 차 낮은 25 %]**(`analysis_v21/H54_cqerr/cq_base.py`, BA 0.7302 assert).
- 근거: R1 4차 R1d-01(`out/orchestration/research/R1_kaggle_public_20261213-1245.md`) + S1 12:5x 지시로 **R3d-03 합침**(`R3_external_data_20261213-1310.md`: 같은 바탕 Gemini-3.1-Pro · DeepSeek-V4-Flash 선생 더함). 한 P0 런.
- 가설 한 줄: 같은 Qwen3.5-9B 바탕을 서로 다른 선생 출력으로 SFT한 학생들의 **우도 대조**(바탕 · 주제 난이도가 빠짐)가 A가 가장 많이 틀리는 집 사이 경계 GLM ↔ Claude(BA 몫 fable → glm 0.0071 + glm → fable 0.0063)와 Kimi ↔ GPT-5.5(0.0063)를 가른다.
- 바꾸는 요소 하나: Cq 위에 **집 경계 짝 head**(Cq 1 · 2위가 {GLM 둘} × {Claude 다섯}이거나 {kimi-k3, gpt-5.5}인 행에서만 그 두 열의 log-odds를 옮김).

## 외부 가중치 (R76 표: `r76_head.py` → `logs/r76_head.log`, `r76_tensors.py` → `logs/r76_tensors.log`)
모두 Qwen3.5-9B 바탕, HF cardData **Apache-2.0**, GGUF Q4_K_M(static, imatrix 키 없음), sha256 = `models_h59.py` SHA(HF LFS). 받기 합 **34.0 GB**(≤ 40 GB).

| 키 | 선생 | GGUF(올린 이 · rev) | 원본(rev) | 크기 |
|---|---|---|---|---|
| base | — | mradermacher/Qwen3.5-9B-GGUF @664ad08c | Qwen/Qwen3.5-9B @c2022362 | 5.63 GB |
| opus | Claude-Opus-4.6 | mradermacher/…-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF @71f3b252 | Jackrong/…-Distilled-v2 @8723c3cb | 5.63 |
| glm | GLM-5.1 | mradermacher/Qwen3.5-9B-GLM5.1-Distill-v1-GGUF @8ad6a9f5 | Jackrong/Qwen3.5-9B-GLM5.1-Distill-v1 @6fb13974 | 5.63 |
| kimi | Kimi-K3 | mradermacher/Qwen3.5-9B-Kimi-k3-Distilled-GGUF @5172f928 | khazarai/Qwen3.5-9B-Kimi-k3-Distilled @3a8cc8a0 | 5.78 |
| gemini | Gemini-3.1-Pro | Jackrong/Qwen3.5-9B-Gemini-3.1-Pro-Reasoning-Distill-GGUF @2dccc734 | Jackrong/…-Gemini-3.1-Pro-Reasoning-Distill @29d1636f | 5.74 |
| dsv4f | DeepSeek-V4-Flash | mradermacher/Qwen3.5-9B-DeepSeek-V4-Flash-GGUF @c3874432 | Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash @94b7d9e3 | 5.63 |

- 카드와 다른 점: (a) Opus는 카드 R1d-01의 v1 대신 **v2**(R3d-03 판; 같은 양자화 도구 mradermacher static으로 맞춤 — 선생 사이 양자화 차이를 줄임). (b) Gemini GGUF만 Jackrong 직접 양자화(mradermacher판 없음). (c) Negentropy-claude-opus-4.7은 받기 상한 때문에 뺌.
- **왜 GGUF**: bf16 원본은 판마다 19.3 GB × 6 = 116 GB(받기 상한 40 GB 넘음), 미리 양자화된 bnb판은 바탕뿐. PC에 llama.cpp · nvcc 없음 → **gguf-py 0.19.0로 풀어서(dequant) HF Qwen3_5ForCausalLM에 넣고 NF4**(bf16 계산). 이중 양자화(Q4_K → NF4) 잡음은 여섯 판에 같은 길로 들어감.
- R76 머리 대조(`logs/r76_head.log`): 여섯 모두 arch qwen35, 블록 32(kimi만 MTP blk.32 더 있음 → 건너뜀), 같은 텐서 이름 · 모양 427개, **토크나이저 tokens sha 49930cc8a751 · merges 2d0d7c583fcd 여섯 같음**, imatrix 없음. 양자화 섞임만 다름(base Q5_K 24개 · Gemini Q6_K 49개 · 나머지 Q6_K 33개).
- R76 텐서 대조(`logs/r76_tensors.log`, HTTP range로 일부만): llama.cpp 변환(conversion/qwen.py: norm +1, A_log → −exp, V 머리 grouped → tiled 재배열, conv1d squeeze)의 역변환 `g2hf.py`를 HF 바탕 bf16 텐서와 비교. 판정(결과 전): base 모든 텐서 r ≥ 0.99, 증류판 r ≥ 0.9 ∧ r(역변환) ≥ r(역변환 없음). 결과는 로그 끝 줄 `== R76 TENSORS`(V 재배열 텐서: 역변환 r 0.999 vs 없음 0.06 ~ 0.2).

## 데이터 · 실행 (PC 3060, `run_pc59.sh`)
- 행: `rows/rows_h59.txt` 1,561행(`make_rows.py`, 결과 전 고정) = 참 라벨 ∈ T ∪ Cq 1위 ∈ T ∪ Cq 2위 ∈ T, T = claude 다섯 ∪ glm 둘 ∪ kimi-k3 ∪ gpt-5.5(참 라벨 ∈ T 1,349행).
- `nll_h59.py`: 글마다 앞에 `<|endoftext|>`(248044), 256토큰, 토큰별 log p(float16) · 엔트로피 평균 · top1 적중. 200행마다 부분 저장 + 로그 줄(중간 점검 ≥ 4). 정상성: 판마다 nll/토큰 > 6이면 '== H59 NLL SANITY FAIL'(매핑 깨짐)로 멈춤.
- 순서(우선순위): opus → glm → kimi → base → gemini → dsv4f. 다음 판 받기를 지금 판 셈과 겹침(디스크에 최대 2개 11.4 GB).
- 제한: df < 75 %(받기는 < 72 %에서만 시작; 12-13 12:5x PC 70 %), GPU 기다림 < 1.5 GB(최대 2h, nvidia-smi 절대 경로, pgrep 안 씀), **GPU 75분**(첫 셈 시작부터; 남은 시간 < 10분이면 다음 판 안 함, 판마다 --stop_min = min(14, 남은 − 4)). 끝나면 GGUF 모두 지움.
- 시간(추정): 받기 22 MB/s(H55 glm9v3 10 GB 458 s) → 판당 약 4.3분(앞 판 셈과 겹침), 풀기 + NF4 올리기 약 2 ~ 3분, 셈 1,561행 × 약 0.15 s ≈ 4분(H37 27B 0.55 s/행 × 9/27) → 판당 약 7분 GPU, 여섯 약 45 ~ 60분.
- 끝 표시: `out/v21/H59/pc/run.log`의 `== H59 PC DONE <k>/6 models …` / `== H59 PC FAIL: <까닭>`. 결과 `out/v21/H59/pc/nll_<키>.npz`(각 약 1 MB) → 서버 같은 경로 → `judge_h59.py`.
- R80 CPU dry-run(서버): ① `test_nll_h59.py` 작은 무작위 Qwen3_5(4층, 선형 3 + 전체 1) → llama.cpp 정방향 변환 → GGUF → `nll_h59.py --device cpu --quant none` → HF 참조와 토큰 log p 비교: **F32 corr 1.00000 · 최대 |차| 0.0038**(상대 3e-4), Q8_0 corr 0.9989 · 0.087(`logs/test_nll_h59_f32{1,0}.log`). ② 실제 kimi GGUF(MTP 포함, sha256 OK)를 `--layers 4 --limit 4 --dtype bf16`로 서버 CPU에서 읽기 · 풀기 · 올리기 · 셈(`logs/dryrun_real_kimi.log`). 첫 판은 **RSS 13.8 GB에서 OOM**(248,320행 embed · output을 한 번에 풀기) → embed · output을 8,192행 토막으로 풀어 bf16 텐서에 바로 채우게 고침 → 'loaded kimi_dry 56 tensors in 61s'(빠진 매개변수 assert 통과), 셈 단계 RSS 8.3 GB. PC는 RAM 23 GB · 판마다 embed/output bf16 4 GB가 GPU로 감.
- PC smoke(13:1x, 약 1분 GPU, `logs/pc_smoke_h59.log`): 작은 무작위 모델로 cuda bf16 corr 0.9986, **우리 NF4 길 = transformers 자체 NF4 적재 corr 0.99964**(fp32 대비 0.88은 4비트 잡음). gguf 0.19.0을 venv-ntl에 넣음(uv --no-deps), 토크나이저 받아 둠.
- 판정 smoke: `judge_h59.py <가짜 npz 6개> --fake` → `logs/judge_h59_fake.log`(무작위: A_CG 0.476 · A_KG 0.521, Δ −0.0007 → FAIL; 판정 아님).

## 판정 (결과 전 고정; `judge_h59.py`는 결과가 오기 전에 이 절 그대로 커밋)
특징(행마다, 그 행이 모든 판에서 셈된 경우): NLL_m = 토큰 평균 −log p. **C_CG = NLL_opus − NLL_glm**, **C_KG = NLL_kimi − ½(NLL_opus + NLL_glm)**, 선생 중심화 NLL_m − 평균_선생 NLL(선생 = base 뺀 판), base가 있으면 ΔNLL_m = NLL_m − NLL_base.
1. **① 짝 AUC(train 날것, 특징 하나, 방향 미리 정함)**: A_CG = AUC(C_CG; 양성 = 참 GLM 둘 300행, 음성 = 참 Claude 다섯 750행), A_KG = AUC(−C_KG; 양성 = 참 kimi 150, 음성 = 참 gpt-5.5 150). **통과: max(A_CG, A_KG) ≥ 0.68. 즉시 닫음: 둘 다 < 0.62.** (참고만: R3d-03 ① 패널 LR 5-fold AUC Claude vs GLM ≥ 0.75, opus 열 단독 AUC.)
2. **② Cq 위 nested 짝 head**: 짝 p ∈ {CG, KG}마다 바깥 fold k(B0 5 fold). 적용 행 = Cq 1 · 2위가 짝의 두 집에 하나씩 ∧ 특징 있음. head = StandardScaler → LogisticRegression(C 0.1), 입력 = 위 특징 전부 + Cq 1 · 2위 차, 학습 = fold ≠ k ∧ 참 라벨 ∈ 짝의 두 집(목표 = GLM 쪽 / kimi 쪽). 적용: z = 로그 오즈(GLM · kimi 쪽 +); 그 행의 짝 쪽 2위 안 열에 +w·z/2, 맞은편 열에 −w·z/2. w = fold ≠ k 안쪽 4 fold OOF z로 fold ≠ k BA 최고(격자 0 ~ 2 / 0.1, 같으면 작은 w). 두 짝을 함께 넣은 판이 주 입력. 대조 = 짝 행 안에서 특징을 행 단위로 섞은 같은 길(Δ_shuf).
   - `J.paired`(Cq 대비) → Δ, 95 %, 고침/망침, 2 SD = 2√(f/2699).
   - **P0 PASS(전부)**: ① 통과 ∧ **Δ ≥ 2 SD ∧ 95 % 아래 끝 > 0** ∧ 고침 > 1.3 × 망침 ∧ Δ − Δ_shuf ≥ 2 SD. **묶음 후보**: 0 < Δ < 2 SD(R74 합친 판 재료). **FAIL**: Δ ≤ 0 또는 ① 즉시 닫음.
   - 참고(판정 밖): 짝별 Δ, R3d-03 꼴 무리 밖 짝 고침 > 1.5 × 망침, Gemini · DSV4F 열을 뺀 판(R1d-01 원래 셋 + base)의 Δ, 판마다 nll/토큰.
   - 묶음 구조 가정 없음(행 단위 특징) → R79 해당 없음. R1d-03(Kimi 큐) · R1d-04(27B) · R1d-07(Claude 형제)은 ① A_CG ≥ 0.68일 때만 다음 카드로 제안.
3. 미결: 시간 가드로 판이 셋(opus · glm · kimi) 미만이면 "미결(예산 부족)" — 남은 판만 다시 띄움 제안.

## R43 시간 장부(PASS일 때만 지을 Kaggle 판, 추정)
test 약 4,000행 중 경계 행 약 15 ~ 20 %(600 ~ 800행) × 3판(opus · glm · kimi; base는 대조에 필요 없음) × T4 약 0.3 s/행 + 판당 올리기 3분 ≈ **0.3h**. V1 덮개와 다툼 → PASS 문턱 위 이득이 H49 장부 기울기(0.3h ≈ −0.002) + R74 0.002를 넘는지 그때 다시 셈.

## R73 grep (hypotheses_v21 `b7e0b87`, v20 `0332a12`)
- 우도 통계 닫힌 길: v21-H10(Qwen3-8B 바탕 글 단위 우도 12통계, 닫음), H28(같은 회사 열린 가중치 우도 비, 닫음 cda6e93), H40 · H53(우도 통계), R3c-01 ~ 05(보류, V1 INT4 위). R3-10(agy, 서로 다른 바탕 증류 − 바탕, 미실행).
- 이 카드는 **같은 바탕 · 다른 선생 사이 대조**(바탕 · 주제 난이도가 빠짐)이고 결정은 집 경계 짝 두 개에만 → 닫힌 줄 없음.

## 자원 · 승인
서버 CPU ≤ 1h(R76 · dry-run · 판정, nice 10), PC GPU ≤ 1.25h(스크립트 가드 75분), 받기 ≤ 40 GB(34.0), 제출 0. 띄우기는 S1(ssh nohup). 삭제: GGUF는 스크립트가 지움; 판정 뒤 서버 scratch GGUF(dry-run) 지움, nll npz · 로그는 남김.
