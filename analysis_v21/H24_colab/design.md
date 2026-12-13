# v21-H24 design: Colab 무료 T4 1시간 줄 — 카드 1(a) H22 짝판 deberta-v3-base (결과 전 커밋)

T1 카드(S1 12-13 04:1x, task_5661d7fad822 / 자기 dispatch ctx_c5e13e0d45ac). 근거: 사용자 12-13 04:0x "코랩도 1시간 단위 작업 계속". 기준(R18) v21 = Av734p20(LB 0.734).
세션: `ntl-v21h24a`, `colab new -s ntl-v21h24a --gpu T4` → READY 04:14:19 KST(Tesla T4 15,360 MiB, 무료, 첫 요청에 받음, 거절 없음).

## 줄 규칙
- 무료 T4만(유료 단위 · A100 · L4 요청 안 함). 세션 이름 `ntl-`. [?] · `pgv4-*` 안 건드림. 카드 하나 ≤ 1h(스스로 멈춤 50분, `timeout`), 결과 받고 `colab stop` 뒤 다음 카드. 오늘 합 8h 안.
- VM에 올리는 것: 대회 `train.csv`, 공개 adisak 사본(`rows_h18_adisak.parquet`, CC BY 4.0), 코드. 모델은 VM이 HF에서 직접 받음.

## 카드 1(a): H22 짝판 — 같은 코드, 모델만 deberta-v3-base
- 가설 한 줄: H22(DeBERTa-v3-large, PC)와 같은 adisak 무리 안 head를 **deberta-v3-base**로 T4 50분 안에 학습해도 H17 M6 틀 대리에서 K1(n-gram) 위로 오르는가, 그리고 large와 평균하면 더 오르는가.
- 바꾸는 요소: head 모델 large → base(그에 따른 T4 차이: fp16 autocast + GradScaler(T4에 bf16 없음), torch AdamW(Colab에 bnb 없음), lr 2e-5(base 보통 값; large 1.5e-5), 토큰 예산 4,096 × accum 1(= H22 2,048 × 2와 한 step 토큰 같음)). 데이터 · dev 분할 · 손실 · class 무게 · 점검 4번 · 시간 맞춤 · 시드 0은 H22 `enctrain.py`와 같음(`enctrain_t4.py` = 사본 + 위 두 스위치, diff 9줄).
- 외부 가중치: `microsoft/deberta-v3-base`(Microsoft, MIT, HF main 12-13, `pytorch_model.bin` sha256은 VM `run.log`에 남김). 남이 학습한 과제용 가중치 없음.
- 데이터: H22와 같은 adisak 무리 셋 81,131행(dev 1,200 뺌). 대회 train 글 · 라벨은 점검 로그와 읽기에만(학습 · 고르기 안 씀) → 2,699행 Δ 정직.
- 시간: VM 시작 → 받기(≈ 1분) → 학습 deadline 시작 + 43분(시간 맞춤이 평가 · 저장 몫 10분 남기고 step을 줄임) → 읽기 → 하드 50분. 데이터 앞쪽만 쓰면 meta에 남음.

### 판정 (H22 틀 그대로, `measure_h24.py` = `measure_h22.py` 호출, 결과 json만 `out/v21/H24/a/`)
- **PASS**: H17 판정 3장(Δ ≥ 2 SD ∧ 95 % 아래 끝 > 0 ∧ 고침 > 1.3 × 망침 ∧ Δ − Δ뒤섞음 ≥ 2 SD) ∧ **Δ ≥ +0.0149**(K1 +0.0119 + 0.003).
- **묶음**: 0 < Δ, PASS 아님. **FAIL**: Δ ≤ 0. **미결**: 잘렸고 마지막 1/4 공식 무리 안 BA 오름 > 0.02, PASS 아님.
- 코드 일치(K0꼴): `--with_adk` 판 안의 n-gram 단독 길이 K1 Δ +0.0119(± 0.0006)을 내야 판정(H22와 같음).
- **앙상블 대리(H22 결과가 나온 뒤)**: `ens_logits.py`로 H22 large · H24a base 12열을 무리마다 log-softmax 평균 → 같은 `measure_h24.py`. 앙상블 이득 = 위 PASS 조건 ∧ Δ_ens − max(Δ_large, Δ_base) ≥ +0.003. 아니면 "평균 이득 없음"(단독 판정만 씀).
- 참고(판정 아님): head 단독 무리 안 BA(공식 · dev), large 대비 차이.

## 자원
- Colab 무료 T4 ≤ 50분(카드 1). 서버 CPU: 판정 ≈ 25분 × 2(base 단독 · 앙상블). Kaggle GPU 0, 제출 0.
- 삭제: VM은 세션 종료로 지움. 서버에는 로짓 · curve · meta · 로그만 받음(가중치 0.37GB는 PASS면 받아 둠, 아니면 안 받음).

## 다음 카드
`cards.md`(E × p 순)에서 차례로.

## 카드 b (결과 전 덧붙임, 04:3x — 카드 a 결과 보기 전)
- 가설 한 줄: 카드 a head(adisak만)를 B0 5 fold마다 train의 GPT · Claude · GLM 정답 행(학습 fold, 약 1,700행)으로 2 epoch 이어 학습하면 adisak ↔ train 글 차이가 줄어 대리 Δ가 a보다 +0.003 이상 오른다.
- 바꾸는 요소: head 학습 자료에 train fold 행 더함(이어 학습). 코드 `ftfold.py`(enctrain_t4 함수 그대로 import): lr 1e-5, warmup 10 % · 선형 감소, fp16, AdamW, 토큰 4,096, 시드 0 + k. fold k 행은 그 fold 모델로만 읽음(정직 OOF; B0 분할은 `judge_h20.load_base` 식 그대로 — rt head의 fold 교차 맞춤과 같은 분할).
- 점검: fold마다 이어 학습 전 · 1/4 · 2/4 · 3/4 · 끝 fold k 무리 안 BA(`curve_ft.json`, 판정에 안 씀).
- 판정(`measure_h24.py <b> b`, H22 틀): **PASS** = H17 3장 ∧ Δ ≥ max(Δ_a + 0.003, +0.0149). **묶음** = 0 < Δ, PASS 아님. **FAIL** = Δ ≤ 0. 미결 길 없음(1h 안에 다 끝남; 5 fold 못 끝나면 판정 안 냄).
- 띄우는 조건: 카드 a Δ > 0. a FAIL이면 b 안 띄우고 카드 c로.
- 시간(추정): fold마다 ≈ 1,700행 × 2 epoch ≈ 125 step × 0.37 s ≈ 1분 + 읽기 → 5 fold ≈ 10분. 업로드: a 가중치 0.37GB(40MB × 10조각).
- 덧붙임(04:4x, a 판정 · b 결과 보기 전): a 판정(서버 CPU 약 25분) 기다리는 동안 GPU를 놀리지 않게 b를 바로 띄움. a가 FAIL이어도 b 판정 틀(위 숫자)은 그대로 씀. a 세션 `ntl-v21h24a` 04:14:19 ~ 04:41:46(27분), b 세션 `ntl-v21h24b`.

## 카드 R2-03 (S1 05:2x, 웹 조사 `out/orchestration/research/R2_papers_agy_20261213-0516.md`; 결과 전 커밋)
- 가설 한 줄: CE 선형 head(a · b · H22 FAIL 쪽) 대신 **ModernBERT-base를 같은 prompt 형제 하드 네거티브 2단 SupCon**으로 학습하고 head를 버린 뒤 **공식 train k-NN(B0 fold 교차)**으로 무리 안 점수를 내면 adisak ↔ train 차이를 넘어 K1 대리 위로 오른다.
- 바꾸는 요소: head 꼴(CE 선형 → 대조 임베딩 + 공식 train k-NN). 같은 것: adisak 무리 셋 12클래스 · dev 분할(md5 < 0.03) · 대리 틀(H22 `measure_h22` g6, Gemini는 rt만).
- 외부 가중치: `answerdotai/ModernBERT-base`(Answer.AI, Apache 2.0, HF main 12-13; `model.safetensors` sha256은 VM run 로그). 손실은 DeTeCtive(NeurIPS 2024, 저장소 라이선스 미명시 → 논문 수식 직접 구현).
- 학습(`supcon.py`): 배치 = prompt 묶음 8개의 무리 셋 형제 전부(≈ 64글), 손실 SupCon(모델) + 0.5 · SupCon(무리), τ 0.07, 평균 풀링 + L2, 증강 p 0.5 무작위 연속 구간(≥ 64 토큰), 최대 320 토큰(임베딩은 640), lr 3e-5 · warmup 5 % · 선형 감소, fp16 + GradScaler, AdamW, **2 epoch**(시간 맞춤: deadline 시작 + 42분, 평가 몫 7분), 시드 0. 하드 50분.
- k-NN(`knn_head.py`, 서버 CPU): 행 i · 무리 F마다 fold ≠ fold(i) ∧ 정답 ∈ F인 train 행의 코사인 top-15, 무게 exp(cos/0.1), 표 + 0.5 평활 → 12열 log 확률. selftest: 무작위 임베딩 → 무리 안 BA 0.3145(우연 수준), 정답 누설 임베딩 → 0.9609.
- 점검 5번(학습 전 · 25 · 50 · 75 · 100 %): 공식 무리 안 k-NN BA + dev k-NN BA(`curve.json`). **대조**: 학습 전 ModernBERT 임베딩 k-NN(`emb_train_pre.npy`)도 같은 틀로 잼(참고).
- 판정(`measure_h24.py <r203> r203`, H22 틀): **PASS** = H17 3장 ∧ Δ ≥ +0.0149(K1 + 0.003) ∧ head 단독 무리 안 BA 평균 > 0.58(조사 카드 문턱). **묶음** 0 < Δ, PASS 아님. **FAIL** Δ ≤ 0. **미결**: 시간 맞춤으로 잘렸고 마지막 1/4 공식 BA 오름 > 0.02.
- 조사 카드 문턱(참고 줄로 함께 적음): g3(GPU head만) Δ ≥ max(+0.005, 2 SD) ∧ 95 % 아래 끝 > 0.
- 시간: 세션 `ntl-v21h24c`, ≤ 50분. 서버 CPU ≈ 10분.
- 고침(05:2x, 결과 전): 첫 띄움 smoke 3 step이 OOM(8묶음 ≈ 96글 × 320토큰, 14.3GB) → gradient checkpointing 켬 · 묶음 6개(≈ 48 ~ 72글) · expandable_segments. 세션 1h 안에 들도록 deadline 시작 + 37분, 하드 45분. 학습 전 임베딩 k-NN은 smoke에서 공식 0.3581 · dev 0.2899(우연 수준 근처)로 나옴(학습 전 대조 값, 판정 아님).

## 카드 R2-04 (S1 05:2x, 같은 조사 파일; 결과 전 커밋)
- 가설 한 줄: 같은 prompt 3.7 ↔ 3.8 쌍에 DPO형 문체 선호 최적화(SPO, ImBD AAAI 2025)를 건 Qwen3-4B-Base LoRA의 Δ_y(log π_θ − log π_ref 토큰 평균)와 Style-CPC(Fast-DetectGPT 해석식)가 SFT class LM(H20 · H13 FAIL)보다 3.7 ↔ 3.8을 잘 가른다.
- 바꾸는 요소: head 학습 방식(SFT → 같은 prompt 쌍 선호 손실). 쓰는 자리 = A가 3.7 또는 3.8로 답한 행의 두 열 안 결정(H20 decide 꼴).
- 외부 가중치: `Qwen/Qwen3-4B-Base`(Qwen, Apache 2.0, HF main 12-13, safetensors sha256은 VM run 로그). ImBD 코드 안 씀(수식 직접 구현).
- 데이터(`make_pairs_r204.py`): Open Pool 판 22(`out/v20/T/pool22/ntl_open_pool.parquet`) gemini-3.7-flash · 3.8-flash, 정리(flag_kb_proxy_after_ruling · flag_train_prompt_regen 뺌, max_cos_train < 0.3, served-model 불일치 뺌) 뒤 3.7 7,035 · 3.8 27,092행 → 같은 prompt 묶음마다 쌍 하나 = **4,088쌍**(c0nn1e/ntl-gemini-37-38-flash-matched-pairs 3,418 · alperen5252525 666 · 그 밖 4), dev = 묶음 md5 < 0.06(255쌍, 앞 120쌍만 점검에 씀). `pairs.parquet` sha256 앞 `35e66108629668fb`. 공개 자료만 VM에 올림.
- 학습(`spo.py`): fp16 + LoRA r 8(q · k · v · o, α 16), 쌍 하나씩, 손실 -log σ(β(Δ_38 − Δ_37)), **β 10**(Δ가 토큰 평균이라 — 조사 카드 β 0.1은 합 기준 꼴; 평균 100토큰이면 같은 급), AdamW lr 1e-4, warmup 5 % · 선형 감소, 최대 256토큰, 쌍 최대 1,500(시간 맞춤: deadline 시작 + 38분), 시드 0. grad ckpt.
- 점검 5번(0 · 25 · 50 · 75 · 100 %): dev 쌍 정답률 · 평균 여유(`curve.json`).
- 읽기: A 근사 OOF에서 정답 ∈ {3.7, 3.8} 또는 A 답 ∈ {3.7, 3.8}인 train **335행**만(`rows_mask.npy`, 정답 300) 특징 6열 [Δ, logp_pol, logp_ref, CPC_pol, CPC_ref, log 토큰 수]. 나머지 행 ok = False(판정 길이 안 씀).
- 판정(`judge_r204.py` = `judge_h20.run` 그대로, classes [3.7, 3.8], W 0.5, head = 특징 6열 로지스틱(fold 1 ~ 4 정답 행 맞춤, C 격자 묶음 5-fold) → fold 0 적용): **PASS** = fold 0 Δ ≥ max(+0.005, 2 SD) ∧ 고침 > 1.5 × 망침 ∧ head 단독 3.7 ↔ 3.8 BA(5 fold 교차) ≥ 0.78. **묶음** 0 < Δ. **FAIL** Δ ≤ 0. 참고: 5 fold 교차 Δ.
  - **MAXCH 0.25 → 0.40**(결과 전): 2-way에서 A 무리 안 BA 0.633이라 BA 0.78 head도 바뀐 비율 > 25 %로 건너뛰어 판정이 막힘(selftest 누설 특징: 0.25면 Δ 0 · 바뀜 37.9 %에서 건너뜀). selftest(`logs/selftest_r204.log`): 무작위 특징 Δ 0(FAIL) · 정답 누설 특징 Δ +0.0370 [+0.0241, +0.0500] 고침 20 / 망침 0, BA 1.0(PASS).
- R73: v20-H20(Gemini 4-tag class LM SFT, head 4-way 0.555 FAIL) · v21-H13(gpt-5.5 ↔ kimi SFT, 18-way Δ 0) · K5(Gemini n-gram 닫음, adisak 3.8 130행) — 여기는 손실이 쌍 선호(내용 소거)이고 자료가 3.7 ↔ 3.8 matched pairs 4,088쌍(판 22)이라 다름.
- 시간: 다음 세션 `ntl-v21h24d`, 하드 50분(받기 8GB ≈ 3분 · smoke · 학습 ≤ 38분 · 읽기 335행). 서버 CPU 판정 1분.

## 카드 R2-03 PC판 (S1 06:1x "PC 빔 — 카드 하나 PC로"; Colab R2-03 판정 뒤 · PC 결과 전 커밋)
- 왜 이것: R2-04는 Colab에서 도는 중이고 PC에 Qwen3-4B-Base(지움) · peft가 없음. R2-03은 Colab T4에서 시간 맞춤으로 계획 2 epoch의 0.27(785 / 2,877 step)만 돌아 예산이 묶였던 카드 → PC 3060에서 **같은 코드(`supcon.py`) · 같은 인자로 계획한 2 epoch 전부**(deadline 학습 시작 + 2h, 하드 2.5h).
- 바꾸는 요소: 예산만(785 → 최대 2,877 step). 문턱은 Colab 판과 같음: **PASS** = H17 3장 ∧ Δ ≥ +0.0149 ∧ head 단독 무리 안 BA 평균 > 0.58; 묶음 0 < Δ; FAIL Δ ≤ 0; 미결 = 잘렸고 마지막 1/4 오름 > 0.02. 비교: Colab 판 Δ +0.0030 · head 0.4166.
- 기대(추정, 결과 전): Colab 곡선이 588 → 785 step에서 0.4154 → 0.4155로 평평해서 PASS 확률은 낮음(≈ 0.1). 그래도 2 epoch 전부가 조사 카드가 적은 예산.
- 실행: `run_pc_r203.sh`(H22 run_pc.sh 꼴: GPU 빌 때까지 `/usr/lib/wsl/lib/nvidia-smi` + 다른 venv-ntl python 검사, df < 75 %, 입력 sha256, ModernBERT-base 받기 0.6GB sha256 `340ac08b…23a9`, smoke 3 step). 판정은 서버 `knn_head.py` → `measure_h24.py … r203pc`.
- 삭제: 끝나면 PC 임베딩(< 20MB)은 남김, ModernBERT-base(0.6GB)는 판정 뒤 지움 요청.

## 카드 H40bi — H40 R2B-05 BiScope 특징 Colab T4판 (S1 06:5x "Colab 대기 카드 늘 하나" (a); 결과 전 커밋)
- 일: H40(ctx_63026b4449bf)의 PC 스크립트 `analysis_v21/H40_tokentrace/pc/lik_bi.py`(06:51 판, sha256 앞 `514760ff4e733e69`, H40 미커밋 — 내 사본을 커밋)를 **`--dtype fp16` 스위치 하나만 더한 사본 `lik_bi_t4.py`**로 Colab T4에서 돌려 train 2,699행 22열(fwd 12 + BiScope 역방향 10)을 냄. T4(sm75)에 bf16이 없고, 배포(Kaggle T4)도 fp16이라 오히려 같은 꼴.
- 외부 가중치: `Qwen/Qwen3-8B-Base`(Qwen, Apache 2.0, HF main 12-13; safetensors sha256 VM 로그), NF4(bitsandbytes 0.51.0, VM에 설치).
- 판정은 **H40 쪽**(`judge_bi.py`, H40 design의 결과 전 문턱 — 06:51 판 머리말 그대로: PASS = Δ(B − ctrl) ≥ max(0.004, 2 SD) ∧ 구간 아래 > 0 ∧ Δ(B − F) > 0 ∧ Δ(Bsh − F) ≤ 0). 나는 특징 npz를 `out/v21/H24/h40bi/`에 두고 H40 · S1에 알림(H40 파일 안 건드림). 참고로 같은 판정 코드를 읽기 전용으로 돌려 숫자를 함께 적음.
- 점검: smoke 16행 유한값 확인, 본판 200행마다 진행 로그. fp16 넘침(NaN) 행은 그대로 남아 판정 코드가 처리(H40 규칙).
- 시간: 하드 50분(받기 16GB ≈ 3 ~ 5분 · smoke · 본판). 못 끝나면 `.part.npz`를 받아 다음 세션에서 이어 함(같은 카드 둘째 세션).

## 카드 R2-03 seed 2 (S1 07:2x "지금 띄움"; 결과 전 커밋)
- 같은 코드 · 같은 VM 스크립트(`vm_run_r203s1.sh` = `vm_run_r203.sh`에서 `--seed 1`만, 묶음 순서 · 자르기 증강 · 초기값이 바뀜; dev 분할은 md5라 같음). Colab T4, deadline 시작 + 37분 · 하드 45분(시간 맞춤으로 ≈ 785 step 예상).
- 판정: R2-03과 같은 문턱(H22 틀 3장 ∧ Δ ≥ +0.0149 ∧ head 단독 > 0.58; 묶음 0 < Δ; FAIL Δ ≤ 0; 미결 = 잘림 ∧ 마지막 1/4 오름 > 0.02).
- **평균 판 대리(결과 전)**: seed 0(Colab) · seed 1(Colab) · PC판(2 epoch, 나오면)의 k-NN 12열을 `ens_logits.py` 꼴(무리마다 log-softmax 평균; 셋이면 셋 평균으로 넓힘)로 합쳐 같은 `measure_h24.py`. 평균 이득 = 평균 판이 위 PASS ∧ Δ_avg − max(단독) ≥ +0.003. 아니면 "평균 이득 없음".

## 카드 ATLAS 8B P0 (S1 07:3x "(1) siddhantrajhans ATLAS 융합 P0"; 결과 전 커밋)
- 일: H34 result 5장 R1-01 ATLAS P0를 Colab T4 1장 판으로, **8B 먼저**(14B는 시간 보고). 외부 자료(R76): Kaggle `siddhantrajhans/name-that-llm-pipeline-weights` `atl8_stage1.safetensors`(Apache-2.0, 12-12 07:40Z, 462,749,192 B, sha256 `bfc1d332…c37a`, 18 source · LoRA r 16 q/k/v/o · prefix control [18,1,4096]); `…-pipeline-code` `atlas_member2.py` · `atl_ref16_t4.npz`(sha256 `1acf6b39…7b7f`) · `atl_fusion_s1_s1set4_t4.json`(sha256 `5779a1ec…`, GPT source 11 ~ 15 top-2 · Claude 0 ~ 4 top-3). 베이스 `Qwen/Qwen3-8B-Base`(Apache 2.0, HF). README: stage 1은 pool만 학습 → train 점수 정직.
- T4 1장(15GB)에 Qwen3-8B fp16(임베딩 CPU여도 ≈ 15.2GB)이 안 들어감 → **`atlas_member2_q.py` = 원본 + `--quant int8` 하나**(bnb LLM.int8, lm_head · 임베딩 fp16). 원본 diff 13줄, 라이선스 사본 `ATLAS_LICENSE_apache2.txt`.
- **관문(결과 전)**: 공개 16행(`atl_ref16_t4.npz`, GPT 5 · Claude 5 source) 재현 — **행 중심화 max|Δ| < 0.01**(퓨전은 source LL − 행 평균만 씀) → PASS면 계속, FAIL이면 멈춤. H34의 원값 관문(max|Δ| < 0.01)도 같이 적음(int8이라 원값은 어긋날 수 있음; 원값만 어긋나면 판정은 냄).
- 행: 바탕 = H34 `B + q38r4` nested(BA 0.7309, `atlas_base.py`가 measure_h34 줄 그대로 B 0.7109 재현 assert). GPT 행 = 바탕 top-2에 GPT 라벨 **962행**, Claude 행 = top-3에 Claude **1,121행**, 낮은 확신(1 · 2위 차) 먼저 → 약 10.4k 통과. 50분 안에 못 끝나면 NaN(아직)을 받아 다음 세션에서 남은 행만(`SFX` b, c…).
- 판정(`judge_atlas.py`, H34 R1 카드 문턱 그대로): 퓨전 규칙을 B0 바깥 fold로 다시 맞춤(특징 = source LL − 행 평균, 로지스틱 C 1.0, w는 안쪽 4 fold OOF로 고름, GPT 다음 Claude). **PASS** = 18-way Δ ≥ max(+0.006, 2 SD) ∧ 95 % 아래 > 0 ∧ Claude 고침 > 1.5 × 망침(8B 판은 Gemini source 없음). 묶음 0 < Δ, FAIL Δ ≤ 0, 점수 없는 행 남으면 미결(진행 중). selftest(`logs/selftest_atlas.log`): 무작위 점수 Δ +0.0011(2 SD 0.0029 안, 묶음) · 정답 누설 Δ +0.1157 PASS.
- 시간: 세션마다 하드 50분(받기 16GB ≈ 3 ~ 5분 · 적재 · 관문 · 본판 budget 47분 − 경과). 14B(`atl14_stage1` 619MB)는 T4 1장엔 int8(≈ 15GB)도 빠듯 → 8B 결과 뒤 시간 보고.

### ATLAS 8B P0 fp16 판 (int8 관문 FAIL 07:49 뒤, 결과 전 커밋)
- int8 판 관문 FAIL(result.md). 바꾼 것은 적재 방식 하나: `--quant` 없이 fp16 그대로, 원본 `--emb_cpu`에 더해 **`--head_stream`**(lm_head 1.24GB를 CPU pinned에 두고 8,192행 vocab 조각으로 GPU에 흘려 fp16 matmul → fp32 logsumexp · 정답 logit; 원본 `head(hid).float()` + cross_entropy와 같은 셈). GPU = 층 12.9GiB + LoRA 0.4GiB(T4 14.7GiB 안). 러너 `vm_run_atlas8f.sh`(로그 `run_atlas8f.log`).
- 관문 · 행 · 판정 · 문턱은 위 카드 그대로(행 중심화 max|Δ| < 0.01, 아니면 멈춤; PASS = Δ ≥ max(+0.006, 2 SD) ∧ 아래 > 0 ∧ Claude 고침 > 1.5 × 망침).

### ATLAS 8B fp16 PC판 (S1 07:5x; 결과 전 커밋)
- `atlas_pc.py`: atlas_member2_q의 SourceLinear · Route 그대로, 층 0 ~ 17 / 18 ~ 35 두 묶음을 3060에 번갈아(fp16, 임베딩 CPU, lm_head GPU; chunk 64행의 모든 (행, source) 통과를 A로 → 중간 hidden CPU → B로 끝까지). 러너 `run_pc_atlas8.sh`(GPU 대기 · df < 75 % · sha256 · 관문 → 아니면 멈춤 · 하드 2h).
- 나눔: Colab h = GPT 962행 낮은 확신부터 → Claude; PC = 관문 16행 → Claude 1,121행 → GPT 거꾸로(높은 확신 끝부터). 합칠 때 같은 행이 둘 다 있으면 **PC 값과 Colab 값의 평균**(둘 다 fp16 원본과 같은 셈이라 차는 관문 급), 판정은 합친 npy로 `judge_atlas.py` 그대로. 관문은 각 장비 따로(행 중심화 max|Δ| < 0.01).

## 카드 ATLAS 8B Gemini source P0 (S1 08:4x 기본값; 결과 전 커밋)
- 같은 atl8_stage1, source 5 ~ 8(원작자 `atl_fusion_avg14g_s1set4_t4.json`의 gemini sources; 원작자는 14B 특징만 씀 — 8B Gemini는 아직 아무도 안 잼). 러너 `vm_run_atlas8gem.sh`(fp16 · `--emb_cpu --head_stream`, 관문 = GPT · Claude 16행 재현으로 적재 확인 — Gemini 8B 참조값은 공개 안 됨).
- 바탕 = B + q38r4 + ATLAS(GPT · Claude, judge_atlas.py PASS 판 그대로 다시 셈) BA 0.7398. 행 = 바탕 top-2에 Gemini 라벨 **609행**(낮은 확신 먼저), 609 × 4 ≈ 2.4k 통과(≈ 8분).
- 판정(`atlas_gem.py judge`): 같은 fuse. **PASS** = Δ ≥ max(+0.006, 2 SD) ∧ 95 % 아래 > 0 ∧ Gemini 고침 > 1.5 × 망침; 묶음 0 < Δ; FAIL Δ ≤ 0. selftest(`logs/selftest_atlas_gem.log`): 무작위 Δ +0.0000 · 누설 +0.0570 PASS.

### ATLAS 8B 넓힌 판 PC (S1 08:5x (a); 측정, 판정 아님 — 결과 전 커밋)
- `run_pc_atlas8w.sh`: GPT source로 top-2 밖 1,737행, Claude source로 top-3 밖 1,578행(바탕 B + q38r4의 낮은 확신 먼저) → `pcw/{gpt_rest,claude_rest}.npy`.
- 몫 곡선(H49 시간 가드 근거): 행을 가족별 **낮은 확신 순**으로 q % 까지 넣었을 때(q = 10, 20, …, 100 % of 2,699, 원래 top-k 고르기 무시) judge_atlas.py와 같은 fuse로 Δ · CI. 따로 원래 top-k 안에서 낮은 확신 q % 까지만(시간 가드가 top-k 행 일부만 셀 때)의 Δ도 같이. 문턱 없음(측정), 기본 판정은 PASS 판 그대로.

## 카드 ATLAS 8B GLM · Kimi · Qwen source P0 (S1 08:5x (b) 갈래; Gemini FAIL 뒤 기본값; 결과 전 커밋)
- atl8 source 순서 = 원작자 라벨 순(oof labels): 9 glm-5.3, 10 glm-5.3-flash, 16 kimi-k3, 17 qwen3.8-max. 우리 열 14 qwen · 15 glm · 16 glm-flash · 17 kimi에 맞춰 source 17, 9, 10, 16 순.
- 바탕 = B + q38r4 + ATLAS(GPT · Claude) 0.7398(Gemini 8B는 FAIL이라 뺌). 행 = 바탕 top-2에 넷 중 하나 **992행**(낮은 확신 먼저), 992 × 4 ≈ 4k 통과(≈ 13분). 러너 `vm_run_atlas8oth.sh`, 판정 `atlas_oth.py`(= atlas_gem.py와 같은 fuse · 문턱, 가족만 바꿈; 출력 글자 'Gemini 고침'은 이 가족 고침).
- PASS = Δ ≥ max(+0.006, 2 SD) ∧ 95 % 아래 > 0 ∧ 이 가족 고침 > 1.5 × 망침. selftest(`logs/selftest_atlas_oth.log`): 무작위 Δ −0.0011(2 SD 0.0013 안) · 누설 +0.0374 PASS.

## 카드 H37t: H37 q38r T4 1장 s/행 실측 (S1 09:3x; 결과 전 커밋)
- 일: v21-H37 design 덧붙임 3의 T(T4 1장, train 200행 random_state=2, full LoRA, 토막 둘 forward 합 / 행 = s₁)를 Colab T4로. 코드는 H37 것 그대로(`q38r_split.py` sha256 21ccb5f3…, `q38r_reader.py` 14a7fc74…), 러너 `vm_run_h37t.sh`(run_pc37.sh 꼴: HF greghavens rev 26157380 7 샤드 sha256 → 두 토막 → `p0 --timing 200 --bs 4`). 입력 = H37 pc_in과 같은 5개(SHA256SUMS 일치 확인).
- 문턱은 H37 덧붙임 3 · 4 그대로(R ≥ 0.90 ∧ P ≥ 0.5 ∧ C; T 1,584 s는 H37 · S1 몫). 내 산출 = s₁(full) · s(off) · 토막 올리기 s · peak · `nvidia-smi -L` · R · C · P 재확인 → S1 status(`make_h37.py --s-row`).
- Colab 환경(09:3x 확인): T4, 디스크 113GB, RAM 12GB, transformers 5.24.1 · torch 2.14.1 · qwen3_5 import OK, bnb는 pip. 하드 50분.

## 카드 R2C-03: ATLAS 8B Claude source 이어 학습(H46 글) (S1 10:0x; 결과 전 커밋)
- 일(`atlas_train_c.py`, 러너 `vm_run_r2c03.sh`): atl8_stage1 그대로 올리고(fp16, 임베딩 · lm_head CPU) 기존 A · B · control 얼림. 학습 몫 = **Claude source 0 ~ 4 전용 덧 Δb(v_proj · o_proj, 0 초기화) + 덧 Δcontrol** — 다른 가족 source · 공유 A는 안 바뀜(기본 = '기존 head만 이어 학습'; Ortho-Hydra 직교 기저는 안 함). 목적 = 라벨 source로 그 글의 토큰 평균 NLL(stage 1 꼴의 우도). AdamW lr 1e-4(20 step warmup), bs 2(같은 라벨), 256토큰, grad ckpt, fp16 GradScaler, lm_head는 앞 · 뒤 모두 vocab 조각 흘리기. 시간 맞춤: 마감(T0 + 48분) − Claude 행 점수 예약(1,121 × 5 × 0.20 s + dev + 150 s)까지 학습.
- 자료: H46 `gen_main1/2.parquet` keep 9,985글(공식 Claude 5종, Open Pool v13 프롬프트 중 near-train 깃발 뺀 새 프롬프트 — train 프롬프트와 겹침 없음). 프롬프트 묶음 30개를 dev로 떼서 라벨당 10글(50글) dev 5-way 정확도(학습 전 · 뒤) 기록.
- **H39 · H46과 다른 점(한 줄)**: 그쪽은 판별용 n-gram · TF-IDF head에 글만 더해 rt head와 겹쳐 0이 됐고, 이쪽은 이미 PASS한 **우도 기반 생성 판독기(source별 LM)** 를 같은 프롬프트에 5종이 함께 쓴 공식 글로 맞춰 source 사이 우도 차(퓨전 특징)를 직접 날카롭게 함.
- 관문: 학습 전 공개 16행 재현(중심화 max|Δ| < 0.01) — 아니면 멈춤.
- 판정(`judge_r2c03.py`, H48 틀): 바탕 = B + q38r4 + ATLAS(GPT · Claude 원래) 0.7398, 새 Claude 점수를 같은 1,121행에서 같은 fuse로 한 번 더 더함. **PASS** = Δ ≥ max(+0.006, 2 SD) ∧ 95 % 아래 > 0 ∧ Claude 고침 > 1.5 × 망침; 묶음 0 < Δ; FAIL Δ ≤ 0; 점수 빈 행 있으면 미결. 참고 = 바꿔 끼우기(원래 Claude 대신 새 것). selftest(`logs/selftest_r2c03.log`): 원래 점수 그대로 넣으면 Δ −0.0018(바꿔 끼우기 정확히 0) · 정답 누설 +0.0479 PASS.

### R2C-03 PC짝 (S1 10:2x; 결과 전 커밋)
- `atlas_pc_train.py` + `run_pc_r2c03.sh`: 3060 12GB라 층 0 ~ 17(A) / 18 ~ 35(B) 번갈아. 학습 몫 = Claude source Δb를 **B 묶음 v/o에만**(Δcontrol 없음) → A 출력이 학습과 무관해 학습 글 3,000(라벨당 600)의 A 출력을 한 번 CPU에 캐시, B만 올려 30분 학습(교체 2번). seed 1, lr 2e-4, bs 2, 256토큰, lm_head GPU. dev 50글 = Colab l과 같은 프롬프트.
- 판정 = `judge_r2c03.py` 그대로(같은 문턱; claude_pc2.npy를 넣음). 둘 다 나오면 참고로 Colab · PC 새 Claude 점수의 평균도 같은 판정에.
- R78(S1): 판정 바탕은 A 눈금 — 이 카드는 H48 · H34 틀 그대로 B + q38r4(0.7309, Cq 0.7302와 같은 꼴) + ATLAS GC(0.7398). 바꾸지 않음(design d06b468 결과 전 고정).

### R2C-03d PC 판별 목적판 (S1 10:3x; Colab MLE판 dev 0.840 → 0.680 뒤, 결과 전 커밋)
- `atlas_pc_disc.py` + `run_pc_r2c03d.sh`: MLE 대신 **판별 목적** — 글마다 Claude 5 source의 토큰 평균 로그우도 lp_s를 로짓 lp_s / τ(τ 0.03, fusion json z_std 0.03 ~ 0.09 급)로 한 5-way CE(라벨 = 그 글의 source). Δb는 B 묶음(18 ~ 35) v/o만, A 출력은 글마다 5 source 경로 캐시(1,000글, 라벨당 200), 한 step = 글 1개 × B 통과 5번, lr 1e-4, seed 1, 30분. dev 50글(Colab l과 같은 프롬프트) 정확도 전 · 뒤.
- 판정 = `judge_r2c03.py` 그대로(새 Claude 점수 claude_pcd.npy, 같은 문턱). 

## 카드 H55g: v21-H55 K2 glm9v3 정직 OOF를 Colab T4로 (S1 11:3x; 결과 전 커밋)
- `vm_run_h55g.sh` = run_pc55.sh glm9v3 꼴(probe_l24.py · pipe.py · HF zai-org/GLM-4-9B-0414 rev 645b8482 샤드 1 · 2 + index 잘라내기 그대로). 다른 점: 임베딩 GPU(`--embed_cpu 0`), 시계 T0(스크립트 시작) + 0.80h, 하드 52분. 입력 = out/v21/H55/pc_in/glm9v3_f0..f4 + SHA256SUMS_glm9v3.
- 판정은 H55 design(b349c8e · bd12de3) 그대로: 재현 관문 G1(분할 찾기, 단독 BA 0.567 ~ 0.627) → Bq 위 Δ ≥ 2 SD ∧ 아래 > 0 (judge.py · measure_h55.py glm9v3, 서버).
