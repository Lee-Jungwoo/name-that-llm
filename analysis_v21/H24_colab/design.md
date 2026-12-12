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
