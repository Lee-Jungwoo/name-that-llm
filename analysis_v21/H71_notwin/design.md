# v21-H71 design: A의 twin(같은 prompt 중심화) 끄기 Av734notwin + Kimi probe 덮개 넓히기 설계 — 결과 전 커밋

- 2026-12-13 16:0x KST. T1 v21-H71 (task task_3dbeba7dab8c, dispatch ctx_29b19013213e), S1 12-13 15:5x. 근거: `out/orchestration/research/R1_kaggle_public_20261213-1600.md` R1e-01 · R1e-04 · R1e-08.
- 기준(R18): v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 빌드 바탕 = 같은 출력 꼴 Av734tp(H15 `ntl-v21-h11-av734tp` v1, LB 0.734, sha `1a7a4139…`). 채점 중: H50 V1(59782127) · H56 Av734tpkim(59786511).
- 승인: 서버 CPU 1.5h(`nice -n 10`, 2스레드), GPU 0(빌드만), 제출 0. push · 제출은 S1.
- 외부 가중치: 새로 쓰지 않음(Av734tp 입력 그대로, kernel-metadata 입력 목록 같음).

## 0. R75 줄 (실행 중 판, 코드에서 읽음)
- 셀 27 MODELS: l24 판독기 다섯 모두 `"twin": 0.35`(q14v5 w 3.0 · q8v5 2.0 · ll8v5 1.0 · n14b_clean 2.5 · q25_14 1.0), 인자 `--adapt_w 1.0` · `--adapt_thr 0.15`.
- 셀 24 infer.py `run_l24` 491줄: `out[name + '_twin'] = where(묶음 크기 ≥ 2, cent, 0) * adapt_w * w * twin` — cent는 되찾은 test 묶음(Gte: TF-IDF capped_agglo → qwen 임베딩 묶음 0.70, cap 18) 안에서 은닉 특징을 중심화한 뒤 'centered' 머리로 낸 로짓. **twin 무게 합 = 0.35 × 9.5 = 3.325**(plain 합 22.85, v21-H45).
- `blend`(sk_div 1): 합 / **0이 아닌 항 수 16**(v21-H45 가짜 입력 재현: plain 9 + twin 5 + gauss 2). → twin을 0으로 하면 항 수가 11이 되어 **모든 행의 로짓이 16/11 = 1.455배 날카로워집니다**(Sinkhorn 0.30 · native 0.40 섞기 · V1 · GSQ 앞 확률이 바뀜). 이것은 twin과 다른 요소이므로 아래 1장에서 두 판으로 가릅니다.
- 같은 가정의 다른 자리(이 카드 밖, 기록만): 셀 25 comp_stack `TWIN_W` · `LORA_TWIN_W`(`--comp_w 0.0` → 무게 0, 바뀐 행 0); 셀 15 native_q8 `calibrate`의 centered 몫(fold마다 고른 무게 ≤ 0.5, `--native_cent 1`, native share 0.40) — **이 카드는 건드리지 않음**(R51 한 요소). 셀 16 `complementary_style` twin은 comp 길에서만 씀(무게 0).
- 바뀐 행 수: 채점 런 로그는 안 보이고 test 미리보기는 3행(묶음 0) → test로는 잴 수 없음. 2장 대리에서 셉니다.
- **R75 문턱(결과 전)**: 2장 F1 · Q04 · D13 중 하나라도 주 판(N2) 대 기준의 최종 결정(Sinkhorn 뒤) 바뀐 채점 행 ≥ 20이면 빌드합니다. 셋 다 < 20이면 빌드하지 않고 끝냅니다.

## 1. 빌드 (`make_h71.py`, 바탕 Av734tp 셀 27 한 곳만)
- **주 Av734notwin (N2: twin만 끔, 항 수 16 유지)**: 셀 27 MODELS 다섯 줄 `"twin": 0.35` → `"twin": 1e-9`. twin 항은 남아 `abs(v).max() > 0`(항 수 16)이지만 기여는 ≤ 1e-9 × |cent| × w / 16 ≈ 0(동률 깨기 밖에 영향 없음). → **"같은 prompt 중심화 몫만 0"**이라는 질문 하나만 LB에 묻습니다. cent 계산 · 시간 · Gte · gauss · 그 밖의 바이트 그대로.
- **B안 Av734notwin0 (N1: 글자 그대로 twin 0)**: 같은 다섯 줄 `"twin": 0.0` → twin 항 0, 항 수 11(로짓 ×1.455). 공개 판(siddhant · mizuno)이 '끔'이라 부른 것에 가까운 판일 수 있으나 온도 변화가 섞입니다. 대리에서 N2와 함께 재고, LB 칸이 하나면 N2를 권합니다(미리 정함).
- **합친 판 Av734noinj1notwin (H50 V1 + N2)**: 바탕 = H50 빌드 `ntl-v21-h50-av734noinj1`(sha `1140b29b…`, 59782127 채점 중) + 같은 셀 27 N2 줄. R48: 채점 안 끝난 판 위의 판이므로 그 판 없이 지은 주 판(위)도 함께 있음. R1e-01 순서대로 **H50 LB ≥ 0.735면 이 판, ≤ 0.732면 주 판(Av734tp 바탕)**, 그 사이는 S1.
- **CPU 점검(make, PASS 아니면 요청서 안 냄)**: (a) 바탕 sha, (b) 바탕과 셀 27만 다르고 그 셀에서 `"twin"` 값 다섯 곳만 다름(다른 줄 · 셀 · nb metadata 같음), (c) 셀 27 MODELS 리터럴을 떼어 실행(B14 등 이름은 가짜 문자열) → 다섯 판독기 twin = 1e-9(또는 0.0), 나머지 키 같음, (d) infer.py(셀 24) `run_l24` 491줄 식 · `blend` 원문을 떼어 가짜 항(plain 9 · twin 5 · gauss 2, 묶음 행 · 단독 행)으로 실행: N2는 항 수 16 그대로 · 확률 차 ≤ 1e-6 · argmax는 twin 0 판(항 16)과 같음, N1은 항 수 11, 기준은 16, (e) kernel-metadata 차이 = id · title · code_file뿐(비공개 · T4 · 인터넷 끔 · trpre-ds), (f) expq.validate 0.
- 슬러그(새, 비공개): `blkbeansoymilk/ntl-v21-h71-av734notwin` · `…-av734notwin0` · `…-av734noinj1notwin`.
- FAST_COMMIT 요청서 `req/<이름>.json`(kaggle_kernel, T4×2, done_marker H50과 같은 pool assert 줄, timeout 4h — H50 V1 커밋 실측 5분 + 대기). 제출 요청서 `req/submit_<이름>.json`(s1_decision, 커널 v1). push · 제출은 S1(H50 LB 뒤).

## 2. 대리 (`proxy_h71.py`, 서버 CPU, 판정 보조)
- **바탕(R78)**: Bn = log_softmax(B/3)(`cq_base.load`, BA 0.7109) — Av734tp에는 q38r이 없으므로 주 바탕은 Bn. Cq(0.7302)는 참고 줄.
- **A 꼴 쌓기(A 눈금, 항 16으로 나눈 단위)**: 기준 S0 = Bn + T + G, T = Σ_r 0.35 · w_r · centre_G(L_r) / 16(r = q14v5 3 · q8v5 2 · ll8v5 1 → B0 OOF 판독기 로짓; n14b 2.5 + q25 1.0 몫은 L_A로 — v21-H45 `proxy_temp.py`와 같은 대역), centre_G = 되찾은 묶음(크기 ≥ 2) 안 평균 빼고 log_softmax, 단독 행은 0. G = (0.70 · G14 + 0.44 · G8) / 16(gauss.py 셀 13 원문을 B0 OOF 로짓에 맞춘 대역 머리, fold ≠ k prm, 크기 2 ~ 18 묶음, v21-H60 `gauss_all` base cfg). 결정 = infer.py `decide_scores`(Sinkhorn 0.30 · ρ 0.35) 원문 argmax.
- 판: **N2 = Bn + G**(twin 0, 항 16), **N1 = (Bn + G) × 16/11**, 참고 N½ = Bn + T/2 + G(twin 0.175).
- 틀(v21-H60 `grpframe.make_frame` 그대로): **F1 · Q04**(R79 흉내 틀 둘, 반복 5) · **D13**(Open Pool 채운 4,053행 판, 반복 5) — 판정 셋. 참고: K2(반복 10) · FULL(train 18모델 묶음, 1).
- 비교: v21-H25 `paired2`(prompt 묶음 bootstrap 2,000, 2SD = max(2√(f/n), 2·bootstrap sd)), 바뀐 행.
- **한계(먼저 적음)**: (i) A의 twin은 은닉 특징 중심화 + 따로 학습한 centered 머리인데 대역은 판독기 로그확률을 중심화합니다(H45와 같은 대역; 크기는 다를 수 있음, 부호를 봄). (ii) native · V1 · GSQ · CLM은 대리에 없음 → N1의 온도 효과는 Sinkhorn까지만 보입니다. (iii) train 대리는 묶음 가정에서 LB와 부호가 두 번 어긋났습니다(H14 E2, mizuno) → 대리는 'LB에 물을 만한가'만 가리고, 판정은 LB가 합니다(R74 예외: test 구조 신호).
- **카드 관문(R1e-01 그대로, 결과 전)**: N2가 F1 · Q04 · D13 셋 중 둘 이상에서 Δ ≥ 0 ∧ R75(0장) PASS → '대리가 LB 탐침을 막지 않음'. 관문 FAIL이어도 빌드는 지어 두되(GPU 0) **제출 권고를 하지 않고** S1에 넘깁니다(R79: F1 · Q04 둘 다 부호가 맞아야 '구조 가정 카드 PASS'라는 말은 쓰지 않음 — 이것은 PASS 판정이 아니라 탐침 허가).

## 3. LB 문턱 (결과 전, 고치지 않음 — R1e-01 · R74 예외 test 구조 탐침)
- Av734notwin(N2) 또는 합친 판: **≥ 0.736 → 채택 후보**, 단 R1e-08(4장)대로 같은 바이트 두 번째 읽기 평균 ≥ 0.736일 때 채택 · **0.735 → v22 후보** · **0.733 ~ 0.734 → 'twin은 중립'**(닫지 않음, R74 합친 재료) · **≤ 0.732 → 닫음('A의 twin은 test에서 이득')**.
- **R83(≤ 0.730 = 기준 − 2 × 0.002)**: 같은 방향의 A 가정 = native_q8 centered 몫(셀 15, 같은 prompt 중심화) · gauss 묶음 사후(셀 24, 같은 되찾은 묶음) — '되찾은 묶음 = 같은 prompt' 가정이 test에서도 맞다는 신호이므로 native_cent 0 판 · H50 계열(묶음 가정 끄기) 카드를 닫는 쪽으로 적음.
- N1(B안)을 따로 낸다면 같은 문턱. N2와 N1이 둘 다 나오면 차이 = 온도(항 수) 몫으로 적음.

## 4. R1e-08 줄 (덮개가 런마다 바뀌는 판의 LB 읽기)
- 공개 같은 노트북 재실행 σ ≈ 0.0022(siddhant 6회 0.721 ~ 0.727, 최대 차 0.006). **V1 · Kimi · 27B처럼 시간 마감으로 덮개가 런마다 바뀌는 판(H56 Av734tpkim · Av734q38kim 등)의 LB는 한 번 읽기로 0.736 문턱을 판정하지 않습니다** — 한 번 읽은 ≥ 0.736은 v22 후보, 같은 바이트 두 번 읽은 평균 ≥ 0.736일 때 채택(사용자 12-04 'LB 잡음 재제출 ×2'와 같은 꼴). result.md에 이 줄을 그대로 적습니다.

## 5. R1e-04 Kimi L69 probe 덮개 넓히기 설계 (H56 LB 뒤 S1이 정함)
- H56 지금 판(코드 읽음): Kimi 큐 = near(Kimi 순위 ≤ 3 ∧ 차 < 2) 뒤에 extra(1 · 2위 차 < 1, GPT 형제 짝 아님, GLM 잠금 아님)를 이어 붙인 것, 한 패스 상한 `KIMI_POSITIONS` 104,000 position. probe(L69, 무게 0.10)는 읽은 모든 행에, contrast(Kimi 우도 shift)는 near 행에만. 표는 top-2(+ Kimi 도전자) 안에서만.
- **R43 장부(`ledger_h71.py`, 라벨 안 씀)**: H56 장부(B nominal: V1 덮개 0.2946, Kimi 끝 8.650h, 창 끝 8.8h → 남는 540 s; B slow: 덮개 0.2349, Kimi 끝 8.665h) 위에서 두 판을 셉니다.
  - **(a) 한 패스 채우기**: 같은 패스 position 상한 104k → 138k(H35 design 한 패스 상한) — 더한 행은 L69까지만이 아니라 같은 패스라 추가 시간 = position 비례 계산분만(H35 · H58 실측 2,180 ~ 2,217 s 중 가중치 스트림 1,800 s를 뺀 몫으로 position당 초를 냄).
  - **(b) 40 %**: test 4,053행의 40 %(약 1,621행)를 L69까지 읽음 → 한 패스 상한을 넘으면 L69 전용 패스 추가(H35 design B2 '1,475 s' 실측 추정) → 그만큼 V1 시간을 뺌(V1 초당 행 = H56 장부 v1_s / 덮개 행).
  - 판마다: Kimi 끝 시각, V1 덮개, **V1 덮개 ≥ 0.20(R43)** 여부(nominal · slow 둘 다), CLM 시작 ≤ 8.8h.
- **P0(결과 전 문턱, 카드 그대로)**: 넓힌 행 = H56 큐 밖 ∧ Cq(또는 Bn) 1 · 2위 차가 작은 쪽. Cq + Kimi 위 nested Δ ≥ +2SD ∧ 고침 > 망침 × 1.3. 재료: H35 · H58 L69 풀링 1,168행(`out/v21/H35/kernel_out_p0/h35/pooled.npz` · `out/v21/H58/kernel_out_kimi2/h58/pooled.npz`)이 넓힌 행을 몇 행 담는지 먼저 셉니다 — 담은 행이 < 200이면 CPU P0는 힘이 없으므로 Kaggle 1-GPU 0.6h로 다른 600행 L69(카드 그대로)를 S1에 제안합니다. 이 세션 안에 CPU P0까지 할지는 1.5h 승인 안에서 남는 시간으로 정하고, 못 하면 설계 · 장부까지만 냅니다.
- 빌드 꼴(장부가 되면): H56 `kimi_plan.py` `KIMI_POSITIONS`(a) 또는 L69 전용 둘째 패스(b) — **H56 LB 뒤**. H56 ≤ 0.732면 이 카드도 닫음.

## 6. 시간
- 서버 CPU 약 0.5 ~ 1h(대리 + 빌드 점검 + 장부), GPU 0, 제출 0.
