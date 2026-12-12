# v21-H39 design: C1(H26) — H19 rcc 셀의 adisak n-gram head를 D2 head로 바꾸기, CPU P0 + C2 (결과 전 커밋)

S1 06:1x(task_951d4b54a85b / ctx_1c9f0e54e51e). 기준 v21 = Av734p20(LB 0.734); H19 Av734rcc(K1 셀, LB 대기, 09:0x 제출 예정).
근거: v21-H26 result `8704bd5` — D2(adisak + strict 34k + Open Pool 판 22 정리판, ystsuji 뺌) head M3 꼴 +0.0119(PASS), vs adisak +0.0067(묶음).

## 1. 가설 한 줄 · 바꾸는 요소 하나
K1 셀(rt head + n-gram head, W 0.25, Gemini n-gram 끔, 무리 · fold 바뀜 > 0.25면 건너뜀)에서 **n-gram head 학습 자료만** adisak → D2로 바꾸면 무리 안 결정이 낫다.
C2: 같은 틀에서 **Claude n-gram head만** D5(adisak + kaanefekeles 공식 API new_prompt 20,296)로 바꾼 판.

## 2. 판정 (H26 result 2장 문턱 그대로, 결과 전)
- 대리: B0 A 근사 OOF(2,699행), `measure_h26.k1` 틀(rel = 전체 prompt 묶음), 짝 = judge_h20 `paired`(prompt 묶음 2,000).
- **C1 P0 PASS** = K1_D2 vs K1_adisak 짝 Δ ≥ 2 SD ∧ 95 % 아래 끝 > 0 → Av734rcd 빌드 · 점검(push 안 함, 제출 · push는 H19 LB 뒤 R48).
- **C2 P0 PASS** = K1_D2c5(D2, Claude만 D5) vs K1_D2 짝 Δ ≥ 2 SD ∧ 아래 > 0 (그리고 Claude 고침 > 1.3 × 망침). PASS면 rcd head에 Claude D5를 씀.
- 참고(판정 아님): 각 판 vs A, 무리별 고침 · 망침, test 꼴 작은 묶음 rel(m 3, H19 P1 꼴) 같은 비교.
- 자기 대조: K1_adisak vs A가 H17 robust W 0.25 값(+0.0133, 74 / 38)과 같아야 함(코드 일치, 아니면 중단).

## 3. 빌드(PASS일 때만)
H19 `build_assets.py`의 adisak head 맞춤 자리를 D2 자료(measure_h26 build('D2'))로 바꾼 h39 판 → h19_heads 꼴 npz · 새 데이터셋 폴더 · kernel_Av734rcd(Av734rcc 사본, 데이터셋 이름 · head npz만 다름) · check(H19 check_h19 꼴 P1 · P2 · P3). Kaggle 데이터셋 올리기 · 커널 push는 하지 않음(S1 결정).

## 4. 자원
서버 CPU nice 10, 1 ~ 2 스레드, P0 ≤ 30분(head npz는 H26에서 이미 있음, rt head LR만), 빌드 ≤ 40분. GPU 0, 제출 0, 받기 0.
