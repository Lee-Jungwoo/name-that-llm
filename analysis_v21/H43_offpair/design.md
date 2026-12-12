# v21-H43 design: 무리 밖 혼동 짝 n-gram head를 H19 셀에 더하기 (R2b-02, CPU 대리, 결과 전 커밋)

**R75 확인 줄**: 이 카드가 붙는 단계 = Av734rcc의 H19 셀 B(W 0.25, MAXCH 0.25, 셀 대리 Δ +0.0115, 바뀐 비율 GPT 8.1 % · Claude 3.4 % · Gemini 2.3 % · GLM 13.7 %; check_h19 P1 · P2, result 8e25278). 켜져 있고 결정을 바꿉니다. 다만 H19 결정은 `fam_of(cur)` 무리 **안**에서만 고르므로, 무리를 건너는 결정을 바꾸는 단계는 Av734p20 · rcc 어디에도 없습니다(무게 0, 바뀐 무리 밖 행 0 — `h19core.decide` 코드, R2 G4). 이 카드는 그 빈 자리에 새 단계 하나를 더합니다.

**R73 grep 줄**(HEAD 98b50f2, `무리 밖|off-fam|짝 head|fable.*glm|3-way 게이트`; hypotheses_v19 · v20 · v21, EXPERIMENTS):
- v21-H13 짝 태그 LM(gpt-5.5 ↔ kimi, design 3a8968a, FAIL f2cc14a): 생성형 LM head, 18-way 바뀐 행 0, **head 짝 안 BA 0.800 < A 짝 안 0.847**(공식 글에서 약함, dev adisak 0.92). → 여기는 판별형 TF-IDF + SGD head(H17 M3 꼴), 짝 넷. 같은 숫자(head 짝 안 BA vs A 짝 안 BA)를 짝마다 적어 H13과 견줍니다.
- v21-H39 D2 자료(design b034257, 닫음 cea5e13): **무리 안** K1 틀에서 D2 head가 adisak head보다 −0.0030. → 여기는 **무리 밖** 자리이고, 자료는 H17 · H26 D1 꼴(adisak + strict, 판 22 없음). 참고 팔로 adisak만 판을 같이 재서 "자료를 늘린 몫"을 이 자리에서 숫자로 적습니다.
- v12-H7 fable-5 · GLM 회사 밖 3-way 게이트(00572ed, 기각 −0.0000): v11 블렌드 위, 입력 = 분기 log 확률 9 + **train 문체 27**. → 여기는 A 근사 OOF 위, 입력 = **외부 글로만 맞춘 n-gram head**(train 0행), 짝 넷.
- v21-H17 · H19 · H26 · H33: 모두 무리 안 결정(G4).

**R76 줄**: 외부 산출물을 A 로더에 넣지 않습니다. 외부 자료는 이미 서버에 있는 판(아래 표)이고 head는 우리가 맞춥니다. LB 길이면 head 수치는 H19 `h19_heads.npz` 꼴(vocab · idf · coef · intercept 평문 배열)로 싣습니다.

- 2026-12-13 07:0x KST. T1 v21-H43(task_9f2aa47edb71, dispatch ctx_a75dbc1306d6). 근거: `out/orchestration/research/R2_papers_20261213-0652.md` R2b-02.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 대리 기준 = B0 A 근사 OOF(`analysis_v20/H20_sibclm/judge_h20.py` `load_base`, wBA 0.6402, 2,699행) 위 **H19 셀(check_h19 P1 틀, Δ +0.0115)**.
- 외부 가중치: 없음. 외부 자료:

| 자료 | slug · 올린 이 | 라이선스 | 판 |
|---|---|---|---|
| adisak | `adisak/name-that-llm-generated-passages-18-models` | CC BY 4.0 | 우리 사본 `out/v20/H18/ds/rows_h18_adisak.parquet`(sha256 result에) |
| strict 나머지 | v20-H17 `out/v20/H17/strict_new_rows.parquet`(origin별 출처 · 라이선스는 v20-H17 design 표) | 출처별 | sha256 result에 |

## 1. 가설 · 바꾸는 요소 하나
- 가설: A 근사 OOF 오답 971개 중 373개(38 %)가 무리 밖입니다. 그중 큰 짝은 fable-5 ↔ GLM 두 판 85, gpt-5.5 ↔ kimi 38, kimi ↔ glm-flash 17(+ glm-5.3 9), gpt-5.5 ↔ qwen 13입니다(y · A argmax 둘 다 짝 안인 무리 밖 오답). 회사가 다른 모델끼리는 판별형 n-gram head가 A의 짝 안 판단을 일부 고칩니다.
- 바꾸는 요소: H19 셀 앞에 **무리 밖 짝 단계** 하나.

## 2. 짝 단계 (결과 전 고정)
- 무리 넷: g1 {claude-fable-5, glm-5.3, glm-5.3-flash} · g2 {gpt-5.5, kimi-k3} · g3 {kimi-k3, glm-5.3-flash} · g4 {gpt-5.5, qwen3.8-max}.
- 걸리는 행: A의 top-2가 그 무리에 모두 들어 있고 **두 라벨의 회사가 다른** 행(glm-5.3 ↔ flash처럼 무리 안 짝은 H19 몫이라 빼며, 이 규칙이면 한 행은 무리 하나에만 걸립니다). 대리에서 걸리는 행: g1 171 · g2 117 · g3 16 · g4 75(이 중 A 오답 · 정답이 무리 안: 65 · 24 · 3 · 9).
- 결정: 걸린 행만 `argmax_{c∈g} logA[c] + W·log p_head[c]`, **W 0.5 고정**. 무리 · fold마다 바뀐 비율 > 0.25면 그 칸 건너뜀(H17 꼴 그대로).
- head(무리마다 하나): TF-IDF char_wb 3–5(min_df 3) + word 1–2(min_df 2, 대소문자 유지), sublinear, 각 20만 → SGD log-loss(alpha 2e-6, class_weight balanced, 15 epoch, 시드 0) = H17 M3 · H26 `fit_heads` 설정 그대로. 학습 행 = 외부 글만(train 0행, fold 교차 없음).
- **주 자료 E1 = D1**(H26 `build('D1')` = adisak + strict 나머지, 클래스마다 상한 12,000, adisak 먼저). 참고 팔 E0 = adisak만(판정 아님).

## 3. 합친 판 (R74, 주 입력)
- check_h19 P1 틀(배포 h19core, fold마다 rt head, adisak 확률 = h19_ref, m3 묶음, W 0.25, MAXCH 0.25)을 그대로 쓰고, **H19 decide 앞에** 짝 단계를 둡니다: `cur = 짝 단계(A argmax)` → `h19core.decide(logA, cur, …)`(짝 단계가 바꾼 행도 보호 안 함; 새 무리 안에서 H19가 다시 고름).
- 코드 일치 관문 K0: 짝 단계를 끈 판 = H19 P1 Δ +0.0115 ± 0.001(아니면 중단).
- 짝 차이 = `judge_h20.paired`(prompt 묶음 bootstrap 2,000), 2 SD = 2√(f/2699).

## 4. 판정 (결과 전 숫자)
- 자기 대조(같은 실행): (a) W = 0 → 짝 단계 Δ ≡ 0(아니면 중단). (b) 라벨을 뒤섞어 맞춘 head(시드 7)로 같은 합친 판 → Δ_shuf(합친_shuf − H19).
- **PASS(LB 길 후보)** = 아래 모두:
  1. R74: Δ(합친 vs A) ≥ T, **T = max(Δ H19 단독, Δ 짝 단계 단독) + 2 SD(합친 vs A 줄)** ∧ 95 % 구간 아래 > 0.
  2. 카드: 합친 − H19 짝 Δ ≥ 2 SD(그 짝 줄) ∧ 고침 > 1.3 × 망침.
  3. 뒤섞음: Δ_shuf ≤ 0, 또는 (Δ_shuf > 0이면) (합친 − H19) − Δ_shuf ≥ 2 SD.
  4. V1 덮개 밖: V1이 읽지 않는 행(대리: GLM 두 열 확률 합 순위 하위 75.7 %, 덮개 0.243 = Av734p20)만 따로 본 합친 − H19 Δ > 0.
- **묶음** = 합친 − H19 Δ > 0이고 PASS 아님(다시 돌리지 않음, R74 다음 합친 판 재료). **FAIL** = 합친 − H19 Δ ≤ 0.
- 참고(판정 아님): 짝 단계 단독(H17 꼴 판정 줄), 무리별 걸린 · 바뀐 · 고침 · 망침, **head 짝 안 BA vs A 짝 안 BA**(H13 숫자와 같은 꼴: 정답이 그 무리이고 걸린 행에서 무리 안 BA), E0(adisak만) 같은 표와 E1 − E0 짝 Δ(H39 −0.0030과 견줄 숫자), W 0.25 · 1.0, 순서를 바꾼 판(H19 뒤 짝 단계).

## 5. LB 길 (PASS일 때만, 빌드 · 제출은 S1)
H19 셀 B의 `decide` 앞에 짝 head 넷(평문 배열, h19_heads 꼴)과 걸린 행 규칙을 더한 Av734rcc 사본. bg에 짝 head TF-IDF 넷 추가(4,000행 약 +30 s 추정, GPU 단계와 겹쳐 돎) → R43 장부 영향 CPU < 1분, V1 덮개 0.243 그대로. GPU 0.

## 6. 자원
서버 CPU `nice -n 10`, 2스레드, expq 1건 ≤ 40분(추정: 자료 읽기 3분, head 넷 × 두 자료 × (진짜 · 뒤섞음) 약 15분, 판정 2분). GPU 0, 제출 0, 받기 0. 산출 `out/v21/H43/`, 로그 `analysis_v21/H43_offpair/logs/`.
