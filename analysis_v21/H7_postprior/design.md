# v21-H7 design: 후처리 · 사전확률 · 분포 맞추기 (아이디어 T1, R72) — 결과 전 커밋

- T1 v21-H7, dispatch ctx_b8174a9524bf, 12-12 22:4x. 기준 v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734).
- 외부 가중치: 없음(CPU 대리만, 공개 노트북은 코드 읽기만). GPU 0, 제출 0.

## 0. 사본 노트북에 이미 있는 후처리 (Av734p20 = V46, 셀 번호 0부터)

| # | 단계 | 어디 | 무엇 | 설정 |
|---|---|---|---|---|
| a | 시험 군집 적응(twin) | 셀 24 infer.py `capped_agglo`, `--adapt_w 1.0 --adapt_thr 0.15` | TF-IDF 군집(크기 ≤ 18) 안 중심화 점수 | 몫 0.35 × w |
| b | Gaussian 묶음 머리 | 셀 24 `gauss.fit(..., n_exact=5, inj=True, repel=True)` | 묶음 크기 ≤ 5는 "한 묶음 한 모델" 정확 주변확률, 큰 묶음은 EM repel | q14v5 0.70, q8v5 0.44 |
| c | **Sinkhorn 균형(사전확률)** | 셀 24 `decide_scores`: target = 0.65·test 주변 + 0.35·train 사전(균등), 100회, `(1−s)·log P + s·log Q` | 예측 빈도를 균등 쪽으로 | **s 0.30, ρ 0.35** |
| d | native q8 섞기 | infer.py `--native_share 0.40` | 섞은 뒤 다시 `decide_scores`(c와 같은 Sinkhorn) | — |
| e | V1 GLM 우도 + PB115 보정 | 셀 30 · 32, `match_temperature`(엔트로피 맞춤 온도), hybrid α 0.50 → 0.60 꼬리 | 앞 40 % 행만 GLM 둘 다시 매김 | max-cover 0.40 |
| f | 형제 잔차 · sibling odds · fable_return 보호 | 셀 34 `pngy_residual`, 0.55·clip(±3), 차 < 0.8 | 같은 회사 안 바꾸기 | — |
| g | 활자 불변식 가면 | 셀 34 (` — `, 굽은 따옴표, em dash) | 규칙 위반 클래스 0 | — |
| h | GPT 넷 class LM + 문체 + 같은 프롬프트 짝 규칙 | 셀 37 `CLM_W 0.5`, 바뀜 > 25 %면 건너뜀 | Luna 둘이면 하나를 Sol/Terra로 | — |
| i | (V51만) GPT-5.6 셋 빈도 교정 | Av734b, 띠 2√(2n/9) 밖 초과분 r → 승산 × 1/(1+3r/n) | **LB 0.732(−0.002, H21 eecfbdf)**, 공식 2,699행에서 바뀐 라벨 0 | — |

빠진 것: (1) Sinkhorn 세기 · 목표를 맞춘 흔적 없음(우리 v3 ρ 0.35와 같은 값), (2) **최종 라벨 뒤** 분포 맞추기 없음(c는 V1 · f · g · h 앞), (3) 회사 안(무리 안) 균형은 V51 GPT 셋만, (4) 클래스별 bias(문턱) 없음, (5) EM prior shift 없음, (6) Sinkhorn 앞 온도 없음.

## 1. 대리와 판정 (모든 카드 공통, 결과 전 고정)

- 대리 = train 2,699행 B0 A 근사 OOF(v20-H7 L24 세 칸 q8v5 · ll8v5 · q14v5 log-softmax 평균, `judge_h20.load_base`, 단독 BA 0.6402). 프롬프트 묶음 5 fold(B0 분할).
- **대리 기준 = c를 그대로 적용한 판**(s 0.30, ρ 0.35, 2,699행 한 번에 — test 약 4,000행과 같은 자릿수). 참고로 argmax(s 0)도 적음.
- 비교: paired Δ BA, 고침 · 망침, f, SD = √(f/2699), 프롬프트 묶음 bootstrap 2,000회 95 % 구간.
- 매개변수를 고르는 카드는 **nested**: fold k 점수는 나머지 네 fold 행의 BA로 고른 값으로만 냄(Sinkhorn · EM은 2,699행 전체에 한 번에 돌리고 점수만 fold로 나눔).
- **P0 PASS**(카드마다 같음): nested Δ ≥ +2 SD **그리고** 95 % 구간 아래 끝 > 0 **그리고** 불균형 test 스트레스(아래) 평균 Δ ≥ 0.
- 불균형 스트레스: 클래스별 표본 비율을 Dirichlet(α = 5)로 뽑아 2,699행에서 복원 없이 부분표본(평균 약 0.6배) 20회, 각 표본에 같은 규칙을 다시 돌려 Δ 평균 · 최소. test가 균등이 아닐 수 있음(train은 150 × 18 균등)을 대신 봄.
- **FAIL**: nested Δ < +2 SD 또는 구간 아래 끝 ≤ 0 → 카드 닫음, 제출 없음. Δ ≤ −2 SD면 "기존 c가 이미 맞음"으로 기록.
- PASS여도 대리 ≠ A 최종(A는 c 뒤 V1 · f · g · h가 라벨을 다시 바꿈) → LB 탐침은 S1 결정. 기대 LB = 대리 Δ × 희석 0.5(추정, c 뒤 단계가 바꾸는 행 몫 근거 없음).

## 2. 카드 (대리 측정 대상)

| 카드 | 바꾸는 요소 하나 | 고정 후보 / 격자 |
|---|---|---|
| K1 Sinkhorn 세기 · 목표 | infer.py `--sinkhorn` s, `--sinkhorn_target_mix` ρ (한 묶음 = c의 두 숫자) | 격자 s ∈ {0, 0.15, 0.30, 0.50, 0.70, 1.0} × ρ ∈ {0, 0.35, 0.70, 1.0}, nested |
| K2 최종 무리 안 균형 | 최종 라벨 뒤 무리(gpt · gemini · claude · glm) 안 Sinkhorn: 그 무리로 예측된 행만, 무리 열 안에서 예측 수를 같게 | 고정 두 판: (i) 전 세기 균형(s 1.0, 목표 균등) (ii) V51 띠 규칙을 모든 무리로 넓힌 판(2√(2n·(k−1)/k²) 밖 초과분만, 승산 × 1/(1+k·r/n)) — 조정 없음, 둘 중 나쁜 판도 함께 적음 |
| K3 클래스별 bias(문턱) | 최종 log 점수에 18차 bias 벡터 b를 더함 | b: 네 fold로 좌표 상승(격자 −1.0 ~ +1.0, 0.1 간격, 3회전) → 남은 fold에 적용, c 뒤에 |
| K4 EM prior shift | Saerens EM으로 test 사전 π̂ 추정 → posterior × π̂/π_train → argmax (c 대신) | 고정(반복 100, 수렴 1e-6). **이론 예상: BA는 label shift 아래 argmax p/π_train이 최적이라 Δ ≤ 0**(정확도용 보정) |
| K5 Sinkhorn 앞 온도 | c 앞 log P에 1/τ | τ ∈ {0.5, 0.7, 1.0, 1.5, 2.0}, nested, s · ρ는 c 그대로 |

- K6(측정 안 함, 기록만): 프롬프트 묶음 안 Hungarian 할당 — v11-H1(e5667e6 · 7705780) LB 0.607 = 차이 없음으로 닫힘(test 프롬프트당 지문 수 작음, 추정). A는 이미 b(n_exact 5 · inj)로 작은 묶음 정확 할당을 함.

## 3. 시간

- CPU 1코어 `nice -n 10`, 5분 안(2,699 × 18, 격자 24 + bootstrap). 받기 0.
