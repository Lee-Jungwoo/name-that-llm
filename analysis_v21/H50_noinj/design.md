# v21-H50 design: A의 묶음 단사 가정 끄기(Av734noinj) — 결과 전 커밋

- T1 v21-H50 (task task_61c2b67c2f07, dispatch ctx_4462d4fe10f3), S1 12-13 09:4x. 근거: `out/orchestration/research/R2_papers_20261213-0943.md` 카드 R2c-01 · R2c-02.
- 기준(R18): v21 = Av734p20(`blkbeansoymilk/ntl-v20-h19-av734p20` v1, LB 0.734). 빌드 바탕은 같은 출력 꼴의 Av734tp(H15, `ntl-v21-h11-av734tp` v1, LB 0.734, TRPRE).
- 외부 가중치: 새로 쓰지 않음(Av734tp 입력 그대로, `kernel-metadata` 입력 목록 같음).

## 0. R75 줄 (실행 중 판, 코드에서 읽음)
- 셀 27 MODELS: q14v5 `gauss 0.70`(plain w 3.0), q8v5 `gauss 0.44`(plain w 2.0) → 무게 0 아님.
- 셀 24 `run_l24`: `_gcfg = dict(..., n_exact=5, inj=True, iters=5, repel=True)`, `prm['T1'] = prm['Tg'] = 3.0`, 되찾은 test 묶음(Gte) 크기 2 ~ 18 행에만 gauss 점수. gauss.py(셀 13) `group_logpost`: 크기 ≤ 5는 `exact_marginals(..., inj)`(라벨 겹치는 조합 −inf), 6 ~ 18은 `em_marginals(..., repel)`.
- 셀 25 comp_stack의 gauss 머리(n_exact 3 · inj)는 `--comp_w 0.0`이라 무게 0 → 이 카드 밖.
- 바뀐 행 수: 채점 런 로그는 안 보이고, test 미리보기는 3행(묶음 0) → **test 미리보기 추정 = 0행(잴 수 없음)**. 그래서 train 대리(아래 1장)에서 셉니다.
- **R75 문턱(결과 전)**: 아래 F0 · F1 중 하나라도 V1(inj 끔) 대 기준의 최종 argmax 바뀐 행 ≥ 20(묶음 행 2,250개 = 450 × 5번 합침)이면 R2c-02 빌드로 갑니다. 둘 다 < 20이면 카드를 짓지 않고 끝냅니다.

## 1. R2c-01 묶음 구조 재현기 (서버 CPU, `nice -n 10`, 2스레드)
- **한계(먼저 적음)**: A의 진짜 gauss 특징(L24 32,768차원 train 특징)은 서버에 없습니다(H11 · H18 · H20 모두 prm만 남기고 특징을 지움). 그래서 **gauss.py(셀 13 원문 그대로)를 B0 OOF 로짓 공간(q14v5 · q8v5 각 18차원)에 맞춘 대역 머리**로 잽니다. 단사 마스크 · repel은 특징 공간과 무관한 결합 단계이므로 그 효과의 부호를 보는 데는 쓸 수 있다고 봅니다(추정). 크기는 진짜 머리와 다를 수 있습니다.
- 바탕: `analysis_v20/H20_sibclm/judge_h20.py` `load_base`(B0 A 근사 OOF L_A = q14v5 · q8v5 · ll8v5 log-softmax 평균, B0 5 fold).
- 대역 머리: fold k마다 fold ≠ k 행의 OOF 로짓(q14v5, q8v5 따로)과 진짜 prompt 묶음으로 `gauss.fit`(셀 24 `_gcfg` 그대로: wpca d=128(→18), lw, lam_floor 1e-4), T1 = Tg = 3.0. fold k 흉내 묶음을 `gauss.scores`로 점수.
- 쌓기(결과 전 고정, H16 W_G 약속과 같은 꼴): S = L_A + W14 · G14 + W8 · G8, **W14 = 0.70 / 3.0 / 3 = 0.078, W8 = 0.44 / 2.0 / 3 = 0.073**. 민감도로 ×0.5 · ×2도 적음(판정은 ×1).
- 틀 두 개(prompt마다 m행을 비복원으로 뽑음, 5번 seed 200 ~ 204, 합침 bootstrap = `measure_h9.paired`, 묶음 = pid × 10 + r):
  - **F0 흉내 없음(지금 대리, H9 e2_real 그대로)**: m = 3, TF-IDF `capped_agglo`(thr 0.15, cap 18)로 묶음 되찾기. 묶음 안 라벨은 거의 안 겹침(train prompt = 18모델 한 번씩).
  - **F1 test 흉내(주)**: F0과 같이 뽑고 되찾은 뒤, prompt의 50 %를 무작위 짝으로 묶어 **짝의 두 prompt 행이 든 묶음을 하나로 합침**(cap 18). → '다른 prompt 글이 섞이고 같은 모델이 한 묶음에 둘' 꼴. 민감도: F1b(m = 2, 모든 prompt 짝, 크기 4 → exact 길), F1c(m = 3, 모든 prompt 짝).
  - 묶음 점수 prm: 묶음 행 다수의 fold.
- 재는 판(기준 = A 설정 n_exact 5 · inj · repel):
  - **E2**(H14 패치 꼴): 기준 S argmax가 묶음 안에서 겹치는 묶음만 Hungarian(최대 합).
  - **V1 inj 끔**(n_exact 5 · repel 그대로) ← R2c-02 빌드 판
  - V2 inj · repel 둘 다 끔
  - V3 n_exact 0(모든 묶음 EM · repel)
- **교정 관문(결과 전)**: F1의 E2 Δ ≤ −2 SD **그리고** F0의 E2 Δ > 0. 둘 다 맞아야 재현기를 씀. 관문 FAIL이면 '대리로는 묶음 레버를 못 잼'으로 적고 R2c-02(LB만)로 넘어감.
  - 이 관문은 F1을 라벨 겹침이 생기게 지었으므로 E2 부호는 거의 정해져 있습니다. 관문이 알려 주는 것은 '흉내 틀이 LB −0.020 방향을 낸다'까지이고, 겹침 비율이 test와 같다는 증거는 아닙니다.
- **후보 문턱(결과 전, 카드 R2c-01 그대로)**: V가 F1 Δ ≥ +2 SD **그리고** F0 Δ ≥ −1 SD → '재현기가 묶음 단사 끄기를 지지'. F1 Δ ≤ 0이면 '재현기는 지지 안 함'. 그 사이는 '중립'. 판정은 S1, R2c-02 빌드는 재현기 결과와 무관하게 R75 문턱만 보고 함(LB가 답).
- 예산: CPU 10 ~ 20분(추정; exact 크기 5 표 18⁵ = 1.9M).

## 2. R2c-02 Av734noinj 빌드
- **바꾸는 요소 하나**: 셀 24 `run_l24`의 `prm['T1'] = prm['Tg'] = 3.0` 줄 끝에 `; prm['cfg'] = dict(prm['cfg'], inj=False)`를 붙임. → test 채점 때만 n_exact 5 결합 주변확률에서 단사 마스크를 뺌(n_exact · repel · 무게 · fit은 그대로).
  - `_gcfg`(fit 입력 · TRPRE 열쇠)는 그대로 두므로 H15의 미리 센 train 패스가 그대로 쓰임(열쇠 = gcfg · gauss.py sha · l24 소스 sha, 셋 다 안 바뀜). fit은 inj를 안 씀(gauss.fit은 red · d · shrink · lam_floor · sp_scale만 읽음).
- 슬러그 `blkbeansoymilk/ntl-v21-h50-av734noinj`(새, 비공개, T4), 입력 = Av734tp 메타 그대로.
- **CPU 점검(make_h50.py, PASS 아니면 요청서 안 냄)**: (a) Av734tp(H15 빌드)와 셀 24 한 줄만 다름, 나머지 셀 · metadata 같음, (b) 패치한 infer.py compile, (c) H11 데이터셋 prm_q8v5(실제 prm) + manifest cfg로 만든 prm에 패치 줄을 걸면 cfg inj False, 크기 2 ~ 5 묶음 점수가 `cfg={'inj': False}`와 같고 inj True와 다름, 크기 1 · 6+ 점수는 같음, (d) gpre_key 입력(gcfg) 같음, (e) expq.validate 0.
- FAST_COMMIT 요청서: `req/av734noinj.json`(expq kaggle_kernel, T4×2, timeout 1.0h, done_marker pool assert 줄). push는 S1(T4×2 자리 날 때).
- 제출 요청서: `req/submit_av734noinj.json`(s1_decision, 커널 v1).
- **R74 예외**: 기대 Δ가 잡음(0.003) 안일 수 있으나 'test 묶음 구조 신호처럼 LB만 답할 수 있는 것'(R74 예외)에 해당 → 단독 탐침 가능. H14(E2, 단사 더 걸기) −0.020의 반대 방향 두 번째 점입니다.
- **LB 문턱(결과 전, 고치지 않음)**: **≥ 0.736 채택** · **0.735(> 0.734) → v22 후보** · **0.733 ~ 0.734 '묶음 단사는 중립'** · **≤ 0.732 닫음('A의 단사는 이득')**. 어느 쪽이든 R2c-01 재현기의 두 번째 교정점으로 적음.
- 다른 판(B안): V2/V3가 재현기에서 V1보다 뚜렷이 나으면(F1 Δ 차 ≥ 2 SD) 같은 한 줄 꼴로 B 빌드를 함께 지음(아니면 짓지 않음).

## 3. R73 grep
- `inj` · `n_exact`를 바꾼 카드: hypotheses_v20 · v21 · EXPERIMENTS 0건(R2 3회차 겹침 확인, 기준 e0cad4d). H7 K6 · H9 · H27은 '이미 A가 함'으로 적었을 뿐 끈 판 없음. E2 계열(단사 더 걸기)은 H14 LB 0.714로 닫힘(367480b 직전 줄).

## 4. 시간
- 서버 CPU 약 0.5h(재현기 + 빌드 점검), GPU 0, 제출 0.

## 5. 덧붙임 (09:5x, S1 지시 msg_e473974b4b6c, 재현기 결과를 보기 전에 커밋)
- S1: `out/orchestration/research/R1_kaggle_public_20261213-1035.md` **R1c-01이 같은 카드**. 바꿀 자리 둘(inj · repel)과 근거를 함께 넣음. 토론 근거: [767025](https://www.kaggle.com/competitions/name-that-llm/discussion/767025)(Hungarian CV +0.107 → LB 0) · [755733](https://www.kaggle.com/competitions/name-that-llm/discussion/755733)("test passages per model is not equal") · [758516](https://www.kaggle.com/competitions/name-that-llm/discussion/758516)(같은 모델이 한 test 프롬프트에 두 번? 주최 답 없음) · [766920](https://www.kaggle.com/competitions/name-that-llm/discussion/766920)(묶음 평균 약 3글) + H14 LB 0.714.
- **주 빌드를 V1 → V2로 바꿈(S1 지시)**: Av734noinj = Av734tp + 셀 24 `prm['cfg'] = dict(prm['cfg'], inj=False, repel=False)`(채점 때만, `_gcfg` · TRPRE 열쇠 그대로) + 셀 25 `GAUSS_SETTING`의 `inj=True, ... repel=True` → `inj=False, ... repel=False`. 셀 25는 `--comp_w 0.0`이라 무게 0(R75: 결정 바뀜 0행)이지만 S1 지시대로 같은 가정을 함께 끔. 그 밖의 바이트는 같음. V1(inj만)은 빌드하지 않음(재현기 표에는 남김).
- R75 문턱은 V2에도 같게 걸음(F0 · F1 중 하나 ≥ 20행).
- **R1c-01 틀을 재현기에 더함(결과 전 문턱, R1 카드 그대로)**:
  - (a) A_full: train 2,699행 전체를 TF-IDF capped_agglo(thr 0.15)로 되찾은 묶음. train은 묶음당 18모델 한 번씩이라 끔 − 켬 Δ < 0이 정상. **Δ(V2) ≤ −0.010이면 '가정의 몫이 큼'**으로 적음(참고, 멈춤 조건 아님).
  - (b) Qq: 진짜 묶음(되찾기 없음), 묶음 크기 1 ~ 4 균등. 첫 행은 prompt p에서; 다음 행은 확률 q로 **이미 든 모델 하나를 같은 fold의 다른 prompt에서** 가져오고(같은 모델 중복), 아니면 p의 새 모델 행. q ∈ {0, 0.2, 0.4}, 묶음 수 = prompt 수 × 1, 5번.
  - **R1c-01 문턱**: Q0.4에서 V2 Δ ≥ +2 SD **그리고** Q0에서 V2 Δ ≥ −0.005 → LB 탐침 지지(R74 예외). 이것과 2장 LB 문턱(≥ 0.736 채택 · 0.735 v22 · 0.733 ~ 0.734 중립 · ≤ 0.732 닫음)은 그대로. R1 카드의 LB 문턱(0.733 ~ 0.735 묶음)과는 0.735 한 칸만 다르며, 2장(S1 T1 지시 'v22')을 따름.
- R1c-02(같은 묶음 거의 같은 글 같은 라벨로 끌기)는 Av734noinj LB ≥ +0.002(≥ 0.736)일 때만 다음 판(S1).
