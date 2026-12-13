# v21-H79 tbnoof — tbn12321(공개 LB 0.737) 공개 stack OOF를 우리 Bn과 섞기 (R1e-07, 사용자 결정 판단 자료)

- 가설 한 줄: tbn12321 최종 stack OOF는 우리 Bn과 오답이 달라, nested w로 섞으면 ΔBA ≥ +0.010이고 Bn 오답 행의 절반 가까이를 맞힌다.
- 바꾸는 요소 하나: Bn(바탕, v21-H75 `cq_base.load()['Bn']`, BA 0.7109 줄)에 tbn `lp`를 더하는 무게 w(fold 밖 4 fold에서 고름).
- 외부 가중치: 없음(가중치 아님). 외부 자료 = OOF 로그확률 하나:
  `tbn12321/ntl-stack-oof` · 올린 이 tbn12321(README 표기 Sim seunghyeon) · CC0-1.0 · 파일 갱신 2026-12-11 14:16 UTC ·
  `stack_oof.npz` sha256 518af23ded315fccea98a5c2ffd8825c8eaa28a0e2ebcae3029fbaaafe5e4947(110 KB) · README sha256 28534371…94bd.
  받은 곳 `out/v21/H79/dl/`(git 밖). 12-09 사용자 '외부 자료 다 써' 범위.
- 데이터·예산: 서버 CPU 1코어 < 5분(직접 실행), GPU 0, 제출 0, 외부 연락 0.
- 기준(R18): 판정 시점 v21 = Av734p20(LB 0.734). CPU 대리 바탕은 오케스트레이터 지정 **Bn**(주), 참고 Cq(= Bn + q38r4 낮은 확신 25 %, BA 0.7302).

## 점검 (결과 전)
1. 행 맞춤: `ids` == train.csv `id`(순서까지), `labels` == `sorted(train.model.unique())`(문자열로 비교), 우리 LABELS(gpt-5.5 먼저) 순서로 열 바꿈(label-order 메모). `y`를 문자열로 바꿔 train.model과 100 % 같아야 함.
2. fold 정직성: 그쪽 `folds`가 prompt_id 묶음인지(prompt가 둘 이상 fold에 걸친 수 = 0), 우리 B0 fold와 같은 분할인지(교차표).
3. 행 단위 정직성(누수): README가 스스로 "stack combiner만 OOF, 판독기 멤버는 pool + host-train 마무리(자기 fold)로 학습, OOF 낙관"이라 적음. 그래서
   (a) H62 누수 표시: 단독 BA > 0.76이면 `leak=True`,
   (b) H62 G3 ρ(같은 prompt 묶음 신호, 행 단위 정직 판독기 ≥ 0.5; 우리 Bn · q38r4 자기 점검과 견줌),
   (c) fold별 단독 BA 흩어짐.
   정직성 판정: (prompt 걸침 0) ∧ (leak=False) → "정직"; 하나라도 어긋나면 "낙관(누수 가능)" — 그 경우 Δ는 상한으로만 읽는다.

## 판정 문턱 (오케스트레이터 지정, 결과 전)
- **PASS(합치기 이득 있음 추정)**: Bn 위 nested w(격자 0 ~ 3 / 0.05, 우리 B0 fold, H62 `nested` 그대로) ΔBA ≥ **+0.010** ∧ **Bn 오답 행에서 tbn 정확도 ≥ 0.30**.
  - 카드 원문은 "그쪽이 틀린 562행"(= 2,699 × (1 − 0.7914))이고 T1 블록은 "Bn 오답 행(약 562행)"이라 둘이 다름. **주 문턱은 T1 블록대로 'Bn 오답 행에서 tbn 정확도'**로 하고, 반대 방향('tbn 오답 행에서 Bn 정확도')도 표에 같이 적는다.
- 정직성이 "낙관"이면 PASS라도 result 첫 줄에 "상한"으로 적고, 합치기 이득 추정은 그만큼 낮춘다(사용자 판단 자료).
- FAIL: 둘 중 하나라도 못 넘음.
- 표(판정 밖): 단독 BA(우리 fold · 그쪽 fold), 오답 2×2 겹침(둘 다 틀림 · Bn만 · tbn만 · 둘 다 맞음), 오답 φ, argmax 일치율, 고침 · 망침, 95 % 구간(prompt 묶음 bootstrap, `J.paired`), 참고 Cq 위 같은 Δ, 반대 방향(tbn 바탕 + Bn)도.
- 판정은 S1, 연락 · 팀 합치기는 사용자 결정.

## 시간
CPU 약 3분(B 재현 nested 포함). 산출물 `analysis_v21/H79_tbnoof/{measure_h79.py, measure_h79.json, logs/measure_h79.log, result.md}`.
