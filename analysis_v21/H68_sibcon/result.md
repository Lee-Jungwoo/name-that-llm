# v21-H68 result: DeBERTa-v3-large Claude 5-way 판독기 형제 대조 학습 → Cq 위 **기각**

판정 제안: **기각, 갈래 닫음** — 주 입력 HB(정직 5-fold OOF) Cq 위 **Δ −0.0011 [−0.0030, +0.0004]**(2SD 0.0017, 문턱 0.0060), 고침 1 / 망침 4, 바뀐 행 7, nested w 다섯 fold 모두 최소 0.25. 머리 Claude 5-way BA **0.6126** vs Cq 무리 안 **0.8103**; Cq가 무리 안에서 틀린 Claude 142행 중 머리가 맞힌 몫 0.218(보완성 거의 없음). 참고 HA(H46 글만, train 글 0) Δ −0.0007 [−0.0022, +0.0007], 머리 BA 0.5619 → 기각.
- design `c2c6a2c`(결과 전 문턱) · 고침 `80e8212`(R55 토크나이저) · `0aac22e`(PC smoke, A 시간 맞춤 40분, 결과 전). 판정 `logs/judge_h68.log`, 숫자 `out/v21/H68/judge/judge_h68.json`.
- 판정 입력(원문): `판정 입력: v21-H68 K1 (Cq 바탕, DeBERTa 형제 대조 Claude 5-way 머리 HB) Δ -0.0011 [-0.0030, +0.0004] (2SD 0.0017, 문턱 0.0060, 고침 1 망침 4, f 0.0019, 바뀐 행 7, w [0.25, 0.25, 0.25, 0.25, 0.25]) | 머리 Claude BA 0.6126 vs Cq 무리 안 0.8103 (Cq 틀린 142행 중 머리 맞힘 0.2183) | 기각 | 참고 HA Δ -0.0007 [-0.0022, +0.0007] 머리 BA 0.5619 기각`

## 실행 (PC 3060)
- 첫 띄움 17:17 → 17:18 FAIL(transformers 5.24 `AutoTokenizer`가 deberta spm → fast 변환에 tiktoken 요구; 로그 PC `run_fail1718.log` · 서버 사본). 서버 dry-run이 tokenizer.json 있는 판이라 못 잡음(R80 빈틈: dry-run은 PC 모델 폴더와 같은 파일 꼴로). 고침 80e8212(H22 Tok) → PC smoke 17:19 EXIT 0 → 다시 띄움.
- 본 런 17:21 ~ 18:19 **57분**(GPU 대기 1분), 최대 GPU 메모리 3.2 GB, df 70 % → 70 %. A 2.494 s/step, 950 / 950 step(잘림 없음, 3 epoch).
- 중간 점검 A(H46 dev BA / train Claude 749행 0-shot BA): 25 % 0.474 / 0.459 · 50 % 0.528 / 0.515 · 75 % 0.548 / 0.550 · 100 % 0.560 / **0.562**. 마지막 1/4 오름 +0.012(< 미결 기준 0.02, 계획 step 100 % 끝냄) → 미결 아님.
- B(fold별 train Claude 약 600행 4 epoch, epoch마다 fold Claude BA): fold 0 0.547 → 0.633 → 0.660 → **0.640** · fold 1 0.597 → 0.543 → 0.637 → **0.643** · fold 2 0.587 → 0.567 → 0.587 → **0.580** · fold 3 0.573 → 0.560 → 0.560 → **0.560** · fold 4 0.647 → 0.547 → 0.640 → **0.640**. HB 2,699행 모두 채움.

## 읽기 (추정)
- 형제 손실은 H46 안에서 Claude 다섯 문체를 배움(dev 0.56, chance 0.20)과 대회 글로도 옮겨 감(0-shot 0.56), train Claude 600행 미세 조정으로 0.61. 그러나 Cq(무리 안 0.81)보다 한참 낮고, Cq가 틀린 행에서 머리 정답률 0.22 ≈ 나머지 넷 중 무작위 수준 → 더할 몫이 없음. H22(DeBERTa CE 0.521) · R2-03(SupCon k-NN 0.455)보다는 높지만 같은 결론: **작은 인코더 판독기로 Claude 무리 안 몫을 고치는 갈래는 닫음**. H46 글 쓰임(n-gram H46 · ATLAS R2C-03 · 인코더 H68) 셋 모두 Cq · K1 셀 위 0 이하.
- K2(무리 밖 이진)는 K1 A 무리 안 BA 0.562 < 0.60 조건으로 **안 지음**(design 규칙).

## 자원 · 삭제
- PC GPU 57분 + smoke 1분 + 첫 FAIL 1분(승인 1.5h 안). 서버 CPU: 판정 약 3분, selftest 약 2분, dry-run 몇 분. 받기: deberta-v3-xsmall 0.24 GB(dry-run 뒤 지움). Kaggle 0, 제출 0.
- 체크포인트 · 캐시 없음(가중치는 RAM만). 삭제함: 서버 `out/v21/H68/pc_in/`(h46_claude.parquet 사본 · folds.csv, 5.0 MB — H46 원본 · git `folds_h68.csv`와 같음), scratchpad dry-run(xsmall 233 MB · 작은 판 75 MB · 산출 0.7 MB), PC `/home/linux/jw/h68smoke`(smoke 산출, 수 KB). 남김: `out/v21/H68/pc/`(h68_scores.npz 0.17 MB · curve · meta · 로그) · `out/v21/H68/judge/`.
