**카드 닫음(1단계 관문, 결과 전 규칙): 미리 계산 가능한 단계 합 T_pre = 651 s = 0.181h < 0.25h → 빌드 · Kaggle 리허설 안 함.** 이 몫을 다 빼도 우리 노드 @S10 6.70h에서 Kimi 문은 **닫힘**(남음 2,242 + 651 = 2,893 s < 3,000, 107 s 모자람). 문이 열리려면 S10 ≤ 6.66h여야 합니다(H84: 6.48h).

# v21-H87 result: Avkir 시간 가드 판 — 1단계 관문에서 닫음

- 2026-12-14 04:3x ~ 04:5x KST. T1 v21-H87(task_bebd2c75733e, dispatch ctx_43c31b1d78ab).
- 커밋: design **`da0d4dc`**(결과 전, 관문 규칙 · 셈 범위).
- 쓴 것: 서버 CPU 약 2분(읽기 + `ledger_h87.py` 1초). Kaggle GPU 0, 제출 0.

## 1. 미리 계산 가능한 단계(`ledger_h87.py` → `logs/ledger_h87.log` · `logs/ledger_h87.json`)

| 단계 | 초 | 셈 | 근거 |
|---|---|---|---|
| S10 gauss train 패스 q14v5(featurize 456.8 + fit 10.6) | 467.4 | ✔ | v21-H11 K2 `results/h11_verdict.json` |
| S10 gauss train 패스 q8v5(featurize 124.1 + fit 10.4) | 134.5 | ✔ | 같음 |
| V1 PB-115 맞춤(train 2,699행, v1_stage 안) | 46.2 | ✔ | H84 `report.json` v1.fit_s |
| 형제 잔차 · 활자 셀 64 전체(상한) | 2.9 | ✔ | H84 sibling_s |
| **합 T_pre** | **651.0 = 0.181h** | | 관문 0.25h(900 s) → **닫음** |
| (셈 안 함) 셀 15 llama /tmp 복사 · prefit 조각 잇기 · 풀기 · deberta 복사 | 317.8 | ✘ | H84 kernel.log 16.5 → 334.2 s. 실행마다의 I/O라 design 1장대로 셈 밖 |

- **Avkir 길 = A 길 확인(코드)**: Avkir infer.py `l24_predict`는 train을 **마지막 어댑터 하나로만** featurize하고(`ai == len(adapters) - 1`), gauss 판독기는 q14v5(keep 27 · bs 8 · max_len 384) · q8v5(bs 16 · dp)로 A(H11 K1) spec 줄과 같습니다. 그래서 H11 K2의 train 패스 실측(같은 train 2,699행, T4×2)을 그대로 씁니다. gauss.fit 인자만 다릅니다(Avkir `mix_from 10`, A `inj=True`). fit은 약 10 s라 합에 영향이 없습니다.
- H11 K2 wall 차(live 891.0 − pre 256.8 = 634.2 s)를 train 패스 대신 넣어도 T_pre = 683 s = 0.190h < 0.25h입니다. Kimi 남음 2,925 s < 3,000입니다.
- S10의 나머지(판독기 6개 test 패스 · qwen groups · prefit 투표 · GSQ 27B · native q8)는 모두 test 행을 읽습니다. 미리 계산할 수 없습니다.
- V1 · Kimi 셀 앞의 다른 단계(V1 INT4 · Flash 읽기)도 test 행 읽기입니다.

## 2. Kimi 문 여유(H84 장부 @S10 6.70h 위에 얹음, 추정)
- 남음 2,242 s(H84) + T_pre 651 s = 2,893 s < 문 3,000 s(probe) → **닫힘(107 s 모자람)**. full 문 4,000 s에는 한참 모자랍니다.
- V1은 184k 토큰 상한에 걸려 1,350행에서 멈춥니다(시간 상한이 아님, H84). 그래서 S10에서 줄인 시간은 그대로 Kimi 시점으로 옮겨진다고 봤습니다.
- 문이 열리는 S10 상한은 6.48 + 0.181 = **6.66h**입니다. 우리 S10 추정 6.70h(재지 않은 값)와 0.04h 차이라서, 지었더라도 Kimi가 도는지는 S10 오차 안이었습니다.
- 상한 줄(design 셈 밖): 셀 15 I/O 317.8 s를 **전부** 없앨 수 있다고 쳐야 968.8 s = 0.269h가 됩니다. 이때 남음은 3,211 s ≥ 3,000(probe만)입니다.
  - 그러나 llama 16 GB /tmp 복사를 빼면 적재가 /kaggle/input 읽기로 옮겨갈 뿐입니다. 그래서 다 없어지지 않습니다(추정).
  - prefit 잇기 · 풀기 몫은 따로 재지 않았습니다.
  - R94('미리 계산한 산출 + 그 셀 건너뜀') 꼴도 아닙니다. 이 카드로 셈하지 않습니다.

## 3. 결정 나무 줄(R92) — 시간 가드 판 없음 기준
| Avkir LB(59807275) | 줄 |
|---|---|
| **≥ 0.736** | H84 표 그대로: 두 번째 읽기 1칸 → 평균 ≥ 0.735면 v22. 'Avkir + Kimi 문 열림' 칸은 **짓지 않음**(우리 노드에서 미리 계산만으로 문이 안 열림). 다음 칸 후보는 Avkir 위 q38r(reflection 3.2 관문) |
| **0.734 ~ 0.735** | q38b2 먼저(reflection 3.1). 3.3 시간 가드 판은 **없음** → Avkir 줄 대기만 |
| **≤ 0.733** | 우리 커밋 · 메타데이터 차 확인(CPU, reflection 3.1). 3.3 리허설 → 제출 줄은 **없어짐**. reflection 3.1 실패 기준('≤ 0.735 ∧ 3.3 판도 ≤ 0.735 → V27 계열 닫고 A')의 3.3 몫은 '판 없음'으로 채워짐 → V27 계열 닫고 A |

## 판정 입력
판정 입력: v21-H87 1단계 관문 닫힘 | T_pre 651 s = 0.181h < 0.25h(gauss train 패스 q14v5 467.4 + q8v5 134.5, H11 K2 실측 · Avkir spec = A 확인; V1 PB-115 맞춤 46.2; 형제 ≤ 2.9) | Kimi @S10 6.70h 남음 2,893 s < 3,000(107 s 모자람), 열림 S10 ≤ 6.66h | 셀 15 I/O 317.8 s 셈 밖(넣어도 상한 0.269h, R94 꼴 아님) | 빌드 · Kaggle 0 · 제출 0 | design da0d4dc

## 삭제함
- 없음. 체크포인트 · 캐시 · 커널 출력을 만들지 않았습니다(scratchpad의 infer.py · gauss.py 추출 사본 2개, 약 40 KB는 세션 임시).
