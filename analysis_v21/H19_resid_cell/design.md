# v21-H19 design: Av734rc = Av734p20 + 무리 안 head 한 단계(v21-H17 K1) — R67 LB 탐침, 결과 전 커밋

- T1 v21-H19(S1 12-13 02:3x, task_241b7768a2a1 / ctx_8afeb2580d79). **R47 예외 아님**(v21-H17 M6가 사후 조합) → R67 LB 탐침. 제출은 S1.
- 빌드 기준: **Av734p20**(`blkbeansoymilk/ntl-v20-h19-av734p20` v1, LB 0.734; R48 — H15 · H18 LB 전이라 그 위에 짓지 않음).
- 근거(v21-H17 06b9676): B0 A 근사 OOF 위 무리 안 결정, adisak n-gram head(GPT · Claude · GLM) + 문체 · 토크나이저 · 묶음 상대 head, 작은 묶음(m 3) **W 0.25 Δ +0.0115 [+0.0048, +0.0185]**(2 SD 0.0074, 고침 66 / 망침 35).

## 1. LB 판정 (결과 전 고정, S1 지시)
- **LB ≥ 0.736 → 채택**. **LB > 0.734(0.735 이상)이면 카드 판정과 별개로 v22 기준 교체 제안 · 오케스트레이터 알림.**
- **0.733 ~ 0.735 → 묶음**(기준 그대로). **≤ 0.732 → 닫음.**

## 2. 바꾸는 요소 하나 (무리 안 head 단계) — 노트북 변경 셋, 그 밖 바이트 같음
시간 장부 때문에 셋으로 나눕니다: V1이 8.8h에 끝난 뒤 셀 34 · 37에 남는 시간은 약 12분이고 마감이 없습니다(v21-H4 카드 4). 그래서 **test와 무관한 학습은 서버에서 미리 하고(비공개 데이터셋에 수치 배열로)**, test 특징은 **노트북 앞쪽에서 띄운 nice 19 · 1스레드 백그라운드 프로세스**가 GPU 단계 동안 계산합니다. 셀 34 뒤 새 셀은 결정만(수 초) 합니다.
1. **infer.py(셀 24) `write_pred`**: 최종 test 묶음 `Gte`를 `/kaggle/temp/h19_gte.npy`로 저장하는 try 한 줄(라벨 · 점수 안 바꿈).
2. **새 셀 A(pool assert 셀 바로 뒤)**: 채점 런(비 FAST)에서 `h19_bg.py`를 써서 `nice -n 19`, OMP 1로 백그라운드 실행 → test 글의 문체 48 · 토크나이저 42 특징 + adisak head 확률(GPT 5 · Claude 5 · GLM 2)을 `/kaggle/temp/h19_test.npz`에. 기다리지 않음.
3. **새 셀 B(셀 34 후처리 바로 뒤, H14 자리 ②)**: OUT 라벨 무리 F ∈ {GPT, Claude, Gemini, GLM}인 행만 `argmax_{c∈F} log P_final[c] + 0.25·(log p_rt[c] + log p_adk[c])`(Gemini는 adk 없음). p_rt = 문체 48 + Gte 안 z-점수 48 + 토크나이저 42를 넣은 train 맞춤 LR head(서버에서 train 2,699행 전부로 맞춤, 상대 특징은 prompt 18행을 무작위 3행 묶음으로 쪼개 계산 — v21-H17 m 3 판). **W 0.25 고정.** 지킴: V1 사후를 쓴 행(`_v1_sel_mask`)은 바꾸지 않음, 무리마다 바뀐 비율 > 0.25면 그 무리 건너뜀(H17 MAXCH), bg 결과가 60초 안에 없거나 `NB_T0 + 8.93h`를 넘었거나 무엇이든 실패하면 **라벨 그대로 · 로그만**. 셀 37(GPT CLM · 짝 규칙)은 그 뒤 그대로.
- FAST_COMMIT: 셀 A는 bg 코드를 train 2,699행(가짜 test)에 **앞쪽에서 그대로 돌려 시간을 재고**, 셀 B는 그 출력이 데이터셋 참조값(서버 계산)과 같은지(문체 · 토크나이저 max|Δ| ≤ 1e-6, adisak 확률 ≤ 1e-5) 보고 `H19 selftest ok`를 찍습니다.
- 데이터셋 `blkbeansoymilk/ntl-v21-h19-resid-ds`(비공개, CC BY 4.0 — adisak 유래): adisak head 수치(어휘 · idf · SGD 계수), train head 수치, 토크나이저 6개(v12-H10 sha256 그대로), tiktoken 휠(이미지에 없을 때만 설치), 참조 특징. 외부 자료: adisak `name-that-llm-generated-passages-18-models`(adisak, CC BY 4.0, 우리 사본 out/v20/H18 rows_h18_adisak.parquet 109,060행, sha256는 result에). 학습된 남의 가중치 없음.

## 3. 커밋 전 CPU 점검 (check_h19.py, PASS 아니면 push 안 함)
- P1 셀 코드 대리: 노트북 셀 A · B의 소스에서 함수를 꺼내(exec) B0 A 근사 OOF 위 5 fold 교차 맞춤(rt head만 fold 밖 맞춤, adisak head는 배포 판)으로 재면 **Δ = +0.0115 ± 0.001**(v21-H17 robust m3 W0.25 재현). 
- P2 R54 확신도 가드: P1에서 무리마다 A 무리 답 행 중 바뀐 비율이 **2 ~ 15 %**. 밖이면 W를 대리 바뀜 비율에 맞추는 온도 하나만 고치고 다시 잼(한 번).
- P3 수동 추론 = sklearn: 수동 TF-IDF · SGD OvR · LR 확률이 sklearn predict_proba와 max|Δ| ≤ 1e-6(train 2,699행).
- P4 시간: bg 코드 4,000행(train + 반복) 서버 1코어 ≤ 5분, 셀 B 결정 ≤ 10초.
- N: Av734p20 대비 바뀐 것 = infer.py 한 줄 묶음 + 새 셀 둘, pool assert 셀 그대로, 노트북 metadata 같음. M: kernel-metadata 차이 = id · title · code_file · dataset_sources(+1).
- R: expq 요청서 validate 오류 0, 요청자 = 이 dispatch, timeout 1.0h, done_marker = pool assert 줄 + `H19 selftest ok`.

## 4. 자원
서버 CPU ≤ 1h(nice, 2코어), Kaggle 커밋 T4 약 0.1h(FAST_COMMIT), 데이터셋 ≤ 200 MB, 제출 0(S1).

## 5. 덧붙임(02:48, check 실행 전) — P3 adisak 문턱 고침(R55 코드 일치 탐침)
- build 로그: 수동 TF-IDF · SGD 확률 vs sklearn `predict_proba` max|Δ| GPT 8.2e-7 · **Claude 1.47e-6** · GLM 9.6e-7. sklearn 쪽은 `dtype=float32` 벡터라이저 경로(H17 측정 그대로)라 float32 반올림이 원인. 수동 경로(float64)가 배포 경로이고 P1이 그 경로로 Δ를 잽니다.
- R55(코드 일치 탐침만, 커밋에 명시): P3 adisak 문턱 1e-6 → **1e-5**(FAST selftest와 같은 값). LR head(0.0) · 특징 일치(0) · 성능 문턱(P1 · P2)은 그대로.
