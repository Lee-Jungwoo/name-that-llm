# v21-H38 result: V1 GLM 읽기 캡 160 → 384 — **P0a ② FAIL**(115열 대리 Δ +0.0022 < 2SD 0.0039), P0b · 빌드 안 함, 카드 닫음 제안

- T1 task_9a01291249ff, dispatch ctx_5e71940ad8b9. design `244e218`(결과 전), 덧붙임 1 `dcbb3ce`(① 뒤 · ② 전), 덧붙임 2 `4f35e04`, 덧붙임 3 `aab78ca` · 고침(② 전), p0a.py `815067a`(② 전).
- 비교 기준: v21 = Av734p20(LB 0.734). 근거 카드: v21-H29 K5(72열 대리 +0.0067 PASS).
- 자원: 서버 CPU 약 20분(`nice -n 10`, 2 프로세스 × 1 스레드: 팔 넷 × 5 fold 약 12분 + ① · 진단 · 판정 · plan_cover 각 1 ~ 2분). GPU 0, 제출 0, 받기 0 B. P0b 커널은 빌드만 했고 보내지 않았습니다(`kernel_p0b/`, `req/p0b.json`).

## 1. P0a ① 형식 · prefix 일치 — 쓴 문턱 그대로 FAIL, 원인은 A 안의 어긋남 (`logs/p0a_check.json`, `logs/diag_lumibee_cap.json`)
- teddy 160캡 115열 vs A가 맞추는 lumibee PB-115 train 특징: 49 / 115열이 상관 < 0.98입니다(최소 `p:dlp_tail32` 0.656).
- 진단 결과는 다음과 같습니다.
  - lumibee 54 단일 열 = teddy 160캡(최대 |차| 5.5e-6). teddy `features_160.csv` 48열도 상관 1.000입니다.
  - lumibee **61 paired 열 = teddy 384캡(글 전체)**: 61열 모두 상관 ≥ 0.999입니다. 160캡과는 중앙값 0.971, 256캡과는 중앙값 0.999 · 5열 < 0.98입니다.
- **A 안의 train/test 어긋남(S1 요청 단락)**: Av734p20(V46)의 V1 PB-115 머리는 54 단일 열을 160캡으로, 61 paired 열을 **글 전체 길이**로 만든 train 특징으로 맞춥니다. 그런데 test는 `--max-text-tokens 160`으로 읽고, 61열도 160캡 흔적에서 `extract_paired_score_features`로 만듭니다. 그래서 `tail32` · `first/second` · 분위수 열은 train과 test에서 뜻이 다릅니다(긴 글에서 꼬리 32토큰이 글 끝이냐 160번째 토큰 앞이냐). prefix · user_template · 바이너리 · 조각은 글자와 sha까지 같습니다. **2절 대리로 보면 이 어긋남의 비용은 약 0입니다**: lum160(A 지금 꼴) BA 0.6879 ≥ t160(train · test 모두 160) 0.6861. 즉 고쳐도 얻을 것이 없습니다. 이 어긋남은 공개 lumibee 데이터셋에서 온 것이고, 같은 데이터셋을 쓰는 공개 판도 모두 같습니다(추정).
- 결정: S1에 기본값 "②로 계속"을 보냈고(msg_62b221be6786), S1이 받았습니다(msg_8851e619200d).

## 2. P0a ② 115열 대리 (`p0a.py judge`, `logs/p0a_judge.json` · `.log`)
- 틀: A 근사 OOF mean3(base BA 0.6402), B0 5 fold, A `fit_and_predict_pb115` 머리(LR C 0.025 55 % + LGBM 셋 45 %), compute_hybrid_delta α 0.55 + ramp, GLM 질량 순서. 덮개는 160 = 0.40, 384 = 같은 토큰 예산 0.349입니다.

| 팔 (맞춤 / 읽기) | 덮개 | BA | vs base | GLM-5.3 · Flash recall |
|---|---|---|---|---|
| t160 (teddy 160 / teddy 160) | 0.40 | 0.6861 | +0.0459 | 0.780 · 0.813 |
| **t384** (teddy 384 / teddy 384) | 0.349 | **0.6883** | +0.0482 | 0.780 · 0.813 |
| lum160 (lumibee / teddy 160) = A 지금 꼴 | 0.40 | 0.6879 | +0.0478 | 0.773 · 0.800 |
| shuf384 (대조, 행 섞음) | 0.349 | 0.6353 | **−0.0048** ✓ | 0.307 · 0.380 |

- **주 t384 − t160 = +0.0022 [−0.0018, +0.0059]**, fix 17 / brk 11, f 0.0104, 2SD 0.0039입니다. Δ < 2SD이고 아래 < 0이므로 **FAIL**입니다(fix > brk × 1.3 = 14.3은 충족, 대조 ≤ 0도 충족).
- 참고(판정 밖):
  - t384 − lum160(A 지금 꼴 대비) = **+0.0004** [−0.0030, +0.0041], 13 / 12.
  - 덮개 0.247(A 실제 계획) 판: t384(0.215) − t160 +0.0011, t384 − lum160 **−0.0000**(13 / 13).
- H29 K5(72열, +0.0067)와 다른 이유(추정): 72열 대리에는 paired 61열이 없었습니다. 115열에서는 길이 정보를 이미 61 paired 열이 담고 있습니다. A가 쓰는 lumibee 판은 맞춤 쪽 61열이 글 전체라 그 정보를 더 잘 씁니다. 그래서 캡 384가 더해 주는 몫이 덮개 감소(0.40 → 0.35)와 거의 상쇄됩니다. K5의 +0.0067은 115열 머리에서는 재현되지 않습니다(R55: 대리 머리가 실제 A 머리와 달랐음).

## 3. 결정 · 제안
- **카드 닫음 제안**: P0a ② FAIL → design대로 P0b · 빌드 · 제출 요청을 하지 않습니다. A 실제 꼴 대비 +0.0004, 덮개 0.247에서 −0.0000이라 LB +0.002 기대(R74 줄)는 근거가 없어졌습니다.
- 덤으로 확인한 것:
  - `plan_cover.py`(V1_COST 상수, stage 식 그대로): 160캡 예정 덮개 0.247 ↔ 같은 창에서 384캡 0.214(비 0.865).
  - P0b 커널(`ntl-v21-h38-p0b`, Flash 160글 × {384, 160}, make 16/16 PASS)은 보내지 않았습니다. H36(INT4 + 512캡)이 캡 시간 비용을 재야 하면 그대로 쓸 수 있습니다.
- H29 K8(대리 base v3) 교훈 보강: GLM 카드를 72열 대리로 재면 부풀려집니다. **V1 관련 대리는 A와 같은 115열 + lumibee 맞춤 팔을 기준으로 둡니다**(H36 판정에도 해당).

## 4. 파일
- `design.md`, `p0a.py`, `diag_lumibee_cap.py`, `plan_cover.py`, `p0b/`(nb_p0b.py · make_p0b.py · probe_run.py, 보내지 않음), `kernel_p0b/`, `req/p0b.json`.
- `logs/p0a_check.json`, `logs/diag_lumibee_cap.json`, `logs/p0a_judge.json` · `.log`, `logs/plan_cover.json`, `logs/arm_a.log` · `arm_b.log`, `logs/make_p0b.log`. 팔 ll(`logs/ll_*.npy`)은 커밋하지 않습니다(재현 가능, 각 0.4 MB).
- 외부 자료: teddybrown414 `glm53-user-prefix-likelihood-ntl-train` v1(CC BY 4.0, 흔적 npz · features csv), lumibee `ntl-prefixb-full-115`(CC0), kirilltym 모듈(Apache 2.0). 모두 H29에서 받은 것을 썼습니다.
