# v21-H49 design: Av734q38at = Av734q38 + ATLAS 8B(GPT · Claude) 늦은 칸 — 결과 전

**R75 줄**: 넣는 ATLAS는 A에 **없는 새 칸**입니다. A에 붙은 ATLAS(`josephadamski91/ntl-atlas-qwen3-8b-v1`, 셀 14 `atlas_infer`)는 무게 0 · 바뀐 행 0(v21-H31 `592bee9`)이고 그대로 둡니다(건드리지 않음). 이번 칸은 siddhantrajhans `atl8_stage1`(pool만 학습, 정직 대리 있음)입니다.

**R73 줄**(grep ATLAS · atl8 · atlas_member):
- v21-H31 `592bee9`: A의 꺼진 ATLAS 8B v1 켜기 **FAIL(시간 · 공개 계보)**, 4B 결투 묶음. 다른 점: 그쪽은 train in-sample(정직 대리 없음) · 보정 파일 없음 · 시간 장부 없음. 이번은 정직 대리 PASS(v21-H48 = H24 `52b1226`: B + q38r4 위 Δ +0.0089 [+0.0023, +0.0152], Claude 고침 17 / 망침 3) + 시간 가드 + 낮은 확신 먼저.
- v21-H34 `b15b84f` R1-01 ATLAS: 설계만(시간 "A 여유 0.275h라 q38r과 자리 다툼 → q38r 뒤 순서"). 이 카드가 그 순서.
- 닫힌 줄 없음(ATLAS siddhantrajhans 칸은 처음 빌드).

**R76 줄**: atl8_stage1 열쇠 ↔ `atlas_member2.py` 적재 assert(288 LoRA 텐서, 18 source, control [18, 1, 4096])는 H24 Colab · PC 런에서 이미 통과(`state loaded: 288 LoRA tensors, 18 sources (fp16)`), 공개 16행 관문 PASS(Colab centered GPT 0.0035 · Claude 0.0026, PC 0.0027 · 0.0022). 이번 빌드는 **원본 `atlas_member2.py`(sha256 `e34e8fcc…13ba`, 고침 없음)**를 2×T4 fp16 그대로 씁니다(H24의 `--quant` · `--head_stream`은 T4 1장용이라 안 씀).

- 2026-12-13 08:5x KST. T1 v21-H49(task task_e4697a0d1b11, dispatch ctx_376c19ce5351). 상위 S1.
- 비교 기준(R18): **v21 = Av734p20**(LB 0.734). 바탕 A안 = v21-H37 `kernel_Av734q38`(빌드 PASS, 제출 커밋 대기), B안 = v21-H15 `kernel_Av734tp`.
- 승인: 서버 CPU 1.5h(`nice -n 10`), GPU 0, 제출 0, 받기 ≤ 1GB. push · 제출 안 함(S1).

## 1. 외부 자료
| slug | 올린 이 | 라이선스 | 판 | 쓰는 것 |
|---|---|---|---|---|
| Kaggle `siddhantrajhans/name-that-llm-pipeline-weights` | Siddhant Rajhans | Apache-2.0 | 파일 12-12 07:40Z | `atl8_stage1.safetensors` 462,749,192 B, sha256 `bfc1d332c72602c685c81e0325d37f5936d7ed8943cc5bf5ba6be9b69e14c37a`(서버에 이미 있음, 받기 0) |
| Kaggle `siddhantrajhans/name-that-llm-pipeline-code` | 같음 | Apache-2.0 | 12-12 07:39Z | `atlas_member2.py` 11,693 B sha256 `e34e8fcc3025e6d053613c67ef2f2ee003c7537c9d99ed5bc12fb3b59b0513ba`(원본 그대로), `atl_ref16_t4.npz`(관문 16행), LICENSE |
| `qwen-lm/qwen-3/Transformers/8b-base/1` | Qwen | Apache-2.0 | A에 이미 붙음(셀 9 `B8`) | 몸통 fp16 — **입력 +0** |

- **입력 수**: 새 비공개 데이터셋 `blkbeansoymilk/ntl-v21-h49-atlas-ds` = H37 q38r-ds 파일 그대로(q38r 6 + reader · split + TRPRE 3 + bundle_config + SOURCES) + ATLAS 파일(atl8_stage1 · atlas_member2.py · atl_ref16_t4.npz · 융합 json · LICENSE). A안은 q38r-ds를 이것으로 **바꿔 끼워 49**, B안은 trpre-ds를 바꿔 끼워 **49**(Av734tp 49). 50 한도(추정)에 안 닿음.

## 2. 새 셀(ATLAS, `if not FAST_COMMIT:`) — 자리: A안 q38r 셀(29) 뒤 · V1 셀 앞, B안 셀 28(OUT 점검) 뒤 · V1 셀 앞
1. `FINAL_LOGITS`(A안 = q38r 뒤 값) 읽음. 라벨 이름으로 열 찾기(GPT 5열 = `gpt-*`, Claude 5열 = `claude-*`; 공개 source 번호 = 알파벳 순 18라벨의 번호 11~15 · 0~4).
2. 행 고르기(대리와 같은 규칙, atlas_base · atl_fusion json): GPT 행 = top-2에 GPT 라벨, Claude 행 = top-3에 Claude 라벨. 각 가족 안에서 **1 · 2위 차가 작은 행 먼저**.
3. 순서: 관문 16행(GPT 5 source · Claude 5 source) → **가족 번갈아 64행 조각**(G1, C1, G2, C2, …; 한 가족이 다 끝나면 남은 가족만). 원본 스크립트의 `--job` 여러 개로 줌(조각마다 npy, 스크립트는 바꾸지 않음).
4. 실행: `python -u atlas_member2.py <csv: 관문 16 train글 + 고른 test글> <B8> atl8_stage1.safetensors --budget <b> --emb_cpu --bs 8 --lchunk 16 --chunk 64 --dtype fp16 --job …`(H34 R1 카드 · 공개 run_cell `ATLAS2_ARGS`와 같은 인자). 하위 프로세스 timeout = 마감 − 지금.
5. **관문(결과 전)**: 관문 16행 행 중심화 max|Δ| vs `atl_ref16_t4.npz` < 0.01(GPT · Claude 둘 다, H24와 같은 문턱). FAIL · 관문 행 점수 없음 → A 그대로("ATLAS SKIPPED").
6. 융합: 행마다 특징 = 5 source LL − 행 평균 → 학습된 StandardScaler + 로지스틱(C 1.0, **train 2,699행에서 B0 fold 전부로 맞춘 판**, json) → log 확률 − 행 평균 → 가족 열에 `w_fam ×` 더함. GPT 먼저, 그 뒤 Claude(대리 judge_atlas와 같은 순서). 점수 없는 행(시간 끝)은 그대로.
7. **R54 가드**: 점수 받은 고른 행 중 argmax가 바뀐 비율 c > max(1.5 · c_proxy(cov), c_proxy(cov) + 0.05)면 두 w를 반으로 한 번만. c_proxy(cov)는 대리에서 같은 규칙 · 같은 덮개(cov = 점수 받은 통과 / 고른 행 전부의 통과, 낮은 확신 먼저)로 잰 표를 선형 보간(덮개가 작을수록 낮은 확신 행만 남아 c가 커지므로 덮개마다 잼).
8. 다시 저장: FINAL_LOGITS, OUT = argmax(V1 이후는 그대로 이 S10 점수를 읽음). 실패 · NaN · 시간 넘음 · 관문 FAIL이면 FINAL_LOGITS · OUT 바이트 그대로.
9. FAST_COMMIT 길: 셀 3 commit 점검에 ATLAS 파일 셋(atl8 sha256, atlas_member2.py sha256, json 열쇠) 더함(torch 없음).

## 3. 시간 가드 · 장부(R43)
- **마감(V1 시작 상한) `ATL_V1_START_H`**: 아래 규칙으로 {6.70h(V1 계획 덮개 ≈ 0.246), 6.975h(= 8.8 − 1.825, 덮개 0.20)} 중 고름. 셀의 하위 프로세스는 `NB_T0 + ATL_V1_START_H·3600 − 120 s`에 죽임(조각마다 npy가 저장돼 있어 부분 결과 씀). `--budget` = 마감 − 지금 − (조각 하나 64행 × 5 × s/통과 × 1.5)(원본은 조각 시작 전에만 예산을 봄).
- **시작 가드**: 경과 + 1.1 × (올리기 + 관문 160통과 + 조각 둘 640통과) × s/통과 ≤ 마감이 아니면 건너뜀(A 그대로).
- 상수(결과 전, 추정): **s/통과 0.20**(Colab T4 1장 실측 0.170 ~ 0.196, 관문 0.21 ~ 0.26; 2×T4 원본은 층을 두 장에 나눈 차례 실행 + 조각 안 겹침이라 1장 이하로 봄, 보수), **올리기 300 s**(Colab 로컬 디스크 86 s; Kaggle 모델 마운트 · 첫 import 몫 보수). 실측은 로그(`s a pass`, `load took`)에 남음.
- 장부 모형: Av734tp S10 끝 ≈ 6.533h(H37 result 3장, 추정). V1 계획 덮개 cover(W) = 0.20 + (W − 1.825h) × 0.047/0.275(H11: 2.10h → 0.247, 1.825h → 0.20), W = 8.8h − V1 시작. ΔV1 = H4 1.5 (나) A 근사 곡선 선형 보간(0.20 −0.0026, 0.246 0, 0.30 +0.0004). ATLAS Δ(cov) = 아래 4장 대리 덮개 곡선. 시험 행 ≈ 4,000(추정), 고른 행 수는 대리 비율 × 4,000.
- **마감 고르는 규칙(결과 전)**: nominal(S10 끝 6.533h, s/통과 0.20, 올리기 300 s)에서 net = ΔATLAS(cov) + ΔV1(cover)가 큰 쪽. A안은 q38r 몫(K2 0.86 · 600 s → q38r 자기 가드로 건너뜀; t41/t42 s₁이면 돎)을 넣어 따로 고름. 표: (s/통과 0.12 · 0.20 · 0.26) × (올리기 150 · 300 s) × (A안 q38r 0 · 0.289 · 0.38h) × 마감 두 값.
- **V1 덮개 ≥ 20 %(R43)**: 마감이 6.975h 이하라 계획 덮개는 20 % 아래로 안 감(느린 노드에서 S10이 늦으면 시작 가드가 ATLAS를 건너뜀).

## 4. 대리 몫(w) · 덮개 곡선 — 규칙(결과 전), 값은 이 커밋 뒤 한 번만 잼(`weight_h49.py`)
- **눈금 맞춤(H37 weight 규칙 그대로)**: A의 S10은 log 확률 한 단위로 봄. 대리 B(H34) → Bn = log_softmax(B / T*)(T* = 3.0, H37 `weight_h37.json`). A안 바탕 = **Cq = Bn + 1.2 · q38r4 · [Bn 낮은 확신 25 %]**(H37 셀과 같은 꼴), B안 바탕 = **Bn**.
- 몫: 그 바탕에서 judge_atlas의 fuse를 그대로(바깥 B0 fold, 안쪽 4 fold OOF, 로지스틱 C 1.0), 격자만 0 ~ 2 · **0.05**(눈금이 작아져서). 가족마다 fold 몫 **중앙값 = w_fam**. 고른 행 중 ATLAS 특징이 없는 행(대리 BQ에서 안 골랐던 행)은 그대로 두고 수를 적음.
- 대리 Δ 두 줄: nested(판정 꼴) · 고정 w_fam(빌드 꼴). 참고로 BQ 눈금 원값(GPT 중앙 1.0 · Claude 0.3, "대리 nested 그대로")도 적음 — 빌드에는 눈금 맞춘 값을 씀(H37과 같은 까닭).
- **덮개 곡선**: 고정 w_fam, 로지스틱은 바깥 fold로 맞춤, 3장 순서(가족 번갈아 64행 조각 — 대리 행 수로 비율 맞춤)로 통과 덮개 cov ∈ {0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0}에서 Δ와 c_proxy(cov). 장부는 이 곡선을 씀.
- 융합 json(빌드용): 로지스틱 · scaler를 train 고른 행 중 정답 가족 행 전부로 한 번 맞춤(fold 없이) + w_fam + c_proxy 표 + 라벨 순서.

## 5. 빌드 · 점검(`make_h49.py`)
- 두 판: **A `Av734q38at`**(바탕 H37 `kernel_Av734q38` ipynb, sha 기록 · 확인) · **B `Av734tpat`**(바탕 H15 `kernel_Av734tp`, sha `1a7a4139…`).
- 바뀌는 것: 셀 3 · 6 · 7의 ds 이름(A: q38r-ds → h49 ds; B: trpre-ds → h49 ds), 셀 3 commit 점검에 ATLAS 셋(B는 H37의 q38r 점검 없음), 새 셀 하나(2장). 다른 셀은 바이트 그대로(점검).
- **ipynb `metadata.kaggle` 5열쇠 판**(accelerator nvidiaTeslaT4, isInternetEnabled false, language python, sourceType notebook, isGpuEnabled true; dockerImageVersionId · dataSources 뺌 — QUEUED 교훈). kernel-metadata: id · title · code_file · dataset_sources만 바뀜, machine_shape NvidiaTeslaT4(T4×2), docker_image 없음.
- CPU 점검(push 전 모두 PASS): 새 셀 compile, **가짜 test(4,000행) · 가짜 FINAL_LOGITS · 가짜 atlas 스크립트(원본과 같은 인자 · 같은 npy 꼴)로 셀 실행**: (a) 정상 — 고른 행만 바뀜, GPT · Claude 열만 바뀜, OUT = argmax; (b) 시간 가드 — 건너뜀 · 바이트 그대로; (c) 관문 FAIL — 그대로; (d) 스크립트 죽음 — 그대로; (e) 예산 중간 끊김 — 점수 받은 조각만 바뀜; (f) R54 — 큰 점수에 w 반; (g) 융합 수식이 대리 판정 코드(sklearn predict_proba)와 같은 값(1e-9). **pool 판 20 assert 셀 그대로**(245,586 문자열), 입력 49, expq.validate 0.
- 요청서: `req/av734q38at.json` · `req/av734tpat.json`(FAST_COMMIT, T4×2, done_marker pool 245,586) · `req/submit_*.json`(s1_decision true).

## 6. 판정(LB 문턱, 결과 전, S1 지시)
- **≥ 0.736 채택 · > 0.734(0.735)면 v22 · 0.733 ~ 0.734 묶음 · ≤ 0.732 닫음.** A · B 같은 문턱.
- 기대(추정): 4장 곡선 × 3장 장부로 result에 적음. A안은 q38r이 돌면 ATLAS 몫이 작음 → **B안(q38r 뺌)도 함께 빌드**(R48: q38r LB 아직 없음 → 그것 없이 지은 판).

## 7. 삭제 계획
- 데이터셋 올린 뒤 `out/v21/H49/ds`의 hardlink 사본은 지움(원본 H37 · H24 파일은 남음). 체크포인트 · 캐시 없음.
