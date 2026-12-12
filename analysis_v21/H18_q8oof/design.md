# v21-H18 design: Av734oof = Av734tp에서 q8v5 gauss prm만 정직 OOF 맞춤으로 바꾼 판 (B안, 결과 전)

- 2026-12-13 02:4x KST. T1 v21-H18 (task task_bfbec6cf843e, dispatch ctx_66459cc38db2). 근거 카드: v21-H16 카드 3(`analysis_v21/H16_pcprep/result.md` 4장, P0 PASS 경계: 쌓기 Δ +0.0032 [+0.0009, +0.0060]).
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 이 판의 바로 아래 판은 Av734tp(H15, 59764307 채점 중). R48에 따라 H15 LB가 나오기 전이면, 이 판의 LB 차이는 Av734p20 대비로 읽습니다. 두 판의 점수 바이트는 H11 K2에서 같다고 확인했습니다.
- 외부 가중치: 새것 없음. A가 이미 쓰는 `dhruvtibarewal/nlm-l24-adapters-v5`(MIT), Qwen3-8B-Base(Apache 2.0).

## 1. 가설 · 바꾸는 요소
- 가설: q8v5 gauss 머리(몫 0.44)를 in-sample 특징(full 어댑터로 읽은 train) 대신 정직 OOF 특징(각 행을 안 본 fold 어댑터 f_k로 읽음)으로 맞추면 test에서 gauss가 덜 어긋나 LB가 오릅니다.
- **바꾸는 요소 하나**: q8v5의 prm 파일. 데이터셋 `blkbeansoymilk/ntl-v21-h18-oofprm-ds`(비공개, 새 슬러그)에 manifest + prm_q14v5.npz(H11과 바이트 같음, in-sample) + prm_q8v5_oof.npz를 넣습니다.
  - manifest q8v5 항목은 H11 것을 그대로 두고 `prm`, `prm_sha256`, `info`만 바꿉니다. `fit_src`(q8v5 "oof", q14v5 "insample")를 더합니다.
  - 키(`key`)는 H11 값 그대로입니다. 키는 채점 노드 환경(torch · transformers · GPU · 코드)을 보는 값이고 prm 내용과는 무관합니다. 키가 다르면 infer는 H11처럼 live in-sample 길로 갑니다(= Av734p20 동작).
- 커널: Av734tp(H15 빌드)에서 kernel-metadata `dataset_sources`의 `ntl-v21-h11-trpre-ds` → `ntl-v21-h18-oofprm-ds`, 셀 3 점검 목록의 같은 이름, id · title만 바꿉니다. infer.py(셀 24) · 셀 27은 바이트 그대로입니다. ipynb `metadata.kaggle` T4 블록은 꼭 넣습니다.

## 2. PC 단계 (run_pc18.sh, 결과 전 문턱)
- feats: q8v5_f0..f4는 자기 B0 fold 행만, full은 모든 행(A featurize, 3060 fp16, bs 4). 그 뒤 `oof_prm.py`가 prm_oof = gauss.fit(Zoof, y(A 라벨 순서), prompt_id, 셀 24 cfg)을 맞춥니다.
- **PC 대 T4 점검(결과 전)**:
  - (주) PC full 특징으로 맞춘 in-sample prm과 H11 T4 prm으로 train 2,699행(프롬프트 묶음, T 3)을 점수 매겨 argmax 일치 **≥ 0.995**이면 PASS입니다. 곧 PC fp16 특징으로 맞춘 prm이 T4로 맞춘 것과 같은 판단을 냅니다.
  - (참고) PC 특징 행 0 · 1 대 T4 anchor(H11 Ztr 행 0 · 1) max abs 차 · 상대 L2.
  - FAIL이면 PC prm을 쓰지 않습니다. A안(Kaggle에서 T4로 OOF 특징 셈)으로 넘깁니다.

## 3. 커널 점검 (make_h18.py, CPU)
- 기준 sha(Av734tp H15 빌드), 셀 차이 = 셀 3의 데이터셋 이름 한 곳(또는 0), 셀 24 · 27 바이트 같음, metadata 차이 = id · title · dataset_sources 한 항목, docker 고정 없음, 비공개, T4.
- ipynb `metadata.kaggle` 블록이 있어야 합니다. 데이터셋 manifest · sha 일치(prm 두 개). expq.validate 오류 0.
- FAST_COMMIT 끝 표시는 H15와 같습니다(`rows: [245586]`), 출력 submission.parquet · variant-proof.json.

## 4. LB 문턱 (결과 전 고정, S1 제출 1회)
- **LB ≥ 0.736 → 채택. LB > 0.734(= 0.735) → 기준 교체(v22) · 오케스트레이터에 알림. 0.733 ~ 0.734 → 묶음. ≤ 0.732 → 닫음**(q14v5 A안도 닫음).
- 읽기 한계: 이 판은 (가) 채점 노드 키가 맞을 때만 OOF prm을 씁니다. 키가 다르면 Av734p20과 같은 바이트입니다. (나) q8v5 gauss 몫 0.44만 바꿉니다(기대 +0.001 안팎, 추정). 그래서 0.734는 "효과 없음 또는 키 불일치"를 가르지 못합니다.

## 5. 안정성 P0 (02:5x 덧붙임, 결과 전; S1 02:5x 요청 "H18 근거 굳히기")
- 목적: H16 카드 3 PASS(경계, Δ +0.0032)가 표본 반복 겹침(SD 과소)이나 설정 하나에 기대지 않는지 봅니다. LB와 별개로 A안(q14v5 GPU 0.6h)에 쓸지 가르는 근거입니다.
- `gauss_stab.py`(H16 gauss_oof와 같은 데이터 · 기준 · 후보 정의): 반복 20번(시드 300 + 7r + k, H16과 다른 표본)입니다. **paired bootstrap 군집 = 프롬프트**로 둡니다(20번 반복의 같은 프롬프트 행을 함께 뽑으므로 겹침을 반영).
  - 변형: m 2 · 3 · 6, W_G 0.05 · 0.073 · 0.15, cfg d64 · d256 · sp_scale 0.5.
- **판정(결과 전)**: STABLE = 넷 모두.
  - (i) main m3 W 0.073 합친 Δ > 0이고 군집 구간 아래 > 0.
  - (ii) 반복별 Δ ≥ 0 비율 ≥ 0.70.
  - (iii) W 0.05 · 0.15 모두 Δ > 0.
  - (iv) cfg 변형 셋 중 둘 이상 Δ > 0.
  - (i)의 Δ ≤ 0이면 UNSTABLE, 그 밖은 WEAK입니다.
  - STABLE이면 A안(q14v5)을 S1에 권합니다. UNSTABLE이면 A안을 권하지 않습니다(H18 LB는 그대로 판정). WEAK면 LB 결과를 기다립니다.
- 자원: PC GPU 약 17분(f0..f4 전체 행) + CPU 약 15 ~ 25분, 상한 1.5h. 서버 smoke(가짜 특징 D 300) 74 s 통과.
