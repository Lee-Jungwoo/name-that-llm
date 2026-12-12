# v21-H18 result: Av734oof (Av734tp + q8v5 gauss prm 정직 OOF 맞춤) — PC prm PASS · 데이터셋 ready · FAST_COMMIT COMPLETE · 제출 대기(S1)

- 2026-12-13 02:3x ~ KST. T1 v21-H18 (task task_bfbec6cf843e, dispatch ctx_66459cc38db2). design `4d42f2a`(결과 전: PC 대 T4 문턱 · LB 문턱), build `514391f`.
- 비교 기준: v21 = Av734p20(LB 0.734). 바로 아래 판은 Av734tp(H15, 59764307 채점 중).
- 자원
  - PC GPU 7분(02:38:52 ~ 02:46:10, run_pc18.sh).
  - 서버 CPU 약 3분(smoke 80 s · make 몇 초, `nice -n 10`, 2스레드).
  - Kaggle: 데이터셋 1개 만듦(77 MB). FAST_COMMIT 1회 대기.
  - 제출 0. 외부 받기 0 B.

## 1. PC prm (`logs/pc_run.log`, `logs/oof_prm.json`)
- 특징(A featurize, 3060 fp16, bs 4): q8v5_f0..f4는 자기 B0 fold 행만 셌습니다(540 / 539 / 540 / 540 / 540행, 각 약 42 s). full은 2,699행(205 s)입니다. LoRA 병합 168 / 168, bf16 다시 0, 모두 유한. 특징 1.1 GB는 지웠습니다.
- **PC 대 T4 점검(design 2장, 결과 전 문턱 ≥ 0.995): PASS**

| 잰 것 | 값 |
|---|---|
| PC in-sample prm 대 H11 T4 prm, train 2,699행 gauss argmax 일치 | **0.9996** |
| 같은 비교 점수 max abs 차 | 0.026 |
| prm 차 max abs(mx · sx · lam) | 3.3e-5 · 4.2e-5 · 1.1e-3 |
| PC full 특징 행 0 · 1 대 T4 anchor(H11 Ztr) max abs · 상대 L2 | 0.0014 · 0.00096 |
| (참고) OOF prm 대 T4 in-sample prm, train argmax 일치 | 0.959 |
| (참고) train gauss 정답률: T4 in-sample / PC in-sample / OOF | 0.9166 / 0.9163 / 0.9129 |

- 뜻: PC fp16 특징으로 맞춘 prm은 T4로 맞춘 것과 사실상 같습니다. 그래서 OOF prm을 T4 채점 특징(Zte)에 써도 GPU 차이로 어긋나지 않습니다. OOF prm은 train 판단의 약 4 %를 바꿉니다.
- prm_q8v5_oof.npz sha `56f3ba99677d…`, 34.4 MB, H11 꼴(anchor · mx · sx · W · m · lam, dtype 같음).

## 2. 데이터셋 · 커널 (`logs/make_h18.log` == MAKE H18 PASS ==, `logs/ds_create.log`)
- **데이터셋 `blkbeansoymilk/ntl-v21-h18-oofprm-ds`(비공개, CC0-1.0) ready**: trpre_manifest.json + prm_q14v5.npz(H11과 바이트 같음) + prm_q8v5_oof.npz.
  - manifest의 두 키는 H11 값 그대로입니다. q14v5 항목은 H11 + `fit_src: insample`입니다. q8v5 항목은 prm · prm_sha256 · info · `fit_src: oof` · fit_env만 다릅니다.
- **커널 `blkbeansoymilk/ntl-v21-h18-oofprm-av734`**(`kernel_Av734oof/`, ipynb sha `59c85251…`). Av734tp(H15, sha `1a7a4139…`)와 다른 곳:
  - 셀 3: 점검 슬러그 한 곳.
  - ipynb `metadata.kaggle`: T4 깨끗한 블록(accelerator nvidiaTeslaT4 · isGpuEnabled · internet off; 옛 dataSources 버전 id는 뺌).
  - kernel-metadata: id · title · code_file · dataset_sources 한 항목(trpre-ds → oofprm-ds).
  - 셀 24(infer.py) · 27(채점 cmd)은 바이트 같습니다. 셀 27 TRPRE glob이 새 manifest를 찾습니다.
  - docker 고정 없음, 비공개, T4. expq.validate 오류 0.
- expq `v21_h18_av734oof` **done**(02:47 queued → 02:53, 5분 19초, `logs/av734oof_kernel.log`):
  - `inputs checked: 37 absent: [] | models missing: []`.
  - **`TRPRE env check: torch 2.11.0+cu130 · transformers 5.20.2 · Tesla T4 | match: q14v5 True, q8v5 True | manifest: …/ntl-v21-h18-oofprm-ds/trpre_manifest.json`**. 커밋 노드 키가 맞으므로, 채점 노드가 같은 이미지면 OOF prm을 씁니다.
  - pool 판 20 rows [245586]. variant-proof sha `8ec476c3…`(visible 3행).
- **제출 요청서(S1 결정): `analysis_v21/H18_q8oof/req/submit_av734oof.json`**(kernel blkbeansoymilk/ntl-v21-h18-oofprm-av734 v1, submission.parquet).

## 3. LB 문턱 (design 4장, 결과 전)
- LB ≥ 0.736 채택 · 0.735 → v22 기준 교체 · 오케스트레이터에 알림 · 0.733 ~ 0.734 묶음 · ≤ 0.732 닫음(A안 q14v5도 닫음).
- 읽기 한계: 채점 노드 키(torch 2.11.0+cu130 · transformers 5.20.2 · Tesla T4)가 다르면 live in-sample 길입니다. 그 경우 Av734p20과 같은 바이트입니다. 그리고 q8v5 gauss 몫(0.44)만 바꾼 판입니다.

## 삭제함
- PC `out/v21/H18/feat`(특징 npy 1.1 GB, run_pc18.sh가 지움). 서버 scratchpad 가짜 특징(smoke, 약 2 GB, 아래에서 지움).
