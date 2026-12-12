# v21-H20 result: A안 q14v5 gauss prm 정직 OOF — 빌드 · CPU 점검 PASS, Kaggle push 대기(S1)

- 2026-12-13 03:3x ~ KST. T1 v21-H20 (task task_4aad38d44feb, dispatch ctx_ba8df7aac4b3). design `1eaeb07`(결과 전).
- 비교 기준: v21 = Av734p20(LB 0.734). 바로 아래 판 Av734oof(H18, 59766705 채점 중).
- 자원(지금까지): 서버 CPU 약 6분(`nice -n 10`, 2스레드: CPU smoke 노트북 145 s · 대리 smoke 10 s · make_oof2 smoke 33 s / 3.6 GB RSS), GPU 0, 제출 0. 받기: smoke용 Qwen3 토크나이저 몇 MB, CPU torch venv(scratchpad 1.4 GB).

## 1. 빌드
| 산출 | 경로 | 점검 |
|---|---|---|
| 특징 코드 | `feats_k.py` | A 셀 24 featurize 옮김(H16 feats_q8 꼴), 어댑터 순서 f0..f4 → full(A와 같은 병합 · 되돌림 상태), 행 모드 own · own+rest · own+rest_guard · anchor |
| 특징 커널 `blkbeansoymilk/ntl-v21-h20-q14oof` | `kernel_q14oof/`(ipynb sha `d916b0cf…`), `req/q14oof.json` | `logs/make_h20.log` == MAKE H20 PASS ==: 입력 · 찾기 문자열 = H11 K1, A MODELS 값(q14v5 keep 27 · bs 8 · auto, q8v5 keep 24 · bs 16), metadata 차이 id · title · code_file만, 비공개 · T4 · 인터넷 끔 · docker 없음, ipynb `metadata.kaggle` T4 블록, expq.validate 0 |
| CPU smoke | `logs/smoke_nb_cpu.log` | 노트북 전체(셀 1 ~ 4)를 가짜 /kaggle 트리(무작위 작은 Qwen3 30층 · 가짜 LoRA · 실제 train.csv 60행)에서 돌림: exit 0, `== H20 FEATS DONE ==`, proxy folds [0, 1, 2], 파일 꼴 맞음. 시간 가드 실패 길(budget 1 s → rest 안 셈)과 LoRA 키 오류 → `H20 FEATS FAIL` 길도 확인 |
| 관문 · 대리 | `proxy_h20.py` | 가짜 특징(2,699 × 256) smoke로 끝까지 돎(판정 값은 가짜라 뜻 없음) |
| PASS 뒤 빌드 | `make_oof2.py` | 가짜 Zoof14(2,699 × 40,960) smoke: prm 꼴 = H11 q14v5 꼴, manifest 점검, Av734oof 대비 셀 3만 · 셀 24 · 27 바이트 같음, metadata 한 항목 → == MAKE OOF2 PASS ==(scratchpad에만 씀) |

## 2. 다음
1. S1이 Kaggle 칸에 `req/q14oof.json`을 push(expq, timeout 1.5h). 받기 약 1.3 GB → `out/v21/H20/kernel_out_q14oof/`.
2. `proxy_h20.py out/v21/H20/kernel_out_q14oof/h20 out/v21/H20/proxy` → 관문 · 대리 판정.
3. PASS면 `make_oof2.py` → 데이터셋 `ntl-v21-h20-oofprm2-ds` create → `req/av734oof2.json` FAST_COMMIT → 제출 요청서 `req/submit_av734oof2.json`(S1).
- 특징 보관(S1 03:4x 요청, H23 plain 머리 OOF용): 판정 뒤에도 `out/v21/H20/kernel_out_q14oof/h20/`(Zown_q14v5 · Zown_q8v5 · 대리 fold 나머지 행 · heads)을 지우지 않습니다. full 어댑터는 anchor 배치(≤ 16행)만 셉니다(design 2장).

## 삭제함
- scratchpad smoke 산출물(가짜 특징 · 가짜 /kaggle 트리 약 0.6 GB). CPU torch venv(1.4 GB)는 다음 smoke용으로 남김(scratchpad).
