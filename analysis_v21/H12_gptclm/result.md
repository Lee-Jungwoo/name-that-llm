# v21-H12 result (빌드 단계; P0 결과 전)

- design `afd27ad`(결과 전, 문턱 S1 23:1x 그대로). 공용 코드 · H13과 함께 `3a8968a`. T1 task_9207ca0a2702, dispatch ctx_d3d368f83ed6.

## 빌드 (12-12 23:1x ~ 23:4x)

| 무엇 | 자리 | 상태 |
|---|---|---|
| 행 | `make_rows.py h12` → `out/v21/H12/ds/rows_gpt4.parquet`(16,800행 = train 16,000 + dev 800, sha256 `a6221f51…`), 로그 `logs/rows_h12.json` | 됨. train 글 cos ≥ 0.3 묶음 0 |
| 데이터셋 | `blkbeansoymilk/ntl-v21h12-data`(비공개, CC BY 4.0): rows_gpt4.parquet 7,430,537 B + rows_gpt4.json | 12-12 23:30 올림 |
| sanpier 어댑터 | `sanpier/ntl-classlm-gpt4` v1 받음(117 MB, 서버 `out/v21/H12/sanpier/`), sha256 `5920b178…` = head.json 값. 키 504개 = 36층 × 7 투영 × (A, B), r 16, fp32, 우리 sibtrain 이름과 같음 | 확인 |
| 학습 | `sibtrain.py` = v20-H20 + `--init_adapter` · `--ckpt_every`(재개) | CPU smoke PASS: init 왕복 max|Δ| 0, step 0 dev CE = 시작 어댑터 값(2.7221), 재개 max|Δ| 0 |
| 커널 | `kernel_gptp0/` 슬러그 `blkbeansoymilk/ntl-v21-h12-gptp0`(`make_kernel.py`, 비공개 · 인터넷 끔 · T4×2 · docker 핀 없음; 입력 = 대회 + ntl-v21h12-data + sanpier/ntl-classlm-gpt4 + Qwen3-4B-Base; stop 3.9h / hard 4.5h) | 셀 흉내 PASS(`logs/smoke_sim.log`): sha 길 · sanpier 읽기 54행 · 이어 학습 2 step · 저장. 흉내는 15분 상한에서 '우리 읽기' 도중 멈춤. 같은 sibscore 길을 우리 어댑터 6글로 직접 확인(24/24 시퀀스, ok 6) |
| 판정 | `judge_h12.py --selftest` | PASS: A_w BA 0.6428, 같은 특징 Δ 0, 누설 head Δ +0.392 · 단계 Δ +0.0026 |
| expq | `req/p0.json` → **작업 `v21_h12_gptp0` queued**(23:4x, 앞에 H14 · H11 K1 · H2 iq43 셋), timeout 5.0h. expq가 sanpier 출처를 해제 시각 뒤라 허용함 | 접수 |

## 다음 (결과 오면)
- `.venv/bin/python analysis_v21/H12_gptclm/judge_h12.py out/v21/H12/gptp0_out/sib/train_feats_sanpier.npz out/v21/H12/gptp0_out/sib/train_feats_ours.npz out/v21/H12/judge --ref out/v21/H12/sanpier/ntl_classlm_reference.json`

## 삭제함
- smoke 산출물 `out/v21/H12/smoke/`(404 MB: 작은 모델 어댑터 · 가짜 kroot · 특징) 지움. 남김: `out/v21/H12/ds/`(7.4 MB), `out/v21/H12/sanpier/`(126 MB, H13 PC 입력 원본), `out/v21/H12/selftest/`(28 KB).
