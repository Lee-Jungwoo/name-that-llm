# v21-H20 result: A안 q14v5 gauss prm 정직 OOF — 관문 PASS, 대리 **WEAK**(W14 ×2에서 Δ −0.0003) → 데이터셋 · Av734oof2 짓지 않음, S1 결정(기본값 = H18 LB 대기)

- 2026-12-13 03:3x ~ 05:5x KST. T1 v21-H20 (task task_4aad38d44feb, dispatch ctx_ba8df7aac4b3). design `1eaeb07`(결과 전) + 6장 PC 길 `7f655b0`(결과 전), build `9e4af8f`.
- 비교 기준: v21 = Av734p20(LB 0.734). 바로 아래 판 Av734oof(H18, 59766705 채점 중).
- 자원
  - Kaggle GPU **0h**: q14oof(04:00 ~ 04:37), q14oofb(04:38 ~ 04:56) 모두 Kaggle 쪽 QUEUED였고 S1이 지웠습니다. S1 probe6도 35분 QUEUED였습니다. q14oofc는 짓기만 했고 push하지 않았습니다.
  - 특징: **v21-H21 PC 판**(run_pc21.sh, 05:15 ~ 05:40, 25분, S1 실행)을 썼습니다(design 6장).
  - 서버 CPU 약 14분(`nice -n 10`, 2스레드; 대리 421 s · RSS 4.9 GB, smoke 약 6분). PC CPU 약 1분(from_pc.py). 제출 0. 받기: PC → 서버 내부 1.2 GB(쓰고 지움).

## 1. 관문 (design 3.1 · 6장, `logs/proxy_h20.log`, `out/v21/H20/proxy/proxy_h20.json`)
| 관문 | 값 | 문턱 | 판정 |
|---|---|---|---|
| K0 q14v5 fold별 argmax 일치 | 0.9981 / 0.9981 / 1.0 / 1.0 / 1.0 | ≥ 0.97 | PASS |
| K0 q8v5 | 1.0 / 1.0 / 1.0 / 0.9981 / 1.0 | ≥ 0.97 | PASS |
| H21 S1: PC in-sample prm 대 H11 T4 prm, train argmax | **1.0**(score max abs 0.023) | ≥ 0.995 | PASS |
| (참고) anchor PC full 행 0 · 1 대 T4 | max abs 0.00072 · rel L2 0.00071 | (T4 길 1e-3) | 그 문턱도 안쪽 |
| (참고) T4(H18 PC) q8 OOF prm 대 이번 PC q8 OOF prm, train argmax | 1.0(acc 0.8147 · 0.8147) | — | — |

## 2. 대리 판정 (design 3.2, 결과 전 문턱): **WEAK**
- 대리 fold f0 · f1(PC가 전체 행을 센 fold), 반복 20 · m 3 · 프롬프트 군집 bootstrap. W8 0.073, W14 0.0778.

| 비교(기준 in-sample q14 fit → 후보 OOF q14 fit) | BA 전 → 후 | Δ | 95 % 구간 | 고침 / 망침 | fold 0 / 1 |
|---|---|---|---|---|---|
| **(i) main: L_A + 0.073·S8 + 0.0778·S14** | 0.6343 → 0.6373 | **+0.0030** | **[+0.0002, +0.0062]** | 15 / 4 | +0.0028 / +0.0033 |
| (iii) W14 × 0.5 | 0.6345 → 0.6359 | +0.0014 | [−0.0005, +0.0037] | 8 / 3 | +0.0035 / −0.0005 |
| **(iii) W14 × 2** | 0.6377 → 0.6374 | **−0.0003** | [−0.0045, +0.0045] | 21 / 22 | +0.0011 / −0.0014 |
| (iv) q8 항 뺌 | 0.6332 → 0.6343 | +0.0011 | [−0.0021, +0.0047] | 11 / 7 | +0.0018 / +0.0006 |
| 참고: q14 gauss 단독 | 0.6125 → 0.6077 | −0.0047 | [−0.0163, +0.0065] | 119 / 133 | |
| 참고: 기준 q14 gauss(in-sample) − (L_A + q8 항) | 0.6343 → 0.6343 | 0.0000 | [−0.0043, +0.0043] | 19 / 19 | |
| 참고: 후보 q14 gauss(OOF) − (L_A + q8 항) | 0.6343 → 0.6373 | +0.0030 | [−0.0002, +0.0068] | 16 / 5 | |

- (ii) 반복별 Δ ≥ 0 비율 **0.85**(평균 +0.0030; 반복 Δ −0.0112 ~ +0.0278).
- 조건: (i) 참 · (ii) 참 · **(iii) 거짓**(×2 −0.0003) · (iv) 참 → **WEAK**(design: 커밋 안 함, S1 결정, 기본값 = H18 LB를 기다림).
- 읽기(추정): main Δ는 q8 OOF 판(H16 +0.0032)과 크기가 같지만 W14에 대해 단조가 아닙니다(×0.5 +0.0014, ×1 +0.0030, ×2 −0.0003). 또 q14 gauss 단독으로는 OOF fit이 오히려 −0.0047입니다(q8 단독은 +0.0111이었음). S1이 전한 H25 틀의 gauss OOF 단독 −0.0003과 같은 쪽입니다. 곧 q14v5에서는 OOF fit의 이득이 "q8 항과 함께, 지금 무게 근처"에서만 보입니다. q8에서 본 일반 효과로 보기 어렵습니다.
- 배포 prm(짓지 않음): H21 `prm_q14v5_oof.npz`(sha `a5960cdb…`, 42.9 MB, OOF train gauss acc 0.9366 vs in-sample 0.9385)를 `out/v21/H20/h21/`에 둡니다. S1이 H18 LB 뒤 A안을 고르면 `make_oof2.py --pc`(PC Zoof14 필요 — PC `out/v21/H21/feat`에 남아 있음) 또는 이 prm으로 데이터셋 · Av734oof2를 짓습니다(약 10분 + FAST_COMMIT 0.1h).

## 3. 빌드 (참고)
- Kaggle 특징 커널 `kernel_q14oof` · `_q14oofb` · `_q14oofc`(같은 바이트 `d916b0cf…`): 노트북 전체 CPU smoke exit 0. GPU에서는 한 번도 돌지 않았습니다(Kaggle 대기).
- `from_pc.py`(PC 특징 → H20 꼴), `proxy_h20.py --pc`, `make_oof2.py [--pc]`(가짜 Zoof14 smoke PASS).

판정 입력: 관문 PASS(K0 ≥ 0.998, H21 S1 1.0, anchor 0.00072). 대리 WEAK: main Δ +0.0030 [+0.0002, +0.0062](15 / 4, 2 SD 0.0024), 반복 ≥ 0 비율 0.85, W14 ×0.5 +0.0014 · ×2 −0.0003, q8 뺌 +0.0011 [−0.0021, +0.0047], q14 gauss 단독 −0.0047. 데이터셋 · Av734oof2 · 제출 요청서 없음(WEAK).

## 삭제함
- 서버 `out/v21/H20/pc_compact`(1.2 GB)와 PC `out/v21/H20/pc_compact`(1.2 GB, from_pc.py 산출). scratchpad smoke 산출물(약 0.6 GB). 남김: `out/v21/H20/proxy/proxy_h20.json`, `out/v21/H20/h21/`(H21 prm · json, 43 MB), 로그. scratchpad CPU torch venv(1.4 GB)는 세션 임시 폴더라 그대로 둡니다.
- PC `out/v21/H21/feat`(3.4 GB)는 H21 것이라 건드리지 않았습니다(S1 판단).
