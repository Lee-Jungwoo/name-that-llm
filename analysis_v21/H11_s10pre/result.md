# v21-H11 결과: train 패스 미리 계산(카드 3) 빌드 + GSQ 가드(카드 2) 장부 — push 대기(H8 P0 뒤 S1)

- 2026-12-12 22:5x ~ 23:1x KST. T1 v21-H11 (task task_d7f1cd856560, dispatch ctx_a11a4c5d140a). design `abfb053`(결과 전).
- 자원: 서버 CPU 약 1분(`nice -n 10`, 2스레드 이하: test 약 20초, ledger 3초, make 2초), GPU 0, push 0, 제출 0, 받기 0 B.
- 비교 기준: v21 = Av734p20(LB 0.734, 노트북 sha `ce234b4f…` 확인).

## 한 줄
**카드 3의 빌드와 CPU 점검을 모두 마쳤습니다**(test 21/21, make 21/21). GPU 점검(K1 → K2)과 데이터셋은 push만 하면 됩니다. 장부로 보면 카드 3의 기대 이득은 nominal 노드에서 BA 대리 +0.001 ~ +0.002, 느린 노드(s 1.04 ~ 1.10)에서 +0.003 ~ +0.011입니다(추정). H8 prefetch가 PASS하면 nominal 쪽은 +0.0002 ~ +0.0004로 줄어듭니다. **카드 2(GSQ 가드)는 카드 3 없이는 nominal 여유가 0.25h 아래라서 설계 규칙상 "내지 않음"입니다.** 카드 3과 함께 쓰면 여유는 됩니다. 다만 문턱 X(4.1 ~ 5.6h)가 GSQ · native 시간 나눔에 따라 크게 달라지는데, 그 나눔은 아직 잰 적이 없습니다. 그래서 단계 시간을 재기 전에는 문턱을 고정할 수 없습니다.

## 1. 카드 3 빌드 (design 1.1 ~ 1.4)

| 산출 | 경로 | 내용 |
|---|---|---|
| 고친 infer.py | `src/infer.py`(원판 `src/infer_orig.py`, `patch_infer.py`가 만듦, sha `src/SHA256.json`) | 원판에서 7줄을 바꾸고 +105줄을 더함(645 → 750). 새 인자 `--gauss_pre` · `--gauss_dump` · `--gauss_check`는 셋 다 비면 원판 경로입니다. `l24_predict(want_zte=True)`. manifest 키 = spec(경로 끝 두 칸) · train sha · `l24_predict` 소스 sha · gauss.py sha · cfg · torch · transformers 판 · GPU 이름. 다르거나 없으면 `GAUSS PRE MISMATCH/MISSING` 줄을 찍고 live 길로 갑니다(예외 없음) |
| K1 `ntl-v21-h11-trpre` | `kernel_trpre/`(ipynb sha `36874c7a…`), `req/k1.json` | 입력은 A와 같은 문자열 넷(adapters · adapters-v5, Qwen3 8B/14B-Base). 셀 12 · 13은 바이트 그대로, MODELS는 셀 27의 두 dict를 바이트 그대로 씀. `--gauss_dump` → Ztr(float32 약 0.8 GB) · prm · manifest. 예상 GPU 약 0.3h, timeout 0.8h |
| K2 `ntl-v21-h11-trchk` | `kernel_trchk/`(sha `452f7da9…`), `req/k2.json` | kernel_sources = K1. 가짜 test = train 4프롬프트 72글입니다(gauss 묶음이 생기게 하려고). 같은 노드에서 live(`--gauss_check`)와 pre(`--gauss_pre`) 두 번 돌리고, `h11_verdict.json`(pass_a · b · c, 아끼는 초)을 냅니다. 예상 GPU 약 0.35h, timeout 1.0h |
| 데이터셋 | `make_ds.py` | K1 출력에서 manifest와 prm 둘(약 0.1 GB, Ztr 없음)만 받아 sha를 맞추고 `out/v21/H11/ds/dataset-metadata.json`(`blkbeansoymilk/ntl-v21-h11-trpre-ds`, 비공개)을 씀. 아직 실행 안 함 |
| 채점 판 | `kernel_Av734tp/`(Av734p20 + 셀 3 · 24 · 27), `kernel_Av734pftp/`(+ 셀 29 H8 prefetch 한 줄) | 셀 27은 더한 줄 3개뿐입니다(TRPRE 찾기 · print · `--gauss_pre` 한 쌍). 데이터셋을 못 찾으면 TRPRE = '' → live 길(원판 동작). 셀 3 commit 점검 목록에 데이터셋 하나를 더함. 메타 차이 = id · title · code_file · dataset_sources(+1), docker_image 없음, 비공개 |

**CPU 점검 `logs/test_h11.log` == TEST H11 PASS ==(21/21)**: 원판에서 사라진 줄 = 설계의 7줄, 컴파일, prm 왕복 scores 바이트 같음, 키 6종(같음 · bs · 어댑터 순서 · 마운트 앞부분만 다름 → 같음 · torch 판 · train.csv), run_l24 gauss 가지 가짜 판독기로 (i) live (ii) pre → train 패스 없음 + 출력 바이트 같음 (iii) 키 · prm sha · 폴더 없음 → live (iv) dump 꼴 · check json · 음성 대조(다른 Ztr → pass_a False, 차 6.36, argmax 0.882). 서버 venv에는 torch · transformers가 없어서 판 문자열만 흉내 냈습니다. 실제 `l24_predict(want_zte)` GPU 길은 K2가 처음 지나갑니다.
**빌드 점검 `logs/make_h11.log` == MAKE H11 PASS ==(21/21)**: 기준 sha, 입력 문자열이 A와 같음, writefile 셀 바이트, 바뀐 셀 · 줄, 메타, expq.validate 오류 0(남의 출처 2개는 12-09 해제로 허용).

**K2 판정 문턱(design 1.3, 결과 전, 고치지 않음)**: (a) 두 판독기 max|Ztr_pre − Ztr_live| ≤ 1e-3, (b) gauss argmax 일치 ≥ 0.999(train 2,699행, 프롬프트 묶음, T 3.0), (c) 가짜 test 72행에서 pre · live LP argmax가 모두 같고 pre 런이 두 판독기 모두 미리 센 값을 씀.

## 2. 장부 (`ledger_h11.py` → `logs/ledger_h11.log`, `ledger_h11.json`, 모두 추정)
- 기준: S10 6.7h, 창 2.10h, 계획 덮개 0.247. **계획 20 %에 드는 창 W20 = 1.825h → 여유는 0.275h = S10의 4.1 %뿐입니다.** S10이 4 % 느리면 계획 덮개가 20 % 아래로 갑니다.
- **카드 3 단독**(아끼는 S10 tr = 0.148h(속도 b) / 0.297h(a), 느린 노드는 × s), ΔBA 대리(H4 A 근사 곡선, 실효 = H4 읽기 C):

| s | 1.00 | 1.02 | 1.04 | 1.06 | 1.08 | 1.10 | 1.15 |
|---|---|---|---|---|---|---|---|
| tr 0.148 | +0.0013 | +0.0027 | +0.0033 | +0.0041 | +0.0052 | +0.0058 | +0.0087 |
| tr 0.297 | +0.0023 | +0.0041 | +0.0058 | +0.0075 | +0.0091 | +0.0111 | +0.0184 |
| tr 0.297, H8 prefetch 노드 | +0.0004 | +0.0014 | +0.0025 | +0.0046 | +0.0065 | +0.0086 | +0.0146 |

- **카드 2 문턱 규칙(design 2장)**: X = t_g(s*)이고, s*는 가드가 없을 때 계획 덮개가 20 % 아래로 가는 가장 작은 s입니다.
  - **카드 3 없음**: s* = 1.041. 여유 X − t_g(1)는 0.17 ~ 0.22h로 **모든 조합(6/6)이 0.25h 아래 → 내지 않음.**
  - **카드 3 있음**: s* = 1.065(tr 0.148) / 1.089(tr 0.297). 여유는 0.25 ~ 0.46h로 12/12 OK입니다. 가드가 켜지는 s(≥ 1.08 또는 ≥ 1.10)에서 ΔBA 대리는 +0.009 ~ +0.044입니다(V1에 g·s를 더 줌).
  - **문턱 X는 GSQ 시간 g(0.5 ~ 1.0h)와 native n(0.8 ~ 1.6h)에 따라 4.13 ~ 5.59h로 움직입니다.** 상한 가정으로 X를 잡으면(4.13h) nominal 노드에서 가드가 켜질 수 있습니다. 예: g 0.75 · n 0.8이면 t_g(1) = 4.85h > 4.13h. 그래서 **카드 2는 Av734p20 단계 시간(t_g, g, n) 실측 없이는 문턱을 고정할 수 없습니다.** 실측 방법은 둘입니다. (가) H8 P0 노드 속도로 s 분포만 다시 넣기. 이것으로는 나눔을 알 수 없습니다. (나) 단계 시간 탐침: Av734p20 S10을 400글 가짜 test로 돌려 판독기 · GSQ · native의 s/행을 잼(GPU 약 1h, 추정, 빌드 안 함).
- R47 경계(카드 2)는 H4 그대로 S1 판단입니다.

## 3. 다음 (S1 결정, 기본값 = H8 P0 결과 뒤)
1. H8 P0가 나오면 K1 → K2를 차례로 push합니다(요청서 `req/k1.json` → K1 COMPLETE 뒤 `req/k2.json`, GPU 합 약 0.65h, 칸 1). K2 PASS → `make_ds.py` → 데이터셋 create → H8이 PASS면 `kernel_Av734pftp`, FAIL이면 `kernel_Av734tp` FAST_COMMIT → 제출은 R69 빈 칸에서 S1.
2. K2 FAIL → 카드 3을 닫습니다((a)만 어기고 (b) ≥ 0.9999면 결정 요청).
3. 카드 2: 위 (나) 탐침을 짓기 전에는 내지 않음(기본값).

외부 가중치: 새것 없음. A가 이미 쓰는 `dhruvtibarewal/nlm-l24-adapters` · `-v5`(MIT), `qwen-lm/qwen-3` 8b-base · 14b-base(Apache 2.0)를 같은 코드로 읽기만 함.

삭제함: 없음. 체크포인트 · 캐시를 만들지 않았고, test 임시 폴더는 test가 스스로 지웠습니다.

판정 입력: 카드 3 빌드 · CPU 점검 PASS(test 21/21, make 21/21), GPU 판정은 K2 문턱(max|ΔZtr| ≤ 1e-3, gauss argmax ≥ 0.999, pre · live LP argmax 같음)으로 push 대기. 장부 카드 3 ΔBA 대리 nominal +0.0013 ~ +0.0023(prefetch 노드 +0.0002 ~ +0.0004), s 1.04 ~ 1.10에서 +0.003 ~ +0.011. 카드 2는 단독이면 여유 0.17 ~ 0.22h < 0.25h → 내지 않음, 카드 3과 함께면 OK지만 X 4.13 ~ 5.59h가 g · n 실측 없이는 정해지지 않음.

## 4. 추가: K1 · K2 GPU 실행 (12-13 00:47 ~ 01:36, S1 23:0x 승인 · GPU 합 ≤ 0.8h)
- **슬러그 변경(R45, 두 번).**
  - 23:0x에 낸 K1 `ntl-v21-h11-trpre`가 Kaggle에서 12분 QUEUED였고 그동안 우리 다른 커널은 RUNNING이 아니었습니다. 그래서 같은 바이트로 `trpre2`를 냈습니다(`fa0596c`).
  - `trpre2`의 첫 push는 GPU 세션 2개가 꽉 차서 거절됐습니다. 그 뒤 S1이 `trpre2`를 지우고 probe를 돌렸고, 다시 같은 바이트로 `trpre3`를 냈습니다(`7eec168`). 00:5x부터는 지우기와 새 슬러그를 S1만 다룹니다.
  - 노트북 sha는 내내 `36874c7a…`로 같았습니다. K2 `kernel_sources`와 `make_ds.py`도 슬러그를 따라 고쳤습니다. expq `timeout_h`는 Kaggle 대기를 셈하므로 1.0h로 올렸습니다.
- **K1 `ntl-v21-h11-trpre3`(expq v21_h11_k1-5, 16분 30초) COMPLETE**(`results/k1_summary.json`, `logs/k1_kernel.log`).
  - train 패스: q14v5 438.6 s + fit 9.5 s, q8v5 127.1 s + fit 9.9 s.
  - Ztr 꼴: (2699, 40960) / (2699, 32768).
  - 판: torch 2.11.0+cu130, transformers 5.20.2, Tesla T4.
- **K2 `ntl-v21-h11-trchk`(v21_h11_k2, 20분 20초) == H11 K2 DONE PASS ==**(`results/h11_verdict.json`, `logs/k2_kernel.log`). 문턱(design 1.3, 결과 전) 대비 결과:

| 문턱 | q14v5 | q8v5 |
|---|---|---|
| (a) max\|Ztr_pre − Ztr_live\| ≤ 1e-3 | **0.0** | **0.0** |
| prm 차(mx · sx · W · m · lam) | 모두 0.0 | 모두 0.0 |
| (b) gauss argmax 일치 ≥ 0.999 (live Z / pre Z, 둘 다 pre prm) | **1.0 / 1.0** | **1.0 / 1.0** |
| scores 최대 차 | 0.0 | 0.0 |

  - (c) 가짜 test 72행: pre와 live의 LP 최대 차 0.0, argmax 일치 1.0, submission 바이트 같음. pre 런은 두 판독기 모두 미리 센 값을 썼고(`precomputed train pass + prm used`), MISMATCH · MISSING은 0입니다.
  - **판정: PASS.** 같은 노드에서 비트까지 같았습니다.
  - **아낀 시간(K2 노드 실측): q14v5 467.4 s + q8v5 134.5 s = 602 s = 0.167h.** 장부의 tr 0.148h(속도 b) 가정과 가깝습니다. 같은 72행에서 live 런은 891 s, pre 런은 257 s였습니다.
- **데이터셋 `blkbeansoymilk/ntl-v21-h11-trpre-ds`(비공개, CC0-1.0) ready.**
  - 파일: manifest + prm_q14v5.npz(42.9 MB) + prm_q8v5.npz(34.4 MB). Ztr는 없습니다.
  - prm sha가 manifest와 같습니다(`logs/make_ds.log`).
  - Av734tp · Av734pftp의 `dataset_sources`와 셀 27 TRPRE glob(`trpre_manifest.json`)이 이 데이터셋을 가리킵니다.
- GPU 합: K1 0.275h + K2 0.339h = 0.61h(승인 ≤ 0.8h).
- **남은 것(S1):** H8 P0 판정에 따라 `kernel_Av734pftp`(H8 PASS) 또는 `kernel_Av734tp`(H8 FAIL)를 FAST_COMMIT 하고, 제출을 정합니다.
  - 주의: 채점 노드의 docker 판(torch · transformers)이나 GPU 이름이 K1과 다르면 `GAUSS PRE MISMATCH`를 찍고 live 길로 갑니다. 이 경우 점수는 원판과 같고 시간만 아끼지 못합니다.
  - 채점 로그에서 `precomputed train pass + prm used` 2줄을 확인하세요.
- 장부 고침: 카드 3의 tr 실측은 0.167h입니다(속도 b 가정 0.148h보다 조금 큼). 따라서 카드 3 ΔBA 대리는 위 표의 tr 0.148 줄과 0.297 줄 사이, 0.148 줄 쪽에 가깝습니다. 카드 2는 장부대로 단독으로 내지 않습니다.
- 삭제함: 서버의 `out/v21/H11/kernel_out_k1/trpre/ztr_*.npy`(0.80 GB, Kaggle K1 출력에 남아 있음). 옛 Kaggle 커널 `ntl-v21-h11-trpre`(QUEUED, R45, 00:22, 내가 지움)와 `ntl-v21-h11-trpre2`(S1이 지움).

판정 입력(추가): K2 PASS: max|ΔZtr| 0.0 · 0.0(≤ 1e-3), gauss argmax 1.0 · 1.0(≥ 0.999), pre · live LP · submission 바이트 같음. 아낀 시간 0.167h/런(K2 노드). 데이터셋 ntl-v21-h11-trpre-ds ready, Av734tp/pftp 커밋은 S1.
