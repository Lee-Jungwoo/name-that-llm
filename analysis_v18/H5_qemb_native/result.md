# 실험 v18-H5 결과: 설계만 (학습 안 함)

## 1. 한 줄

**설계만. v17-H1 커널 뒤 Kaggle 주간 한도가 남으면 다시 봄(R26 묶음 대기).** S1 결정(12-08, dispatch ctx_1f2a75a567bf): 기대 +0.000 ~ +0.004(동결 임베딩 + 로지스틱 머리라 공개 native 몫보다 약함)이고, Kaggle 주간 한도는 R4대로 14B 제출 커널(v17-H1 묶음, 약 6h)이 먼저입니다. GPU 0분, 판정 입력 없음.

- 설계 [design.md](design.md) 커밋 c0e7ff3(결과 전). 정의·시간 셈·판정 기준·닫음 기준은 거기 그대로입니다.
- 학습 커널·머리·제출 커널 칸 코드는 CPU smoke까지 해 두었습니다(3장). push·업로드·GPU는 하지 않았습니다.

## 2. 셈 요약 (design.md 3장)

| 항목 | 값 |
|---|---|
| 학습(임베딩 순전파 1회, train 2,699 + 풀 30,000행) | Kaggle T4×2 약 2.65h (나쁜 쪽 2.92h, 2.85h에서 끊음) |
| 머리(5 fold + 곡선 5점) | 서버 CPU 약 0.5 ~ 1.5h (추정) |
| 제출 커널 추가 | +0.44h(4,000행) / +0.59h(6,000행) |
| v17-H1 묶음 합 | 4.34h / 5.98h (나쁜 쪽 7.2h) < 9h. H5 칸은 14B 둘 뒤, 시간 규칙 거짓이면 건너뜀 |
| 닫음 기준 | 단독 OOF < 0.6027(H9 − 0.02) 이면서 nested Δ(대 v 기준) ≤ 0 |

## 3. 준비한 코드 (smoke까지)

| 파일 | 하는 일 |
|---|---|
| `qemb_lib.py` | 지시문 + 지문 383토큰 + EOS 토큰화, 왼쪽 패딩, 마지막 토큰 풀링 + L2, 층별 최대 \|h\|, 예산 A 풀 표본(v12-H6 식), 층화 순서, 로지스틱 머리(C 1.0 고정, 라벨 균형), fold 머리 로그 확률 평균, 제출 커널 시간 규칙 |
| `kernel_emb/ntl-v18-h5-qemb-emb.py` + `make_kernel.py` | Kaggle 학습 커널(G1 넘침·G2 초/행·G3 배치 일치 → train → 풀 조각 2,000행씩, 2.85h 시간 규칙, 이어 하기). `make_kernel.py`가 lib를 인라인하고 메타(우리 풀 데이터셋 + `qwen-lm/qwen-3-embedding/Transformers/8b/1`, 출처 대조)를 만듦 |
| `heads.py` | 서버 CPU: 곡선 5점(풀 0 / 7,500 / 15,000 / 22,500 / 30,000), OOF npz(`ntl_eval.py --readers` 입력), 제출 커널용 머리 npz(fold 0 540행 일치 점검 임베딩 포함) |
| `h5_cell.py` | 제출 커널 칸: 시간 규칙 → 몸통 올림 → 일치 점검(코사인 ≥ 0.999, 1순위 ≥ 0.99) → test 순전파 1회 → fold 머리 5개. 실패·오류면 None(H5 없는 구성) |
| `smoke_cpu.py`, `run_smoke.sh` | CPU smoke (아래) |

라벨 순서는 제출 커널 `LABELS`(= `analysis_v4/oof_v4.npz` labels, 정렬 순서 아님)로 고정했습니다.

### smoke

expq `v18_h5_smoke-2`(1코어, 1분 57초, 최대 RSS 1.80GB) **15/15 PASS**, `== H5 SMOKE 끝 ==`. 로그 `logs/smoke_cpu.log`(앞쪽은 1차 `v18_h5_smoke`: K1 train ids가 pandas 문자열이라 object 배열로 저장돼 `np.load`에서 멈춤 → `U32`로 고쳐 다시 냄).

| 경우 | 결과 |
|---|---|
| K0 커널 폴더(lib 인라인, 출처 대조: 우리 데이터셋 + qwen-lm 모델만) | PASS (165줄 + lib 226줄) |
| S2 지시문 앞(15토큰)·EOS 끝·지문 ≤ 383 | PASS (행 0은 공식 식 "지시문+지문 붙여 토큰화 + EOS"와 같음) |
| S1 왼쪽 패딩 배치 풀링 = 한 행씩 | PASS (최대 차 1.27e-07) |
| S9 층화 순서 앞 7,500행 라벨별 | PASS (416 ~ 417) |
| K1 빌드된 커널 전체(G1~G3, train 2,699, 풀 60행 조각 3개) | PASS |
| K1 예산 A 표본 = v12-H6·R10 | PASS (44,984행, rows_md5 2641cee4a21dfb5094a5f24c784e6b87) |
| K1 train 임베딩 (2699, 64) fp16, ids = train 순서 | PASS |
| S3 이어 하기(조각 건너뜀) / S4 시간 규칙 STOP_H 0 → 풀 0행 | PASS / PASS |
| S5 heads.py OOF (2699, 18) 로그 확률, 곡선 점 0·30·60 / ntl_eval.py가 받음 | PASS / PASS (값은 가짜 모델이라 뜻 없음) |
| S6 h5_cell 시간 거짓 → None / S7 정상 → (30, 18), 일치 코사인 최소 0.99999988 / S8 일치 깨짐 → None | PASS / PASS / PASS |
| S10 시간 규칙: v17-H1 소계 5.39h + 6,000행 → 돎(필요 1.40h, 여유 넣은 값) | PASS |

smoke가 재지 못한 것: 진짜 8B의 fp16 넘침(G1)·초/행(G2)·두 장 나누기 메모리 — Kaggle 학습 커널 첫 15분에 잼(design 4.2).

## 4. 다시 열 때 (R26 묶음 대기)

1. v17-H1 커널 제출 뒤 Kaggle 주간 남은 GPU ≥ 3.5h이면 S1이 다시 정함.
2. `python analysis_v18/H5_qemb_native/make_kernel.py` → expq `kaggle_kernel`(T4×2, timeout 4h) → 출력 받기 → `heads.py` (expq cpu) → `run_eval.sh`(v16-H6 틀, 아직 안 씀) → design 5장 판정.
3. 통과(주 입력 Δ > 0)면 머리 데이터셋 `blkbeansoymilk/ntl-v18-h5-qemb-heads` 업로드 → v17-H1 커널에 `h5_cell` 넣어 다시 push(R16′).

## 5. 삭제함

`out/v18/H5/smoke/` 51M(CPU smoke 산출물: 가짜 모델·커널 폴더·임베딩·머리). 남긴 것 없음(GPU 산출물 없음).
