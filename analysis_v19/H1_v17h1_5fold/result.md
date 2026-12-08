# v19-H1 결과: V17H1 test 평균 fold 0·1·2 → fold 0~4 (학습 없음)

design.md 커밋 12c0814(결과 로그보다 먼저). 커널 `blkbeansoymilk/ntl-v19-h1-s2` **v1** (expq `v19_h1_commit_s2`, 12-09 01:49 push → 02:29 done, 40분 18초). 로그 원문 `out/v19/H1/kernel_out/ntl-v19-h1-s2.log`.

## 판정 제안
- **커밋 실행 점검(design 7.1) 여섯 개 모두 통과 → 제출 준비 끝.** OOF는 정의상 기준과 같아(SK Δ 0) LB 띠로 S1이 판정합니다.
- 판정 입력: `제출 준비: ntl-v19-h1-s2 v1, V17H1 fold [0,1,2,3,4] 건너뜀 0, fp16 일치 0.9944, 커널 OOF SK 0.690186 (기대 0.690186, 차이 최대 0.000371), 숨은 test 5 fold 예상 2.45~3.43h (< 8.0h)`
- LB 띠(lb_calibration.md, 결과 전 S1): > 0.659면 v20 출발점, ≥ 0.670 확실, ≤ 0.648 멈춤 신호, 0.649~0.659 잡음 안. SD 0.0054(추정).

## 점검 (design 7.1, 로그 그대로)
| # | 기준 | 결과 |
|---|---|---|
| 1 | `== H3S DONE ==`, FAIL·Traceback 없음, submission | `== H3S DONE ==` (2210초); `Traceback`·`FAIL ==` 0줄; submission.parquet (3, 2) 열 `id, model` = k3과 같음, md5 61550c31… |
| 2 | fp16 일치 ≥ 0.98, 0 행 0, NaN 0 | `단위 0 fold 0 540행 187.2초 (0.3467초/행) BA 0.6463 (bf16 OOF 0.6463) \| 1순위 일치 0.9944 (다른 행 3), 로짓 최대 차이 0.3845, 0으로 바꾼 행 0 \| 은닉 상태 NaN·inf 0` |
| 3 | k = 5, fold 0~4 끝냄 | `남은 시간 7.17시간, 단위별 들어가는 fold {0: 22685} → fold 수 k = 5 (최소 1) → 14B(V17H1) 씀, fold [0, 1, 2, 3, 4]`; `끝낸 fold [0, 1, 2, 3, 4], 건너뜀 0개, 뺌 []` |
| 4 | fold 3·4 md5 = 올리기 전 값 | fold3 `21c28250499eb31178b4ea7b6cb46825`, fold4 `1d85183275bf988acf3e87b2be7f5d23` = `out/v17/H1/v17ds_md5.txt` (fold0~2도 k3과 같음) |
| 5 | 커널 OOF SK 0.690186, 차이 ≤ 0.0005 | `blend 0.682038 / gate 0.685374 / sk_nox 0.684631 / gate_x 0.691665 (기대 0.692036) / sk 0.690186 (기대 0.690186) \| 차이 최대 0.000371 (맞음, 허용 0.0005)` — k3과 같은 값(fold 수로 안 바뀜, 예상대로) |
| 6 | 숨은 test 예상 < 8.0h | 커널 줄: V17H1 fold 5개 4,000행 1.93h / 6,000행 2.89h; 판독기 합(H9 5 + V17H1 5) 2.44 / 3.65h + n-gram·DeBERTa·X 약 0.8h = **약 3.2 / 4.5h**(추정) < 8.0h |

- 커널 로그의 `숨은 test fold 3개(R22) 예상` 이름표는 k3 문구 그대로입니다. 값은 상한 5로 계산된 5 fold 값입니다(1.93 / 2.89h).
- 숨은 test 시간(k3 실측 기반, 추정): k3 채점 1.68~2.27h + fold 2개 × N행 × 0.3467초/행 → 4,000행 **2.45~3.04h**, 6,000행 **2.84~3.43h**. 이번 검증 속도 0.3467초/행은 k3 0.3109보다 11% 느립니다(같은 코드, T4 개체 차이로 봄, 추정).

## test 로짓 비교 (공개 3행, `h7_h17_test_logits.npz`)
- `fold_k` k3 `[0 1 2]` → 이번 `[0 1 2 3 4]`, `h17_folds` 모양 (5, 3, 18).
- fold 0~2 로짓은 k3과 **비트 단위로 같음**(최대 차이 0.0). `h17_test` = 5 fold 평균(차이 0.0).
- 5 fold 평균 − 3 fold 평균 로짓 최대 차이 0.476, 1순위는 3행 모두 같음. submission 3행 라벨도 k3과 같음.

## 진행 기록
- 12-08 19:27 `ntl-v19-h1-s` v1 push(expq `v19_h1_commit`) → QUEUED. 20:05 입력 없는 T4 탐침 `ntl-v19h1-probe-t4`도 QUEUED.
- 12-09 01:42 S1 지시로 둘 다 `kernels delete`, expq cancel → 01:47 탐침 `ntl-v19h1-probe-t4b` push, 01:48 COMPLETE(1분) → 01:49 `ntl-v19-h1-s2` push, 바로 RUNNING.
- QUEUED 6시간: 계정의 QUEUED 커널 둘이 GPU 동시 2자리를 차지해 서로 막은 것으로 봅니다(추정; 둘 다 지운 뒤 탐침 1분, 본 커널 바로 RUNNING).
- Kaggle GPU 사용: 커밋 실행 1번(약 37분, T4×2). 승인 2번 가운데 1번이 실제 실행(첫 push는 돌지 않고 지움). 따로 Kaggle smoke 실행은 하지 않았습니다(design 5.3).

## 삭제함
- Kaggle: QUEUED 커널 `ntl-v19-h1-s`, 탐침 `ntl-v19h1-probe-t4`·`ntl-v19h1-probe-t4b` (kernels delete). 로컬 smoke 산출물: `analysis_v19/H1_v17h1_5fold/kernel/kernel_s/__pycache__` (py_compile, 수 KB, 바로 지움). 체크포인트·캐시 없음.
- 남김: 커널 출력 `out/v19/H1/kernel_out/` 1.9M(submission·로짓·보고·로그), 커널 `ntl-v19-h1-s2`(제출 대상).
