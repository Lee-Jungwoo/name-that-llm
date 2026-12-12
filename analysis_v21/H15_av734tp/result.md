# v21-H15 결과: Av734tp FAST_COMMIT COMPLETE — 제출 대기(S1)

- 2026-12-13 01:3x ~ 01:4x KST. T1 v21-H15 (task task_bc8cd6f9070a, dispatch ctx_d251868e9d61). design `9943d20`(결과 전, LB 문턱 포함).
- 자원: Kaggle T4×2 5분 19초(FAST_COMMIT, expq v21_h15_av734tp), 서버 CPU 수 초, 제출 0.
- 커널: `blkbeansoymilk/ntl-v21-h11-av734tp` **v1**, 노트북 sha `1a7a4139…`. Av734p20에서 셀 3 · 24 · 27만 바뀌었고, 셀 3에는 print 전용 TRPRE env 줄을 더했습니다.

## 확인 (design 3장)

| 항목 | 결과 |
|---|---|
| (1) pool assert(done_marker) | `rows: [245586] (v20 = 245,586)` ✔ |
| (2) 입력 점검 | `inputs checked: 37 absent: [] \| models missing: []` ✔ (`ntl-v21-h11-trpre-ds` 포함) |
| (3) TRPRE env | `{'torch': '2.11.0+cu130', 'transformers': '5.20.2', 'gpu': 'Tesla T4'} \| match: {'q14v5': True, 'q8v5': True}`, manifest = `/kaggle/input/datasets/blkbeansoymilk/ntl-v21-h11-trpre-ds/trpre_manifest.json` ✔ |
| (4) 산출물 | `submission.parquet`, `variant-proof.json`(visible_preview true, rows 3) ✔ |
| stderr | 디버거 · nbconvert 경고 18줄뿐, Traceback 없음 |

- `precomputed train pass + prm used` 2줄은 FAST_COMMIT 로그에 나오지 않습니다. 셀 27이 `if not FAST_COMMIT:` 안에 있고, 채점 rerun 로그는 보이지 않기 때문입니다. 그 대신 (3)에서 키의 환경 부분(이미지 판 · GPU)이 K1과 같음을 확인했습니다. 키의 나머지 부분(코드 sha · spec · train.csv)이 같다는 것은 K2(같은 infer.py · 같은 MODELS)에서 이미 확인했습니다. 따라서 채점 rerun이 커밋한 버전의 환경으로 돈다면 미리 센 길을 탑니다(추정). 키가 어긋나더라도 live 길로 가므로 점수는 Av734p20과 같은 꼴입니다.
- 로그: `logs/av734tp_kernel.log`, `logs/variant-proof.json`.

## 다음 (S1)
- 제출 요청서: **`analysis_v21/H15_av734tp/req/submit_av734tp.json`**(expq.validate 0, s1_decision true, 커널 v1). `.venv/bin/python tools/exp_queue/expq.py submit --file analysis_v21/H15_av734tp/req/submit_av734tp.json`
- LB 판정(design 2장, 결과 전 고정): **≥ 0.735 → 기준 교체(v22) · 0.733 ~ 0.734 → 묶음(같은 꼴, 런 시간만 아낌) · ≤ 0.732 → 닫음.**

삭제함: 없음(`out/v21/H15/kernel_out_Av734tp` 약 3 MB는 남김).

판정 입력: Av734tp FAST_COMMIT COMPLETE(pool 245,586 assert · 입력 37 모두 · TRPRE env match q14v5 · q8v5 True). LB는 제출 뒤 위 문턱으로 판정합니다.
