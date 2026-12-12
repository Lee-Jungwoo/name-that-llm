# v20-H19 result: Av734p20 커밋 실행 (LB는 S1 제출 뒤 덧붙임)

- design 커밋 `1a21a92`(결과 전) · 빌드 커밋 `1e891e5`(check_av734 PASS). T1 v20-H19, dispatch ctx_fc6939dedd10.
- 판정 제안: **커밋 PASS, 제출 준비 됨.** LB 판정(design 4장, 결과 전 고정): LB ≥ 0.731 PASS(v21 기준 교체 제안) / ≤ 0.730이면 pool · 입력 한 번 고쳐 다시, 그래도 ≤ 0.730이면 B안 S734p20. 제출은 S1.

## (a) pool 판

- **판 20 (추정)**. 0.734 판의 데이터셋 판 번호는 API로 못 보고, 공개 커밋 로그에 pool 행 수가 없습니다. pool을 읽는 코드가 A와 같고, 같은 코드 + 판 22(Av22c)는 LB 0.629였으므로 0.734 채점은 판 20을 썼다고 봅니다. 그래서 raw(판 22) 판은 짓지 않았습니다. B안은 sanpier 원판 사본 `kernel_S734p20`(빌드 · 요청서 `req/s734p20.json`만, 미제출).

## 커밋 실행

| 항목 | 값 |
|---|---|
| expq job | `v20_h19_av734p20`, 10:30:12 접수 → 칸 나서 push(10:5x) → done, 걸린 시간 5분 18초 |
| 커널 | `blkbeansoymilk/ntl-v20-h19-av734p20` **v1**, 상태 COMPLETE |
| 로그 | `out/v20/H19/kernel_out_Av734p20/ntl-v20-h19-av734p20.log` — `inputs checked: 36 absent: [] \| models missing: []`(10.2s), `H3 Open Pool files: ['/kaggle/input/datasets/blkbeansoymilk/ntl-open-pool-v20/ntl_open_pool.parquet'] rows: [245586] (v20 = 245,586)`(23.5s), Traceback 0, `H3 FAIL` 없음 |
| submission.parquet | FAST_COMMIT CPU 미리보기 3행, 열 `['id', 'model']`(대회 제출 꼴은 라벨 한 열이며 18열 확률이 아님), sha256 `8ec476c35b6824a1dbb7745ec4bc2308cd40d2d4d758e82ef4e69042159dbed3` |
| variant-proof.json | `{"variant": "calibration", "visible_preview": true, "rows": 3, "sha256": "8ec476c3…"}` — **공개 0.734 커밋의 variant-proof sha256과 같음**(같은 미리보기) |
| 노트북 sha256 | `ce234b4f0c5dbdff8400c6dd0e5025daff86963ba466366afbbb81b65bd17992` |

- 브리프 6의 "submission.csv · 18열 확률 합 1 · class LM 실행 줄"은 커밋 로그로 확인할 수 없습니다. 커밋은 FAST_COMMIT 짧은 경로이고, class LM 셀은 `if CLM_ENABLED and not FAST_COMMIT`로 채점 런에서만 돕니다. 대신 노트북 바이트에 CLM 셀이 원본 그대로(`CLM_W 0.5`) 있음을 check_av734 N8로 확인했습니다. 제출 파일 이름은 Av20c와 같이 `submission.parquet`입니다.

## 제출 명령 (S1이 함; 워커는 내지 않음)

- expq 요청서(Av20c 제출과 같은 꼴): `req/submit_av734p20.json` → `.venv/bin/python tools/exp_queue/expq.py submit --file analysis_v20/H19_av734/req/submit_av734p20.json`
- CLI 한 줄 꼴: `kaggle competitions submit -c name-that-llm -k blkbeansoymilk/ntl-v20-h19-av734p20 -v 1 -f submission.parquet -m "v20-H19 Av734p20: private copy of public 0.734 notebook (lightningv08 CLI v46) with Open Pool pinned to v20 (245,586 rows)"`

## 삭제함

- 없음. 받은 소스(`src/`, `src_sanpier/`, `src_out/`)는 노트북 · 메타 · 작은 파일(< 60KB)뿐이라 남김. 커널 출력 `out/v20/H19/kernel_out_Av734p20/`(약 250KB) 남김.

## LB (12-12 18:4x KST, S1)
- 59727891 Av734p20 **Public LB 0.734**(v20 기준 0.729 대비 +0.005). 카드 판정 문턱 ≥ 0.731 → **PASS**.
- S7 32회 문턱(> 0.729)으로 **v21 기준이 됨**: `out/orchestration/spec_v21.md`, `analysis_v21/hypotheses_v21.md`.
