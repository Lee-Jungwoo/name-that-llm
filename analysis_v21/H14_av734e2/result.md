# v21-H14 result: Av734e2 커밋 PASS, 제출 준비 됨 (LB는 S1 제출 뒤 덧붙임)

- design `ab6bcba`(결과 전, LB 문턱) · 빌드 `5487bca`(check PASS) · R70 새 슬러그 `58cac0b`. T1 v21-H14, dispatch ctx_2e6c8cd95fa5. 근거 카드 v21-H9 E2(2db3f8c).
- **LB 판정(결과 전 고정)**: ≥ 0.736 채택 · 0.733 ~ 0.735 묶음 · ≤ 0.732 닫음. 제출은 S1(R67, R47 예외 안 엶).

## 커밋 실행

| 항목 | 값 |
|---|---|
| 첫 판 | `ntl-v21-h14-av734e2` v1: 23:55 push → Kaggle QUEUED가 이어짐 → expq `v21_h14_av734e2` failed(제 timeout_h 0.3이 Kaggle 대기까지 셈) → S1 R70 probe(qprobe4 00:37 push · 00:39 COMPLETE) 뒤 S1이 v1 지움 |
| 새 슬러그 | `blkbeansoymilk/ntl-v21-h14-av734e2b` **v1**, 노트북 바이트 그대로(sha256 `015591fb…`), expq `v21_h14_av734e2b` 00:39 접수 → 00:40 push → done(5분 17초) |
| 로그 | `out/v21/H14/kernel_out_Av734e2b/ntl-v21-h14-av734e2b.log`: `inputs checked: 36 absent: [] \| models missing: []`, `H3 Open Pool files: [...ntl-open-pool-v20/ntl_open_pool.parquet] rows: [245586]`, **`E2 selftest ok {'groups': 1, 'rows': 2, 'changed': 1}`**, Traceback 0 |
| 출력 infer.py | e2_assign 2곳(정의 · write_pred 안) — 패치가 실린 판 |
| submission.parquet | FAST_COMMIT 미리보기 3행, 열 `['id', 'model']`, sha256 `8ec476c3…` = Av734p20 커밋 미리보기와 같음(E2는 채점 런에서만 돎) |

- CPU 점검(check_av734e2, 두 슬러그 모두 PASS): Av734p20과 차이 = infer.py 지정 세 줄 + 새 셀 하나, FINAL_LOGITS 그대로, 메타는 id · title · code_file만; 가짜 test에서 겹침 없음 · 묶음 없음 · Gte 없음 → OUT 바이트 그대로, 겹침 → 묶음 안 라벨 모두 다름(최대 합).

## 제출 명령 (S1이 함)

- expq 요청서: `analysis_v21/H14_av734e2/req/submit_av734e2b.json`(validate 오류 0) → `.venv/bin/python tools/exp_queue/expq.py submit --file analysis_v21/H14_av734e2/req/submit_av734e2b.json`
- CLI 한 줄 꼴: `kaggle competitions submit -c name-that-llm -k blkbeansoymilk/ntl-v21-h14-av734e2b -v 1 -f submission.parquet -m "v21-H14 Av734e2: Av734p20 (public 0.734 copy, Open Pool v20) + E2 no repeated label inside a recovered prompt group (Hungarian on duplicate groups only)"`

## 삭제함

- 없음(커널 출력 약 250KB 남김). Kaggle 쪽 첫 판 v1은 S1이 지움.
