"""survey_sources.py가 쓴 JSON을 sources.md 부록 표(마크다운)로 바꾼다.

사용: .venv/bin/python analysis_v18/H6_public/sources_table.py out/v18/H6/sources.json
"""
import json
import sys

KIND = {"dataset_sources": "데이터셋", "kernel_sources": "커널 출력", "model_sources": "모델"}
rows = json.load(open(sys.argv[1]))
print("| 종류 | slug | 쓰는 판 수(받은 15판 = 최신 12 + 지정 버전 3 중) | 파일 수 | 크기 GB | 라이선스 | 비고 |")
print("|---|---|---|---|---|---|---|")
tot = 0
for r in rows:
    b = r.get("bytes")
    gb = "" if r["kind"] != "dataset_sources" or b is None else f"{b / 1e9:.2f}"
    if gb:
        tot += b
    lic = ", ".join(x for x in (r.get("licenses") or []) if x) or ""
    note = r.get("error", "") or (r.get("status") or "").replace("KernelWorkerStatus.", "")
    print(f"| {KIND[r['kind']]} | `{r['ref']}` | {r['n_users']} | {r.get('n_files', '')} | {gb} | {lic} | {note} |")
print(f"\n데이터셋 크기 합 {tot / 1e9:.1f} GB (GLM 조각 원본·mirror2 둘 다 센 값; 한 노트북은 둘 중 하나만 씀). 커널 출력 크기는 API가 주지 않아 비움.")
