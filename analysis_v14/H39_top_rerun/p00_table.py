"""v14-H39 P0-0 표 만들기: survey json + 버전 tsv + 목록 + 입력 메타데이터 -> out/v14/H39/p00_table.md

사용: .venv/bin/python -I analysis_v14/H39_top_rerun/p00_table.py out/v14/H39
"""
import csv
import io
import json
import sys
from pathlib import Path


def load_list(p):
    votes = {}
    for line in Path(p).read_text().splitlines():
        if line.startswith("ref,") or line.startswith("#") or "/" not in line.split(",")[0]:
            continue
        try:
            row = next(csv.reader(io.StringIO(line)))
        except StopIteration:
            continue
        if len(row) >= 5:
            votes.setdefault(row[0], (row[3][:16], row[4]))
    return votes


def ds_info(root, ref):
    d = root / "meta" / "ds" / ref.replace("/", "__")
    try:
        lic = [l["name"] for l in json.loads((d / "dataset-metadata.json").read_text())["info"]["licenses"]]
    except Exception:  # noqa: BLE001
        lic = ["미확인"]
    size, partial = 0, False
    try:
        txt = (d / "files.txt").read_text()
        partial = "Next Page Token" in txt
        for line in txt.splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[-3].isdigit():
                size += int(parts[-3])
    except Exception:  # noqa: BLE001
        pass
    return lic, size, partial


def main():
    root = Path(sys.argv[1])
    rows = json.loads((root / "p00_survey.json").read_text())
    vers = {}
    for line in (root / "p00_versions.tsv").read_text().splitlines()[1:]:
        f = line.split("\t")
        vers[f[0]] = f[1]
    lst = load_list(root / "p00_list.txt")
    out = ["# v14-H39 P0-0 표 (자동 생성, p00_table.py)", "",
           "| ref | 주장 점수(제목/첫 셀) | 지금 버전 | 투표 | 마지막 실행 | 입력 ds/k/m | 빈 슬러그 | GLM 조각 입력 | 가속기·인터넷 | 출력 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ref = r["ref"]
        empt = sum(1 for s in r["dataset_sources"] + r["kernel_sources"] + r["model_sources"] if not s.strip())
        dele = [s for s in r["kernel_sources"] if s.startswith("deleted/")]
        glm = [s.split("/")[0] for s in r["dataset_sources"] if "iq3xxs" in s]
        lr, vt = lst.get(ref, ("?", "?"))
        out.append(f"| {ref} | {r['claimed']} | v{vers.get(ref, '?')} | {vt} | {lr} | "
                   f"{r['n_dataset']}/{r['n_kernel']}/{r['n_model']} | {empt}{' + ' + ','.join(dele) if dele else ''} | "
                   f"{','.join(sorted(set(glm))) or '-'} | {r['machine_shape']}, net {r['enable_internet']} | "
                   f"{','.join(r['submission_names'])} |")
    # 입력 데이터셋 표
    allds = sorted({s for r in rows for s in r["dataset_sources"] if s.strip()})
    out += ["", "## 입력 데이터셋 (조사한 노트북 전체의 합집합)", "",
            "| 데이터셋 | 라이선스 | 파일 크기 합(GB) |", "|---|---|---|"]
    for s in allds:
        lic, size, partial = ds_info(root, s)
        out.append(f"| {s} | {', '.join(lic)} | {size / 1e9:.2f}{' (첫 페이지만)' if partial else ''} |")
    (root / "p00_table.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
