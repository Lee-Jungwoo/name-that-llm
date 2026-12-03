"""v14-H39 P0-0 조사: pull 받은 공개 노트북(노트북+메타데이터만)을 정리해 표로 낸다.

사용: .venv/bin/python -I analysis_v14/H39_top_rerun/p00_survey.py out/v14/H39/pull out/v14/H39/p00_survey.json
남의 노트북은 읽기만 한다(실행하지 않음). 출력은 out/ 아래(커밋 안 함).
"""
import json
import re
import sys
from pathlib import Path

KEYS_SAVE = ["to_parquet", "np.save", "torch.save", "save_pretrained", "/kaggle/working"]
SUBMIT_PAT = re.compile(r"submission\.(csv|parquet)")
SCORE_PAT = re.compile(r"(?<![\d.])0[.\-]?(6\d\d|7\d\d)(?!\d)")
TIME_PAT = re.compile(r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hours|min|mins|minutes)\b", re.I)
FORK_PAT = re.compile(r"(forked from|fork of|based on|credit|credits|adapted from)[^\n]{0,160}", re.I)
TESTLABEL_PAT = re.compile(r"test[^\n]{0,40}\[['\"](model|label)['\"]\]|solution\.csv|test_labels", re.I)


def src(cell):
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def survey(d: Path):
    meta = json.loads((d / "kernel-metadata.json").read_text())
    nb_path = d / meta["code_file"]
    nb = json.loads(nb_path.read_text())
    cells = nb["cells"]
    code = [src(c) for c in cells if c["cell_type"] == "code"]
    md = [src(c) for c in cells if c["cell_type"] == "markdown"]
    alltext = "\n".join(src(c) for c in cells)
    codetext = "\n".join(code)
    first_md = next((m for m in md if m.strip()), "")[:600]
    m = SCORE_PAT.search(meta.get("title", ""))
    claimed = f"0.{m.group(1)}" if m else None
    if claimed is None:
        m2 = SCORE_PAT.search(first_md)
        claimed = f"0.{m2.group(1)} (본문)" if m2 else None
    sub_hits = sorted(set(m.group(0) for m in SUBMIT_PAT.finditer(codetext)))
    save_hits = {k: codetext.count(k) for k in KEYS_SAVE if k in codetext}
    times = [m.group(0) for m in TIME_PAT.finditer(alltext)][:12]
    forks = [m.group(0)[:160] for m in FORK_PAT.finditer(alltext)][:5]
    testlab = [m.group(0) for m in TESTLABEL_PAT.finditer(codetext)][:5]
    return {
        "ref": meta["id"],
        "title": meta.get("title"),
        "claimed": claimed,
        "is_private": meta.get("is_private"),
        "enable_gpu": meta.get("enable_gpu"),
        "enable_internet": meta.get("enable_internet"),
        "machine_shape": meta.get("machine_shape"),
        "docker_image": meta.get("docker_image"),
        "n_dataset": len(meta.get("dataset_sources", [])),
        "n_kernel": len(meta.get("kernel_sources", [])),
        "n_model": len(meta.get("model_sources", [])),
        "dataset_sources": meta.get("dataset_sources", []),
        "kernel_sources": meta.get("kernel_sources", []),
        "model_sources": meta.get("model_sources", []),
        "competition_sources": meta.get("competition_sources", []),
        "n_cells": len(cells),
        "n_code": len(code),
        "first_md": first_md,
        "submission_names": sub_hits,
        "save_hits": save_hits,
        "time_mentions": times,
        "fork_mentions": forks,
        "test_label_hits": testlab,
        "license_mentions": re.findall(r"(?i)(apache[^\n]{0,30}|mit license|cc[- ]by[^\n]{0,20}|cc0)", alltext)[:5],
    }


def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            rows.append(survey(d))
        except Exception as e:  # noqa: BLE001
            rows.append({"ref": d.name, "error": repr(e)})
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    for r in rows:
        print(r.get("ref"), "|", r.get("claimed"), "| gpu", r.get("enable_gpu"), r.get("machine_shape"),
              "| net", r.get("enable_internet"), "| ds/k/m", r.get("n_dataset"), r.get("n_kernel"), r.get("n_model"),
              "| sub", r.get("submission_names"), "| testlab", r.get("test_label_hits"))


if __name__ == "__main__":
    main()
