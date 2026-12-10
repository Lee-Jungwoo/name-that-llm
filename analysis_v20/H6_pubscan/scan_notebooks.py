"""v20-H6: 받은 공개 노트북(코드+메타데이터)에서 목록 칸을 뽑는다. 남의 코드는 실행하지 않는다.

뽑는 것: 입력 수(dataset/kernel/model), 첫 마크다운 앞부분, 점수 문구(0.7xx)가 나온 줄을
  - title: 제목
  - md: 마크다운 셀
  - code: 코드 셀 주석·문자열
  - out: 출력(로그) — 실제 실행 결과
로 나눔, 'LB'/'Public'/'leaderboard' 문구가 붙은 줄, 실행 시간(papermill duration 또는 셀 실행 시각 차),
기준 V22(lightningv08) 코드 셀과 같은 셀 수, 바뀐 셀 수.

사용: .venv/bin/python -I analysis_v20/H6_pubscan/scan_notebooks.py out/v20/H6/pull out/v18/H6/pull out/v20/H6/scan.json
"""
import csv
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

SCORE = re.compile(r"(?<![\d.])0\.7[0-9]{2}\d?(?![\d])")
LBW = re.compile(r"\b(LB|PB|Public|public score|leaderboard|Leaderboard|scored|score[sd]? )", re.I)


def src(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def outs(c):
    t = []
    for o in c.get("outputs", []) or []:
        if "text" in o:
            t.append("".join(o["text"]) if isinstance(o["text"], list) else o["text"])
        d = o.get("data", {})
        if "text/plain" in d:
            v = d["text/plain"]
            t.append("".join(v) if isinstance(v, list) else v)
    return "\n".join(t)


def norm(code):
    return hashlib.md5(re.sub(r"\s+", " ", code).strip().encode()).hexdigest()


def load_nb(d):
    meta = json.loads((d / "kernel-metadata.json").read_text())
    f = d / meta.get("code_file", "")
    if not f.exists():
        cands = [p for p in d.iterdir() if p.suffix in (".ipynb", ".py")]
        if not cands:
            return meta, None
        f = cands[0]
    if f.suffix == ".py":
        return meta, {"cells": [{"cell_type": "code", "source": f.read_text(errors="ignore")}], "metadata": {}}
    try:
        return meta, json.loads(f.read_text(errors="ignore"))
    except Exception:
        return meta, None


def dur(nb):
    pm = nb.get("metadata", {}).get("papermill", {})
    if pm.get("duration"):
        return float(pm["duration"]) / 3600
    ts = []
    for c in nb["cells"]:
        ex = c.get("metadata", {}).get("execution", {}) or {}
        for k in ("iopub.execute_input", "shell.execute_reply", "iopub.status.busy", "iopub.status.idle"):
            if ex.get(k):
                try:
                    ts.append(datetime.fromisoformat(ex[k].replace("Z", "+00:00")))
                except Exception:
                    pass
    if len(ts) >= 2:
        return (max(ts) - min(ts)).total_seconds() / 3600
    return None


def base_hashes(ref_dir):
    hs = {}
    for name in ref_dir.iterdir():
        if not name.is_dir():
            continue
        _, nb = load_nb(name)
        if nb is None:
            continue
        hs[name.name] = {norm(src(c)) for c in nb["cells"] if c.get("cell_type") == "code"}
    return hs


def main(pull, ref, out):
    pull, ref = Path(pull), Path(ref)
    bases = base_hashes(ref)
    key_bases = [k for k in bases if k.startswith("v_")]
    lst = {r["ref"]: r for r in csv.DictReader(open(pull.parent / "list_date.csv")) if r.get("ref") and r["ref"] != "ref"}
    res = []
    for d in sorted(pull.iterdir()):
        if not (d / "kernel-metadata.json").exists():
            res.append({"dir": d.name, "error": "pull failed"})
            continue
        meta, nb = load_nb(d)
        r = {"ref": meta["id"], "title": meta.get("title"), "gpu": meta.get("enable_gpu"), "tpu": meta.get("enable_tpu"),
             "n_ds": len([s for s in meta.get("dataset_sources", []) if s.strip()]),
             "n_kn": len([s for s in meta.get("kernel_sources", []) if s.strip()]),
             "n_md": len([s for s in meta.get("model_sources", []) if s.strip()]),
             "empty_src": sum(1 for k in ("dataset_sources", "kernel_sources", "model_sources") for s in meta.get(k, []) if not s.strip()),
             "votes": lst.get(meta["id"], {}).get("totalVotes"), "lastRun": lst.get(meta["id"], {}).get("lastRunTime", "")[:16],
             "dataset_sources": meta.get("dataset_sources", []), "kernel_sources": meta.get("kernel_sources", []),
             "model_sources": meta.get("model_sources", [])}
        r["n_inputs"] = r["n_ds"] + r["n_kn"] + r["n_md"]
        r["title_scores"] = SCORE.findall(meta.get("title", "") + " " + meta["id"].replace("-", "."))
        if nb is None:
            r["error"] = "no notebook"
            res.append(r)
            continue
        cells = nb["cells"]
        md = [src(c) for c in cells if c.get("cell_type") == "markdown"]
        code = [src(c) for c in cells if c.get("cell_type") == "code"]
        out_t = [outs(c) for c in cells if c.get("cell_type") == "code"]
        r["first_md"] = (md[0][:600] if md else "")
        r["n_cells"] = len(code)
        r["has_outputs"] = sum(1 for o in out_t if o.strip())
        r["hours"] = dur(nb)
        r["accel"] = nb.get("metadata", {}).get("kaggle", {}).get("accelerator")

        def hits(texts, lbonly=False):
            h = []
            for t in texts:
                for line in t.splitlines():
                    if SCORE.search(line) and (not lbonly or LBW.search(line)):
                        h.append(line.strip()[:220])
            return h
        r["md_score_lines"] = hits(md)[:25]
        r["md_lb_lines"] = hits(md, True)[:25]
        r["code_lb_lines"] = hits(code, True)[:15]
        r["out_score_lines"] = hits(out_t, True)[:15]
        hs = [norm(c) for c in code]
        sim = {}
        for k in key_bases:
            same = sum(1 for h in hs if h in bases[k])
            sim[k] = [same, len(hs) - same]
        r["vs_base"] = sim
        res.append(r)
    Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(len(res), "notebooks ->", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
