"""v18-H6 할 일 1: 공개 노트북 입력의 메타데이터만 조회한다(파일·가중치는 받지 않음).

받은 공개 노트북 메타데이터(out/v18/H6/pull/*/kernel-metadata.json)의 입력 합집합에 대해
- dataset: 제목·라이선스·설명 앞부분(dataset_metadata), 파일 수·크기 합(dataset_list_files, 쪽 넘김)
- kernel 출력: 출력 파일 수·크기 합(kernels_list_files), 상태(kernels_status)
- model: 인스턴스 라이선스·설명(model_instance_get)
을 모아 JSON(원자료)과 TSV를 쓴다. 남의 코드는 실행하지 않는다.

사용: .venv/bin/python analysis_v18/H6_public/survey_sources.py out/v18/H6/pull out/v18/H6/sources.json
"""
import json
import sys
import tempfile
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi


def union_sources(pull_dir):
    src, users = {}, {}
    for f in sorted(Path(pull_dir).glob("*/kernel-metadata.json")):
        m = json.loads(f.read_text())
        for k in ("dataset_sources", "kernel_sources", "model_sources"):
            for s in m.get(k, []):
                if not str(s).strip():
                    continue
                src[(k, s)] = True
                users.setdefault((k, s), []).append(f.parent.name)
    return [(k, s, users[(k, s)]) for (k, s) in sorted(src)]


def g(o, *names):
    for n in names:
        if isinstance(o, dict) and n in o:
            return o[n]
        v = getattr(o, n, None)
        if v is not None:
            return v
    return None


def files_total(lister, ref, max_pages=40):
    n, size, tok, pages = 0, 0, None, 0
    names = []
    while True:
        r = lister(ref, page_token=tok, page_size=200)
        fs = g(r, "files", "_files") or []
        for f in fs:
            n += 1
            b = g(f, "total_bytes", "totalBytes", "size") or 0
            try:
                size += int(b)
            except Exception:
                pass
            if len(names) < 8:
                names.append(str(g(f, "name", "file_name", "fileName")))
        tok = g(r, "next_page_token", "nextPageToken")
        pages += 1
        if not tok or pages >= max_pages:
            break
    return n, size, names, bool(tok)


def main():
    pull_dir, out = sys.argv[1], Path(sys.argv[2])
    api = KaggleApi()
    api.authenticate()
    rows = []
    for k, s, users in union_sources(pull_dir):
        row = {"kind": k, "ref": s, "n_users": len(users)}
        t0 = time.time()
        try:
            if k == "dataset_sources":
                with tempfile.TemporaryDirectory() as td:
                    api.dataset_metadata(s, td)
                    md = json.loads(next(Path(td).glob("*.json")).read_text())
                info = md.get("info", md)
                row["title"] = info.get("title")
                row["licenses"] = [l.get("name") for l in info.get("licenses", [])]
                row["desc"] = (info.get("description") or "")[:1200]
                row["n_files"], row["bytes"], row["names"], row["more"] = files_total(api.dataset_list_files, s)
            elif k == "kernel_sources":
                row["n_files"], row["bytes"], row["names"], row["more"] = files_total(api.kernels_list_files, s)
                try:
                    st = api.kernels_status(s)
                    row["status"] = str(g(st, "status"))
                except Exception as e:  # noqa
                    row["status"] = "err " + repr(e)[:120]
            else:
                inst = api.model_instance_get(s.rsplit("/", 1)[0] if s.count("/") == 4 else s)
                row["licenses"] = [str(g(inst, "license_name", "licenseName"))]
                row["desc"] = str(g(inst, "overview", "usage") or "")[:600]
                row["framework"] = str(g(inst, "framework"))
        except Exception as e:  # noqa
            row["error"] = repr(e)[:300]
        row["sec"] = round(time.time() - t0, 1)
        rows.append(row)
        print(k[:7], s, row.get("bytes"), row.get("licenses"), row.get("status"), row.get("error", ""), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    print("== SURVEY DONE ==", len(rows), "sources")


if __name__ == "__main__":
    main()
