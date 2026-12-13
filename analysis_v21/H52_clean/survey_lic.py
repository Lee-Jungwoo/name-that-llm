"""v21-H52 할 일 1: A(Av734p20) kernel-metadata 입력의 라이선스 표기를 지금 다시 조회(메타만, 파일 안 받음).

사용: .venv/bin/python analysis_v21/H52_clean/survey_lic.py <kernel-metadata.json> <out.json>
"""
import json, sys, tempfile, time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi


def g(o, *names):
    for n in names:
        if isinstance(o, dict) and n in o:
            return o[n]
        v = getattr(o, n, None)
        if v is not None:
            return v
    return None


def main():
    meta = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    api = KaggleApi(); api.authenticate()
    rows = []
    for k in ("dataset_sources", "kernel_sources", "model_sources"):
        for s in meta.get(k, []):
            row = {"kind": k, "ref": s}
            try:
                if k == "dataset_sources":
                    with tempfile.TemporaryDirectory() as td:
                        api.dataset_metadata(s, td)
                        md = json.loads(next(Path(td).glob("*.json")).read_text())
                    info = md.get("info", md)
                    row["title"] = info.get("title")
                    row["licenses"] = [l.get("name") for l in info.get("licenses", [])]
                    row["desc"] = info.get("description") or ""
                    row["subtitle"] = info.get("subtitle")
                elif k == "kernel_sources":
                    with tempfile.TemporaryDirectory() as td:
                        api.kernels_pull(s, td, metadata=True)
                        km = json.loads((Path(td) / "kernel-metadata.json").read_text())
                    row["title"] = km.get("title")
                    row["licenses"] = ["(kernel: Kaggle notebook, license field not in API)"]
                    row["is_private"] = km.get("is_private")
                else:
                    inst = api.model_instance_get(s.rsplit("/", 1)[0] if s.count("/") == 4 else s)
                    row["licenses"] = [str(g(inst, "license_name", "licenseName"))]
                    row["desc"] = str(g(inst, "overview") or "") + "\n--usage--\n" + str(g(inst, "usage") or "")[:2000]
            except Exception as e:  # noqa
                row["error"] = repr(e)[:300]
            rows.append(row)
            print(k[:7], s, row.get("licenses"), row.get("error", ""), flush=True)
            time.sleep(0.3)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    print("== SURVEY DONE ==", len(rows))


if __name__ == "__main__":
    main()
