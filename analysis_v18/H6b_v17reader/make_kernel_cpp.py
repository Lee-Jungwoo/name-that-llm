"""v18-H6b C″ 커널 틀 (design 4.3). push는 하지 않는다(12-10 00:00 KST 전 금지, push는 expq가 함).

Cpp  (C″)  = A(lightningv08 V22) − q14v5(plain·twin·gauss) + 우리 V17H1 fold 3 (ext 칸 w 3.0 = q14v5 plain 가중).
Cppw (C″w) = 대체 틀: C′(A − q25_14 − DeBERTa + H11 fold 1 w 2.0)에서 H11만 V17H1로 (H7 CP_FOLDS·CP_STOP_H 그대로).
v18-H7 make_kernel_cp.py의 조각(infer.py ext 칸 INFER_ANCHOR/INFER_NEW, h7_ext.py, RUN_CELL)을 그대로 쓰고 바꾸는 것:
  - 판독기 스크립트 h6_h11.py → h6b_v17.py, npz /kaggle/temp/h6_h11.npz → /kaggle/temp/h6b_v17.npz
  - MODELS 셀: Cpp는 q14v5 줄 → {"name": "v17h1", "type": "ext", ..., "w": 3.0}, Cppw는 q25_14·deb 두 줄 → v17h1 w 2.0
  - 실행 셀 표시: == H6b CPP V17 READY == / == H6b CPP DEGENERATE (…; do not submit) ==, 상수 CPP_FOLDS·CPP_STOP_H(cpp_time.py 셈)
  - dataset_sources에 우리 데이터셋 둘(H11 토크나이저 파일용 ntl-v15-h11-weights, ntl-v17-h1-weights)
사용: .venv/bin/python -I analysis_v18/H6b_v17reader/make_kernel_cpp.py Cpp|Cppw [원본 폴더] [출력 폴더]
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H6 = ROOT / "analysis_v18/H6_public"
H7 = ROOT / "analysis_v18/H7_beyond73"
sys.path.insert(0, str(H6))
sys.path.insert(0, str(H7))
import make_kernel as mk  # noqa: E402
import make_kernel_cp as cp  # noqa: E402

DATASETS = ["blkbeansoymilk/ntl-v15-h11-weights", "blkbeansoymilk/ntl-v17-h1-weights"]
READER = "h6b_v17.py"
EXT_PATH = "/kaggle/temp/h6b_v17.npz"
Q14_OLD = '''        {"name": "q14v5", "type": "l24", "path": B14, "adapters": AQ14V5, "keep": 27, "layers": LAYERS, "w": 3.0, "bs": 8, "max_len": 384, "twin": 0.35, "gauss": 0.70},
'''
VARIANTS = {
    "Cpp": dict(slug="ntl-v18-h6b-cpp", out=HERE / "kernel_Cpp", w=3.0, folds=3, stop_h=2.17, old=Q14_OLD,
                origin="lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote (version 22), q14v5 replaced by our V17H1 reader",
                what="q14v5 (w 3.0, twin 0.35, gauss 0.70) replaced by our V17H1"),
    "Cppw": dict(slug="ntl-v18-h6b-cppw", out=HERE / "kernel_Cppw", w=cp.CP_W, folds=cp.CP_FOLDS, stop_h=cp.CP_STOP_H, old=cp.MODELS_OLD,
                 origin="lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote (version 22), q25_14 + DeBERTa replaced by our V17H1 reader",
                 what="q25_14 (w 1.0) + deb (w 1.0) replaced by our V17H1"),
}


def models_new(v):
    c = VARIANTS[v]
    return '''        {"name": "v17h1", "type": "ext", "path": %r, "w": %r},   # v18-H6b C″ (ours): %s
''' % (EXT_PATH, c["w"], c["what"])


def run_cell(v):
    c = VARIANTS[v]
    s = cp.RUN_CELL.format(folds=c["folds"], stop_h=c["stop_h"], w=c["w"], ext=EXT_PATH)
    reps = [("# === v18-H7 C′ (our cell): our H11 reader (Qwen3-14B-Base first 27 layers, our 5-fold LoRA), written for infer.py's 'ext' member ===\n",
             f"# === v18-H6b {v} (our cell): our V17H1 reader (Qwen3-14B-Base first 27 layers, our 5-fold LoRA, 2nd epoch), written for infer.py's 'ext' member ===\n"
             f"# (v18-H7 C′ cell with h6_h11.py -> h6b_v17.py; {c['what']})\n", 1),
            ("'h6_h11.py'", repr(READER), 1),
            ("Fails -> infer.py drops the h11 member (C′ degenerate, not submitted).", "Fails -> infer.py drops the v17h1 member (C″ degenerate, not submitted).", 1),
            ("CP_FOLDS", "CPP_FOLDS", None), ("CP_STOP_H", "CPP_STOP_H", None), ("CP_W", "CPP_W", None),
            ("h11=_h7_json.loads", "v17h1=_h7_json.loads", 1),
            ("'H7 C′ base'", "'H6b C″ base'", 1), ("'H7 C′ record'", "'H6b C″ record'", 1),
            ("'== H7 CP H11 READY =='", "'== H6b CPP V17 READY =='", 1),
            ("'== H7 CP DEGENERATE (h11 member will be dropped; do not submit) =='", "'== H6b CPP DEGENERATE (v17h1 member will be dropped; do not submit) =='", 1)]
    for a, b, n in reps:
        assert n is None and s.count(a) > 0 or s.count(a) == n, (a, s.count(a))
        s = s.replace(a, b)
    code = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#"))
    assert "h6_h11" not in code and "H11" not in code, "실행 셀 코드에 H11 이름이 남았습니다."
    return s


def main():
    v = sys.argv[1]
    c = VARIANTS[v]
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else cp.SRC
    dst = Path(sys.argv[3]) if len(sys.argv) > 3 else c["out"]
    meta = json.loads((src / "kernel-metadata.json").read_text())
    nb = json.loads((src / meta["code_file"]).read_text())
    new = {k: x for k, x in meta.items() if k not in ("id_no", "docker_image")}
    new.update(id=f"{mk.OWNER}/{c['slug']}", title=c["slug"], code_file=f"{c['slug']}.ipynb", is_private=True,
               enable_internet=False, enable_gpu=True, machine_shape=meta.get("machine_shape") or "NvidiaTeslaT4")
    for k in mk.SOURCE_KEYS:
        vals = new.get(k) or []
        assert all(str(x).strip() for x in vals), f"빈 slug: {k}"
        new[k] = list(vals)
    new["dataset_sources"] = new["dataset_sources"] + [d for d in DATASETS if d not in new["dataset_sources"]]
    assert any("/14b-base/" in m for m in new["model_sources"]), "Qwen3-14B-Base 모델 입력이 없습니다."
    cells = list(nb["cells"])
    src_of = lambda x: "".join(x["source"]) if isinstance(x["source"], list) else x["source"]  # noqa: E731
    i_inf = [i for i, x in enumerate(cells) if x["cell_type"] == "code" and src_of(x).startswith("%%writefile infer.py")]
    i_mod = [i for i, x in enumerate(cells) if x["cell_type"] == "code" and "MODELS = [" in src_of(x) and "'infer.py'" in src_of(x)]
    assert len(i_inf) == 1 and len(i_mod) == 1, (i_inf, i_mod)
    i_inf, i_mod = i_inf[0], i_mod[0]
    s_inf, s_mod = src_of(cells[i_inf]), src_of(cells[i_mod])
    assert s_inf.count(cp.INFER_ANCHOR) == 1 and s_mod.count(c["old"]) == 1, "원본 판이 다릅니다(고칠 자리 없음)."
    cells[i_inf] = mk.code_cell(s_inf.replace(cp.INFER_ANCHOR, cp.INFER_NEW))
    cells[i_mod] = mk.code_cell(s_mod.replace(c["old"], models_new(v)))
    reader = (HERE / READER).read_text()
    ext = (H7 / "h7_ext.py").read_text()
    add = [mk.code_cell(f"%%writefile {READER}\n" + reader), mk.code_cell("%%writefile h7_ext.py\n" + ext), mk.code_cell(run_cell(v))]
    cells[i_mod:i_mod] = add
    inserted = list(range(i_mod, i_mod + len(add)))
    cells.append(mk.code_cell(mk.END_CELL.format(origin=c["origin"])))
    nb["cells"] = cells
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.ipynb"):
        old.unlink()
    (dst / new["code_file"]).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (dst / "kernel-metadata.json").write_text(json.dumps(new, ensure_ascii=False, indent=2) + "\n")
    rec = dict(variant=v, origin=c["origin"], src=str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
               src_ipynb_sha256=hashlib.sha256((src / meta["code_file"]).read_bytes()).hexdigest(),
               changed_src_cells=[i_inf, i_mod], inserted=inserted, out_cells=len(cells), CPP_W=c["w"], CPP_FOLDS=c["folds"], CPP_STOP_H=c["stop_h"],
               reader=READER, ext_path=EXT_PATH, reader_md5=hashlib.md5(reader.encode()).hexdigest(), h7_ext_md5=hashlib.md5(ext.encode()).hexdigest(),
               dropped_meta=[k for k in ("id_no", "docker_image") if k in meta], n_sources={k: len(new[k]) for k in mk.SOURCE_KEYS})
    (dst / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main()
