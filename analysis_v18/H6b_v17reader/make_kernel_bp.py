"""v18-H6b B′ 커널 틀 (design 4.2). push는 하지 않는다(12-10 00:00 KST 전 금지, push는 expq가 함).

B′ = v18-H6 B에서 우리 판독기만 H11 → V17H1. H6 make_kernel.py의 B 만들기를 그대로 따르고 셋만 바꾼다:
  1) %%writefile h6b_v17.py (make_v17_reader.py 출력) — B의 %%writefile h6_h11.py 자리
  2) 실행 셀 = H6 B_RUN_CELL 원문에서 스크립트 이름 'h6_h11.py' → 'h6b_v17.py', npz '/kaggle/temp/h6_h11.npz' → '/kaggle/temp/h6b_v17.npz',
     머리 주석 한 줄. 상수(w 0.10, fold 3, 7.3h)·섞기(h6_mix.py)·표시(== H6 B DONE == / SKIPPED)는 그대로.
  3) dataset_sources에 우리 데이터셋 둘: ntl-v15-h11-weights(V17H1 학습 토크나이저 = H11 파일 두 개), ntl-v17-h1-weights(V17H1 어댑터 5·OOF).
사용: .venv/bin/python -I analysis_v18/H6b_v17reader/make_kernel_bp.py [원본 폴더] [출력 폴더]
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H6 = ROOT / "analysis_v18/H6_public"
sys.path.insert(0, str(H6))
import make_kernel as mk  # noqa: E402  (v18-H6: VARIANTS, B_RUN_CELL, END_CELL, code_cell, 상수)

SLUG = "ntl-v18-h6b-bp"
OUT = HERE / "kernel_Bp"
ORIGIN = "lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote (version 22) + our V17H1 reader"
DATASETS = ["blkbeansoymilk/ntl-v15-h11-weights", "blkbeansoymilk/ntl-v17-h1-weights"]
READER = "h6b_v17.py"
NPZ = "/kaggle/temp/h6b_v17.npz"
RUN_HEAD_OLD = "# === v18-H6 B (our cell): our H11 reader (Qwen3-14B-Base first 27 layers, our 5-fold LoRA) mixed into the stage-1 final logits ===\n"
RUN_HEAD_NEW = ("# === v18-H6b B′ (our cell): our V17H1 reader (Qwen3-14B-Base first 27 layers, our 5-fold LoRA, 2nd epoch) mixed into the stage-1 final logits ===\n"
                "# (v18-H6 B cell with the reader script h6_h11.py -> h6b_v17.py; same weight, folds, time guard, mixing)\n")


def run_cell():
    c = mk.B_RUN_CELL.format(w=mk.B_W, max_folds=mk.B_MAX_FOLDS, stop_h=mk.B_STOP_H)
    for a, b, n in ((RUN_HEAD_OLD, RUN_HEAD_NEW, 1), ("'h6_h11.py'", repr(READER), 2), ("'/kaggle/temp/h6_h11.npz'", repr(NPZ), 1)):
        assert c.count(a) == n, (a, c.count(a))
        c = c.replace(a, b)
    code = "\n".join(l for l in c.splitlines() if not l.lstrip().startswith("#"))
    assert "h6_h11" not in code, "실행 셀 코드에 H11 스크립트·npz 이름이 남았습니다."
    return c


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else mk.VARIANTS["B"]["src"]
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    meta = json.loads((src / "kernel-metadata.json").read_text())
    nb = json.loads((src / meta["code_file"]).read_text())
    new = {k: v for k, v in meta.items() if k not in ("id_no", "docker_image")}
    new.update(id=f"{mk.OWNER}/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", is_private=True,
               enable_internet=False, enable_gpu=True, machine_shape=meta.get("machine_shape") or "NvidiaTeslaT4")
    for k in mk.SOURCE_KEYS:
        vals = new.get(k) or []
        assert all(str(x).strip() for x in vals), f"빈 slug: {k}"
        new[k] = list(vals)
    new["dataset_sources"] = new["dataset_sources"] + [d for d in DATASETS if d not in new["dataset_sources"]]
    assert any("/14b-base/" in m for m in new["model_sources"]), "Qwen3-14B-Base 모델 입력이 없습니다."
    cells = list(nb["cells"])
    pos = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "V1_ENABLED" in "".join(c["source"]))
    reader = (HERE / READER).read_text()
    mix = (H6 / "h6_mix.py").read_text()
    add = [mk.code_cell(f"%%writefile {READER}\n" + reader), mk.code_cell("%%writefile h6_mix.py\n" + mix), mk.code_cell(run_cell())]
    cells[pos:pos] = add
    inserted = list(range(pos, pos + len(add)))
    cells.append(mk.code_cell(mk.END_CELL.format(origin=ORIGIN)))
    nb["cells"] = cells
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.ipynb"):
        old.unlink()
    (dst / new["code_file"]).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (dst / "kernel-metadata.json").write_text(json.dumps(new, ensure_ascii=False, indent=2) + "\n")
    rec = dict(variant="Bp", origin=ORIGIN, src=str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
               src_ipynb_sha256=hashlib.sha256((src / meta["code_file"]).read_bytes()).hexdigest(), src_cells=len(cells) - 1 - len(inserted),
               out_cells=len(cells), inserted=inserted, dropped_meta=[k for k in ("id_no", "docker_image") if k in meta],
               B_W=mk.B_W, B_MAX_FOLDS=mk.B_MAX_FOLDS, B_STOP_H=mk.B_STOP_H, reader=READER, npz=NPZ,
               reader_md5=hashlib.md5(reader.encode()).hexdigest(), h6_mix_md5=hashlib.md5(mix.encode()).hexdigest(),
               n_sources={k: len(new[k]) for k in mk.SOURCE_KEYS})
    (dst / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main()
