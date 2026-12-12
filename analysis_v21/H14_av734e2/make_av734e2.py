"""v21-H14: build kernel_Av734e2 = kernel_Av734p20 (v20-H19, LB 0.734) + the E2 step (design.md ab6bcba), and its expq request.

Changes, nothing else:
  1. cell 24 (%%writefile infer.py): e2_assign() before write_pred; write_pred(pred, tag, S=None) applies it on Gte and saves Gte to
     /kaggle/temp/e2_gte.npy; the two calls pass their scores (decide_scores(P) / log native probs). save_final_logits untouched.
  2. one new code cell right after the post-processing cell (residual · typography, "Starting Apex Grandmaster V2 Post-Processing Stage"):
     same rule on the final labels with cell-34 P_final; FAST_COMMIT runs a synthetic selftest instead ("E2 selftest ok").
  3. kernel-metadata: id / title / code_file only (inputs identical, private, T4).

Use: .venv/bin/python -I analysis_v21/H14_av734e2/make_av734e2.py   (log: logs/make_av734e2.log)
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

BASE = ROOT / "analysis_v20/H19_av734/kernel_Av734p20"
OWNER = "blkbeansoymilk"
SLUG = "ntl-v21-h14-av734e2b"   # R70 새 슬러그(00:40 S1), 노트북 바이트 그대로
JOB = "v21_h14_av734e2b"
REQUESTER = dict(requester_name="T1 v21-H14", requester_dispatch="ctx_2e6c8cd95fa5")
DONE = "rows: [245586] (v20 = 245,586)"
POST_MARK = "Starting Apex Grandmaster V2 Post-Processing Stage"

E2_FN = '''def e2_assign(pred, S, G):
    """ours (v21-H14 E2): no repeated label inside one recovered prompt group of 2..18 rows.
    Only groups with a repeated label change. Each row's current label is lifted to its row maximum, so a group
    without repeats keeps its labels; in a group with repeats the rows that are cheapest to move are moved."""
    from scipy.optimize import linear_sum_assignment
    pred = np.asarray(pred).astype(int).copy(); S = np.asarray(S, dtype=np.float64); G = np.asarray(G)
    assert S.ndim == 2 and S.shape[0] == len(pred) == len(G)
    info = dict(groups=0, rows=0, changed=0)
    for g in np.unique(G):
        rows = np.flatnonzero(G == g)
        if len(rows) < 2 or len(rows) > S.shape[1] or len(np.unique(pred[rows])) == len(rows):
            continue
        T = np.where(np.isfinite(S[rows]), S[rows], -1e9)
        T[np.arange(len(rows)), pred[rows]] = T.max(1) + 1e-6
        ri, ci = linear_sum_assignment(-T)
        new = pred[rows].copy(); new[ri] = ci
        info['groups'] += 1; info['rows'] += len(rows); info['changed'] += int((new != pred[rows]).sum())
        pred[rows] = new
    return pred, info
'''

INFER_PATCHES = [
    ("def write_pred(pred, tag):\n    sub = pd.DataFrame(",
     E2_FN + "\n\ndef write_pred(pred, tag, S=None):\n"
     "    if S is not None:   # ours (v21-H14 E2)\n"
     "        try:\n"
     "            os.makedirs('/kaggle/temp', exist_ok=True); np.save('/kaggle/temp/e2_gte.npy', np.asarray(Gte))\n"
     "            pred, _e2 = e2_assign(pred, S, Gte)\n"
     "            log('E2 groups (infer.py)', _e2)\n"
     "        except Exception as _e:\n"
     "            log('E2 SKIPPED (infer.py):', repr(_e))\n"
     "    sub = pd.DataFrame("),
    ("    write_pred(decide(P), tag)\n", "    write_pred(decide(P), tag, decide_scores(P))\n"),
    ("            write_pred(probs.argmax(1), 'final blend with native q8')\n",
     "            write_pred(probs.argmax(1), 'final blend with native q8', np.log(np.maximum(probs, 1e-15)))\n"),
]

NEW_CELL = '''# ours (v21-H14 E2): no repeated label inside one recovered prompt group (infer.py Gte), on the final labels after post-processing
import numpy as np
import pandas as pd
''' + E2_FN + '''

if FAST_COMMIT:
    _p = np.array([0, 0, 1, 2, 2])
    _S = np.log(np.array([[.6, .3, .1], [.5, .1, .4], [.1, .8, .1], [.2, .2, .6], [.3, .3, .4]]))
    _n, _i = e2_assign(_p, _S, np.array([0, 0, 1, 1, 2]))
    assert _n.tolist() == [0, 2, 1, 2, 2] and _i == dict(groups=1, rows=2, changed=1), (_n, _i)
    print('E2 selftest ok', _i, flush=True)
else:
    try:
        _g = np.load('/kaggle/temp/e2_gte.npy')
        _e2_sub = pd.read_parquet(OUT)
        assert _e2_sub.id.astype(str).tolist() == pd.read_csv(V1_TEST_CSV, dtype={'id': str}).id.tolist() and len(_g) == len(_e2_sub)
        assert P_final.shape == (len(_e2_sub), len(labels))
        _cur = np.array([list(labels).index(m) for m in _e2_sub.model])
        _new, _e2 = e2_assign(_cur, np.log(np.clip(P_final, 1e-15, None)), _g)
        if _e2['changed']:
            _e2_sub['model'] = np.asarray(labels)[_new]
            assert _e2_sub.model.isin(labels).all() and len(_e2_sub) == len(_g)
            _e2_sub.to_parquet(OUT, index=False)
        print('E2 final labels:', _e2, flush=True)
    except Exception as _e:
        print('E2 SKIPPED, labels unchanged:', repr(_e), flush=True)
'''


def src_of(c):
    s = c["source"]
    return "".join(s) if isinstance(s, list) else s


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build():
    meta_b = json.loads((BASE / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_bytes = (BASE / meta_b["code_file"]).read_bytes()
    nb = json.loads(nb_bytes)
    cells = nb["cells"]
    inf = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and src_of(c).startswith("%%writefile infer.py")]
    assert len(inf) == 1, inf
    s = src_of(cells[inf[0]])
    for old, new in INFER_PATCHES:
        assert s.count(old) == 1, old[:60]
        s = s.replace(old, new)
    compile(s.split("\n", 1)[1], "infer.py", "exec")
    cells[inf[0]]["source"] = s.splitlines(keepends=True)
    post = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and POST_MARK in src_of(c)]
    assert len(post) == 1, post
    pos = post[0] + 1
    compile(NEW_CELL, "e2_cell", "exec")
    cells[pos:pos] = [dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=NEW_CELL.splitlines(keepends=True))]

    meta = dict(meta_b)
    meta.update(id=f"{OWNER}/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb")
    d = HERE / "kernel_Av734e2"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rec = dict(variant="Av734e2", slug=meta["id"], base=str(BASE.relative_to(ROOT)), base_ipynb_sha256=sha(nb_bytes),
               base_cells=len(cells) - 1, out_cells=len(cells), ipynb_sha256=sha(text.encode()), infer_cell=inf[0], new_cell=pos,
               n_datasets=len(meta["dataset_sources"]))
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    r = dict(REQUESTER, kind="kaggle_kernel",
             title="v21-H14 Av734e2: Av734p20(LB 0.734) + E2 묶음 안 라벨 중복 없음 한 단계(infer.py write_pred + 후처리 셀 뒤 새 셀). "
                   "FAST_COMMIT 짧은 경로(입력 점검 + pool 판 20 assert + E2 selftest + CPU 미리보기), hard 1.0h(R70 새 슬러그 b), T4×2. 제출은 S1",
             job_id=JOB, kernel_dir="analysis_v21/H14_av734e2/kernel_Av734e2", download_dir="out/v21/H14/kernel_out_Av734e2b",
             outputs=["out/v21/H14/kernel_out_Av734e2b/submission.parquet", "out/v21/H14/kernel_out_Av734e2b/variant-proof.json"],
             done_marker=DONE, fail_marker="H3 FAIL", timeout_h=1.0)
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / "req/av734e2.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    print(json.dumps(rec, ensure_ascii=False))
    print(f"expq.validate errors: {errs}")
    ok = not errs
    print("== MAKE AV734E2 " + ("PASS" if ok else "FAIL") + " ==", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(build())
