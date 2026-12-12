"""v21-H19: build kernel_Av734rc = kernel_Av734p20 (v20-H19, LB 0.734) + the within-family head step (design 1eabc0a), and its expq request.

Changes, nothing else:
  1. cell 24 (%%writefile infer.py): write_pred saves the final test groups Gte to /kaggle/temp/h19_gte.npy (try, labels untouched).
  2. new cell A right after the Open Pool assert cell: scoring run starts `h19core.py bg` (nice 19, 1 thread) for the test features;
     FAST_COMMIT runs the same code in the foreground on the 2,699 train texts (fake test) and times it.
  3. new cell B right after the post-processing cell ("Starting Apex Grandmaster V2 Post-Processing Stage"): decision on OUT labels
     with cell-34 P_final; FAST_COMMIT compares cell A's fake-test output with the dataset reference and prints "H19 selftest ok".
  4. kernel-metadata: id / title / code_file, dataset_sources + blkbeansoymilk/ntl-v21-h19-resid-ds.

Use: .venv/bin/python -I analysis_v21/H19_resid_cell/make_h19.py
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

BASE = ROOT / "analysis_v20/H19_av734/kernel_Av734p20"
DS = ROOT / "out/v21/H19/ds"
SUF = sys.argv[1] if len(sys.argv) > 1 else ""   # R45 new slug, same notebook bytes
OWNER, SLUG, DSSLUG = "blkbeansoymilk", "ntl-v21-h19-av734rc" + SUF, "blkbeansoymilk/ntl-v21-h19-resid-ds"
JOB = "v21_h19_av734rc" + SUF
REQUESTER = dict(requester_name="T1 v21-H19", requester_dispatch="ctx_8afeb2580d79")
DONE = "H19 selftest ok"
POOL_MARK = "the Open Pool must be our private copy of Kaggle version 20"
POST_MARK = "Starting Apex Grandmaster V2 Post-Processing Stage"
PINNED = ("h19core.py", "h19_iof.py", "h10tok.py", "h19_heads.npz", "h19_heads.json")

INFER_PATCH = ("def write_pred(pred, tag):\n    sub = pd.DataFrame(",
               "def write_pred(pred, tag):\n"
               "    try:   # ours (v21-H19): keep the final test groups for the within-family head step\n"
               "        os.makedirs('/kaggle/temp', exist_ok=True); np.save('/kaggle/temp/h19_gte.npy', np.asarray(Gte))\n"
               "    except Exception as _e:\n"
               "        log('H19 Gte not saved:', repr(_e))\n"
               "    sub = pd.DataFrame(")

CELL_A = '''# ours (v21-H19, part 1): within-family head step (v21-H17 K1). Start the test features in the background (nice 19, one thread)
# while the GPU stages run; part 2 after the post-processing cell only takes the decision. Code and arrays: our private dataset.
import glob as _h19_glob, hashlib as _h19_hl, os as _h19_os, subprocess as _h19_sp, sys as _h19_sys, time as _h19_time
H19_TMP = '/kaggle/temp'
H19_PIN = __PIN__
_h19_c = ['/kaggle/input/ntl-v21-h19-resid-ds', '/kaggle/input/datasets/blkbeansoymilk/ntl-v21-h19-resid-ds']
_h19_c += _h19_glob.glob('/kaggle/input/*/ntl-v21-h19-resid-ds') + _h19_glob.glob('/kaggle/input/*/*/ntl-v21-h19-resid-ds')
H19_DS = next((p for p in _h19_c if _h19_os.path.isfile(_h19_os.path.join(p, 'h19core.py'))), None)
def _h19_sha(p):
    h = _h19_hl.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
H19_OK = H19_DS is not None and all(_h19_sha(_h19_os.path.join(H19_DS, n)) == s for n, s in H19_PIN.items())
print('H19 dataset:', H19_DS, 'pinned files match:', H19_OK, flush=True)
_h19_os.makedirs(H19_TMP, exist_ok=True)
_h19_env = dict(_h19_os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
if FAST_COMMIT:
    assert H19_OK, ('H19 FAIL: dataset missing or pinned files differ', H19_DS)
    _h19_t = _h19_time.time()
    _h19_r = _h19_sp.run([_h19_sys.executable, _h19_os.path.join(H19_DS, 'h19core.py'), 'bg', _h19_os.path.join(DATA, 'train.csv'), H19_DS,
                          _h19_os.path.join(H19_TMP, 'h19_fake.npz')], env=_h19_env, cwd=H19_TMP, capture_output=True, text=True)
    print(_h19_r.stdout[-3000:], _h19_r.stderr[-3000:], flush=True)
    assert _h19_r.returncode == 0, 'H19 FAIL: bg code failed on the fake test'
    print(f'H19 bg on 2,699 fake-test texts: {_h19_time.time() - _h19_t:.1f}s (one thread)', flush=True)
elif H19_OK:
    try:
        H19_BG = _h19_sp.Popen(['nice', '-n', '19', _h19_sys.executable, _h19_os.path.join(H19_DS, 'h19core.py'), 'bg', V1_TEST_CSV, H19_DS,
                                _h19_os.path.join(H19_TMP, 'h19_test.npz')], env=_h19_env, cwd=H19_TMP,
                               stdout=open(_h19_os.path.join(H19_TMP, 'h19_bg.log'), 'w'), stderr=_h19_sp.STDOUT)
        print('H19 background features started, pid', H19_BG.pid, flush=True)
    except Exception as _e:
        print('H19 background start failed (step will be skipped):', repr(_e), flush=True)
'''

CELL_B = '''# ours (v21-H19, part 2): within-family head step on the final labels after post-processing (design 1eabc0a)
import json as _h19_json, os as _h19_os, sys as _h19_sys, time as _h19_time
import numpy as np
import pandas as pd
if H19_DS and H19_DS not in _h19_sys.path:
    _h19_sys.path.insert(0, H19_DS)
if FAST_COMMIT:
    import h19core as _h19
    _z, _r = np.load(_h19_os.path.join(H19_TMP, 'h19_fake.npz')), np.load(_h19_os.path.join(H19_DS, 'h19_ref.npz'))
    assert _z['ids'].tolist() == _r['ids'].tolist()
    _d = dict(sty=float(np.abs(_z['S'] - _r['S']).max()), tok=float(np.abs(_z['T'] - _r['T']).max()),
              **{f'adk_{f}': float(np.abs(_z[f'adk_{f}'] - _r[f'adk_{f}']).max()) for f in _h19.ADK_FAMS})
    print('H19 fake test vs reference max|d|:', _d, 'timing', str(_z['timing']), flush=True)
    assert _d['sty'] <= 1e-6 and _d['tok'] <= 1e-6 and max(_d[f'adk_{f}'] for f in _h19.ADK_FAMS) <= 1e-5, ('H19 FAIL: features differ', _d)
    _adk, _rt, _meta = _h19.load_heads(H19_DS)
    _tr = pd.read_csv(_h19_os.path.join(DATA, 'train.csv'))
    _labs = sorted(_tr.model.unique()); _cur = _tr.model.values
    _lp = np.log(np.full((len(_tr), len(_labs)), 1.0 / len(_labs)))
    _A = {f: _z[f'adk_{f}'] for f in _h19.ADK_FAMS}
    _n0, _i0 = _h19.decide(_lp, _labs, _cur, _z['S'], _z['T'], np.arange(len(_tr)) // 3, _A, _rt, _meta, w=0.0)
    assert (_n0 == _cur).all(), 'H19 FAIL: w 0 changed labels'
    _n1, _i1 = _h19.decide(_lp, _labs, _cur, _z['S'], _z['T'], np.arange(len(_tr)) // 3, _A, _rt, _meta, maxch=1.0)
    assert set(_n1) <= set(_labs) and all(_h19.fam_of(a) == _h19.fam_of(b) for a, b in zip(_n1, _cur))
    print('H19 selftest ok', {f: _i1[f] for f in _i1}, 'in-sample head acc on its families', round(float((_n1 == _cur).mean()), 4), flush=True)
else:
    try:
        assert H19_OK, 'dataset missing or pinned files differ'
        _t0 = globals().get('NB_T0')
        assert _t0 is None or _h19_time.time() - _t0 < 8.93 * 3600, 'time guard (NB_T0 + 8.93h)'
        _p = _h19_os.path.join(H19_TMP, 'h19_test.npz'); _w0 = _h19_time.time()
        while not _h19_os.path.isfile(_p) and _h19_time.time() - _w0 < 60:
            _h19_time.sleep(2)
        assert _h19_os.path.isfile(_p), 'background features not ready after 60s'
        import h19core as _h19
        _z = np.load(_p); _g = np.load(_h19_os.path.join(H19_TMP, 'h19_gte.npy'))
        _sub = pd.read_parquet(OUT); _q = pd.read_csv(V1_TEST_CSV, dtype={'id': str})
        assert _sub.id.astype(str).tolist() == _q.id.tolist() == _z['ids'].tolist() and len(_g) == len(_sub)
        assert P_final.shape == (len(_sub), len(labels))
        _prot = np.zeros(len(_sub), bool)
        _m = globals().get('_v1_sel_mask')
        if _m is not None and globals().get('_report', {}).get('status') == 'applied' and len(_m) == len(_sub):
            _prot = np.asarray(_m, bool)
        _adk, _rt, _meta = _h19.load_heads(H19_DS)
        _new, _inf = _h19.decide(np.log(np.clip(P_final, 1e-15, None)), labels, _sub.model.values, _z['S'], _z['T'], _g,
                                 {f: _z[f'adk_{f}'] for f in _h19.ADK_FAMS}, _rt, _meta, protect=_prot)
        _ch = int((_new != _sub.model.values).sum())
        if _ch:
            _sub['model'] = _new
            assert _sub.model.isin(labels).all() and len(_sub) == len(_q)
            _sub.to_parquet(OUT, index=False)
        print('H19 final labels: changed', _ch, 'protected (V1)', int(_prot.sum()), _inf, 'bg timing', str(_z['timing']), flush=True)
    except Exception as _e:
        print('H19 SKIPPED, labels unchanged:', repr(_e), flush=True)
'''


def src_of(c):
    s = c["source"]; return "".join(s) if isinstance(s, list) else s


def sha(b):
    return hashlib.sha256(b).hexdigest()


def code_cell(s):
    return dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=s.splitlines(keepends=True))


def build():
    meta_b = json.loads((BASE / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_bytes = (BASE / meta_b["code_file"]).read_bytes(); nb = json.loads(nb_bytes); cells = nb["cells"]; n0 = len(cells)
    inf = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and src_of(c).startswith("%%writefile infer.py")]
    assert len(inf) == 1, inf
    s = src_of(cells[inf[0]]); assert s.count(INFER_PATCH[0]) == 1
    s = s.replace(*INFER_PATCH); compile(s.split("\n", 1)[1], "infer.py", "exec")
    cells[inf[0]]["source"] = s.splitlines(keepends=True)
    pin = {n: sha((DS / n).read_bytes()) for n in PINNED}
    cell_a = CELL_A.replace("__PIN__", json.dumps(pin)); compile(cell_a, "h19_a", "exec"); compile(CELL_B, "h19_b", "exec")
    post = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and POST_MARK in src_of(c)]; assert len(post) == 1
    cells.insert(post[0] + 1, code_cell(CELL_B))
    pool = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and POOL_MARK in src_of(c)]; assert len(pool) == 1
    cells.insert(pool[0] + 1, code_cell(cell_a))

    if SUF == "c":   # S1 03:1x: same cells, ipynb kaggle block as iq45 (T4 only; no docker pin, no A dataSources)
        nb["metadata"] = dict({k: v for k, v in nb["metadata"].items() if k != "kaggle"},
                              kaggle={"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python",
                                      "sourceType": "notebook", "isGpuEnabled": True})
    meta = dict(meta_b); meta.update(id=f"{OWNER}/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb")
    assert DSSLUG not in meta["dataset_sources"]; meta["dataset_sources"] = list(meta["dataset_sources"]) + [DSSLUG]
    d = HERE / ("kernel_Av734rc" + SUF); d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"): old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rec = dict(variant="Av734rc", slug=meta["id"], base=str(BASE.relative_to(ROOT)), base_ipynb_sha256=sha(nb_bytes), base_cells=n0,
               out_cells=len(cells), ipynb_sha256=sha(text.encode()), infer_cell=inf[0], cell_a=pool[0] + 1, cell_b=post[0] + 2,
               n_datasets=len(meta["dataset_sources"]), pinned=pin)
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    r = dict(REQUESTER, kind="kaggle_kernel",
             title="v21-H19 Av734rc: Av734p20(LB 0.734) + 무리 안 head 한 단계(v21-H17 K1, W 0.25; infer.py Gte 저장 + pool 셀 뒤 bg 시작 셀 + 후처리 셀 뒤 결정 셀). "
                   "FAST_COMMIT 짧은 경로(입력 점검 + pool 판 20 assert + H19 가짜 test 특징 · selftest), hard 1.0h, T4×2. 제출은 S1",
             job_id=JOB, kernel_dir="analysis_v21/H19_resid_cell/kernel_Av734rc" + SUF, download_dir="out/v21/H19/kernel_out_Av734rc" + SUF,
             outputs=["out/v21/H19/kernel_out_Av734rc" + SUF + "/submission.parquet"],
             done_marker=DONE, fail_marker="H19 FAIL", timeout_h=1.0)
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / f"req/av734rc{SUF}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    print(json.dumps(rec, ensure_ascii=False)); print(f"expq.validate errors: {errs}")
    ok = not errs
    print("== MAKE AV734RC " + ("PASS" if ok else "FAIL") + " ==", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(build())
