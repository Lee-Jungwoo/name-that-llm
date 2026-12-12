"""v21-H11: patched infer.py for card 3 (train pass precomputed), from Av734p20 cell 24 (`%%writefile infer.py`).

Exact string replacements with occurrence asserts (design abfb053 1.1). With --gauss_pre/--gauss_dump/--gauss_check all empty
the execution path equals the original (only extra no-op definitions and a timing dict).

    .venv/bin/python -I analysis_v21/H11_s10pre/patch_infer.py   # writes analysis_v21/H11_s10pre/src/infer.py + infer_orig.py
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NB = ROOT / "analysis_v20/H19_av734/kernel_Av734p20/ntl-v20-h19-av734p20.ipynb"
CELL_INFER, CELL_PIPE, CELL_GAUSS = 24, 12, 13

GCFG_LIT = "dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)"

REPL = [
    # 1. three new args, after the last original one
    ("p.add_argument('--group_sim', type=float, default=0.70)\n",
     "p.add_argument('--group_sim', type=float, default=0.70)\n"
     "p.add_argument('--gauss_pre', default='')     # ours v21-H11: precomputed gauss prm dir (train pass skipped when the key matches)\n"
     "p.add_argument('--gauss_dump', default='')    # ours v21-H11: write Ztr + prm + manifest here (precompute kernel)\n"
     "p.add_argument('--gauss_check', default='')   # ours v21-H11: compare live Ztr/prm with this precomputed dir (check kernel)\n"),
    # 2. l24_predict: optional test features of the last adapter without a train pass
    ("def l24_predict(spec, texts, groups=None, train_texts=None):\n",
     "def l24_predict(spec, texts, groups=None, train_texts=None, want_zte=False):\n"),
    ("        if train_texts is not None and ai == len(adapters) - 1:\n"
     "            FEATS = (Z.copy(), featurize(enc_tr, norms, hid))\n",
     "        if (train_texts is not None or want_zte) and ai == len(adapters) - 1:\n"
     "            _t_tr = time.time()\n"
     "            FEATS = (Z.copy(), featurize(enc_tr, norms, hid) if train_texts is not None else None)\n"
     "            _TTR[spec['name']] = time.time() - _t_tr\n"),
    ("    if train_texts is not None: return P_acc, (C_acc if groups is not None else None), FEATS\n",
     "    if train_texts is not None or want_zte: return P_acc, (C_acc if groups is not None else None), FEATS\n"),
    # 3. run_l24 gauss branch
    ("        plain, cent, (Zte_g, Ztr_g) = l24_predict(spec, test.text.values, Gte if a.adapt_w > 0 else None, train_texts=train.text.values)\n"
     "        import gauss as _ga\n"
     f"        prm = _ga.fit(Ztr_g, y, Gtr, {GCFG_LIT})   # ours (Dec 1 A6): exact one-model-per-group joint up to 5\n"
     "        prm['T1'] = prm['Tg'] = 3.0\n",
     "        import gauss as _ga\n"
     f"        _gcfg = {GCFG_LIT}\n"
     "        _pre = gpre_load(spec, _gcfg) if (a.gauss_pre and not a.gauss_check) else None   # ours v21-H11\n"
     "        if _pre is not None:\n"
     "            plain, cent, (Zte_g, _) = l24_predict(spec, test.text.values, Gte if a.adapt_w > 0 else None, want_zte=True)\n"
     "            prm, _anchor = _pre\n"
     "            log(f\"  gauss {spec['name']}: precomputed train pass + prm used (key {gpre_key(spec, _gcfg)[:12]})\")\n"
     "        else:\n"
     "            plain, cent, (Zte_g, Ztr_g) = l24_predict(spec, test.text.values, Gte if a.adapt_w > 0 else None, train_texts=train.text.values)\n"
     "            _t_fit = time.time()\n"
     "            prm = _ga.fit(Ztr_g, y, Gtr, _gcfg)   # ours (Dec 1 A6): exact one-model-per-group joint up to 5\n"
     "            _t_fit = time.time() - _t_fit\n"
     "            _anchor = Ztr_g[[0, 1]]\n"
     "            if a.gauss_dump or a.gauss_check:\n"
     "                log(f\"  gauss {spec['name']}: train featurize {_TTR.get(spec['name'], -1):.1f}s, gauss.fit {_t_fit:.1f}s\")\n"
     "            if a.gauss_dump: gpre_dump(spec, _gcfg, Ztr_g, prm, _t_fit)\n"
     "            if a.gauss_check: gpre_check(spec, _gcfg, Ztr_g, prm, Zte_g, _t_fit)\n"
     "        prm['T1'] = prm['Tg'] = 3.0\n"),
    ("        _q = _ga.scores(Ztr_g[[0, 1]], np.zeros(2, dtype=int), prm)\n",
     "        _q = _ga.scores(_anchor, np.zeros(2, dtype=int), prm)\n"),
    # 4. helper functions, right before run_l24
    ("def run_l24(spec):\n",
     "# ---- ours v21-H11: precomputed gauss train pass (key = everything the train features and prm depend on) ----\n"
     "_PRM_KEYS = ('mx', 'sx', 'W', 'm', 'lam')\n"
     "_TTR = {}   # seconds of the train featurize pass per reader (set inside l24_predict)\n"
     "def _sha_file(path):\n"
     "    import hashlib\n"
     "    h = hashlib.sha256()\n"
     "    with open(path, 'rb') as f:\n"
     "        for blk in iter(lambda: f.read(1 << 20), b''): h.update(blk)\n"
     "    return h.hexdigest()\n"
     "def gpre_key(spec, gcfg):\n"
     "    import hashlib, inspect, transformers\n"
     "    tail = lambda pth: '/'.join(os.path.normpath(str(pth)).split(os.sep)[-2:])\n"
     "    k = dict(path=tail(spec['path']), adapters=[tail(x) for x in (spec.get('adapters') or [spec['adapter']])],\n"
     "             **{f: spec.get(f) for f in ('name', 'keep', 'layers', 'max_len', 'bs', 'dp', 'eos_id', 'no_final_norm', 'adapter_weights')},\n"
     "             train=_sha_file(os.path.join(a.data, 'train.csv')), l24=hashlib.sha256(inspect.getsource(l24_predict).encode()).hexdigest(),\n"
     "             gauss=_sha_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gauss.py')), gcfg=gcfg,\n"
     "             torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')\n"
     "    return hashlib.sha256(json.dumps(k, sort_keys=True, default=str).encode()).hexdigest()\n"
     "def _prm_save(path, prm, anchor):\n"
     "    np.savez(path, anchor=np.asarray(anchor, np.float32), **{k: np.asarray(prm[k], np.float64) for k in _PRM_KEYS})\n"
     "def _prm_load(path, meta):\n"
     "    z = np.load(path, allow_pickle=False)\n"
     "    prm = {k: z[k] for k in _PRM_KEYS}\n"
     "    prm.update(T1=float(meta['T1']), Tg=float(meta['Tg']), info=meta['info'], cfg=meta['cfg'])\n"
     "    return prm, z['anchor']\n"
     "def gpre_load(spec, gcfg, d=None, force=False):\n"
     "    d = d or a.gauss_pre\n"
     "    try:\n"
     "        man = json.load(open(os.path.join(d, 'trpre_manifest.json')))\n"
     "        ent = man['readers'][spec['name']]\n"
     "        key = gpre_key(spec, gcfg)\n"
     "        if ent['key'] != key and not force:\n"
     "            log(f\"  GAUSS PRE MISMATCH {spec['name']}: key {ent['key'][:12]} != {key[:12]}, live train pass\")\n"
     "            return None\n"
     "        path = os.path.join(d, ent['prm'])\n"
     "        if _sha_file(path) != ent['prm_sha256']:\n"
     "            log(f\"  GAUSS PRE MISMATCH {spec['name']}: prm sha, live train pass\")\n"
     "            return None\n"
     "        return _prm_load(path, ent)\n"
     "    except Exception as _e:\n"
     "        log(f\"  GAUSS PRE MISSING {spec['name']}: {_e!r:.120}, live train pass\")\n"
     "        return None\n"
     "def gpre_dump(spec, gcfg, Ztr, prm, fit_s):\n"
     "    d = a.gauss_dump; os.makedirs(d, exist_ok=True); n = spec['name']\n"
     "    np.save(os.path.join(d, f'ztr_{n}.npy'), np.asarray(Ztr, np.float32))\n"
     "    _prm_save(os.path.join(d, f'prm_{n}.npz'), prm, Ztr[[0, 1]])\n"
     "    mp = os.path.join(d, 'trpre_manifest.json')\n"
     "    man = json.load(open(mp)) if os.path.exists(mp) else dict(format='ntl-v21-h11-trpre-v1', readers={})\n"
     "    import transformers\n"
     "    man['readers'][n] = dict(key=gpre_key(spec, gcfg), prm=f'prm_{n}.npz', prm_sha256=_sha_file(os.path.join(d, f'prm_{n}.npz')),\n"
     "                             ztr=f'ztr_{n}.npy', ztr_shape=list(np.shape(Ztr)), T1=float(prm['T1']), Tg=float(prm['Tg']), info=prm['info'], cfg=prm['cfg'],\n"
     "                             train_featurize_s=round(_TTR.get(n, -1.0), 1), fit_s=round(fit_s, 1), torch=torch.__version__,\n"
     "                             transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')\n"
     "    json.dump(man, open(mp, 'w'), indent=1, default=str)\n"
     "    log(f'  gauss {n}: dumped Ztr {np.shape(Ztr)} + prm to {d}')\n"
     "def gpre_check(spec, gcfg, Ztr, prm, Zte, fit_s):\n"
     "    import gauss as _ga\n"
     "    n = spec['name']; src = a.gauss_check; out = {'name': n, 'train_featurize_s': _TTR.get(n, -1.0), 'fit_s': fit_s}\n"
     "    try:\n"
     "        man = json.load(open(os.path.join(src, 'trpre_manifest.json'))); ent = man['readers'][n]\n"
     "        out['key_equal'] = ent['key'] == gpre_key(spec, gcfg); out['pre_env'] = {k: ent.get(k) for k in ('torch', 'transformers', 'gpu')}\n"
     "        Zp = np.load(os.path.join(src, ent['ztr']), allow_pickle=False)\n"
     "        out['ztr_max_abs_diff'] = float(np.abs(Zp.astype(np.float64) - Ztr).max())\n"
     "        out['ztr_rel_l2'] = float(np.linalg.norm(Zp - Ztr) / max(np.linalg.norm(Ztr), 1e-12))\n"
     "        pp, _anc = _prm_load(os.path.join(src, ent['prm']), ent)\n"
     "        out['prm_max_abs_diff'] = {k: float(np.abs(pp[k] - prm[k]).max()) for k in _PRM_KEYS}\n"
     "        lab = np.unique(Gtr, return_inverse=True)[1]\n"
     "        t3 = lambda q: dict(q, T1=3.0, Tg=3.0)\n"
     "        s_live = _ga.scores(Ztr, lab, t3(prm)); s_pp = _ga.scores(Ztr, lab, t3(pp)); s_pre = _ga.scores(Zp, lab, t3(pp))\n"
     "        out['argmax_agree_liveZ_prePrm'] = float((s_live.argmax(1) == s_pp.argmax(1)).mean())\n"
     "        out['argmax_agree_preZ_prePrm'] = float((s_live.argmax(1) == s_pre.argmax(1)).mean())\n"
     "        out['score_max_abs_diff'] = float(np.abs(s_live - s_pre).max())\n"
     "        _sz = np.bincount(Gte)[Gte]; _r = (_sz >= 2) & (_sz <= 18)\n"
     "        if _r.any():\n"
     "            gl = np.unique(Gte[_r], return_inverse=True)[1]\n"
     "            out['test_gauss_argmax_equal'] = bool((_ga.scores(Zte[_r], gl, t3(prm)).argmax(1) == _ga.scores(Zte[_r], gl, t3(pp)).argmax(1)).all())\n"
     "        else:\n"
     "            out['test_gauss_argmax_equal'] = None   # visible rows not grouped: (c) is checked on train rows above\n"
     "        out['pass_a'] = out['ztr_max_abs_diff'] <= 1e-3\n"
     "        out['pass_b'] = min(out['argmax_agree_liveZ_prePrm'], out['argmax_agree_preZ_prePrm']) >= 0.999\n"
     "    except Exception as _e:\n"
     "        out['error'] = repr(_e)[:300]\n"
     "    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)\n"
     "    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(a.out)), f'check_{n}.json'), 'w'), indent=1, default=str)\n"
     "    log(f'  GAUSS CHECK {n}:', json.dumps(out, default=str))\n"
     "\n"
     "def run_l24(spec):\n"),
]


def cell_src(nb, i):
    s = nb["cells"][i]["source"]
    return "".join(s) if isinstance(s, list) else s


def build():
    nb = json.loads(NB.read_bytes())
    head, body = cell_src(nb, CELL_INFER).split("\n", 1)
    assert head == "%%writefile infer.py", head
    new = body
    for old, rep in REPL:
        c = new.count(old)
        assert c == 1, (c, old[:80])
        new = new.replace(old, rep)
    return nb, body, new


def main():
    nb, body, new = build()
    out = HERE / "src"; out.mkdir(exist_ok=True)
    (out / "infer_orig.py").write_text(body, encoding="utf-8")
    (out / "infer.py").write_text(new, encoding="utf-8")
    for i, name in ((CELL_PIPE, "pipe.py"), (CELL_GAUSS, "gauss.py")):
        h, b = cell_src(nb, i).split("\n", 1); assert h == f"%%writefile {name}", h
        (out / name).write_text(b, encoding="utf-8")
    rec = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.py"))}
    rec["notebook"] = hashlib.sha256(NB.read_bytes()).hexdigest()
    (out / "SHA256.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
