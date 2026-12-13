"""v21-H56 build (design 92944f7 + 78de36f): Av734kim = A + kirilltym V27 streamed V1 (GLM-5.3 INT4 + Flash IQ3 on the same
tokens) + one Kimi-K3 INT3 pass after APEX and before the GPT class LM.
  A  kernel_Av734q38kim = H37 Av734q38 (+ q38r cell)   B  kernel_Av734tpkim = H15 Av734tp
Modules (mods/): V27 files (Apache-2.0, analysis_v21/H41_kirilltym/nbfiles = the V27 cells byte for byte) with the changes of
design 1장 marked 'ours v21-H56':
  v1_stage.py      V27 + A's own fit_and_predict_pb115 (direct 3-class LR3 + LGB3) so the IQ3 fallback is A's V1 exactly;
                   the streamed path keeps V27's marginal 3-class term (what the R78 proxy measured).
  paired_reader.py R43 guard: reserve KIMI_RES for Kimi only if V1 still covers >= 20 % with it (replaces left() >= 10,600 s).
  kimi_plan.py     PROBE 2,000 s · FULL 2,700 s; contrast weights = our kint3_fusion_h56.json (sha pinned).
  kimi_worker.py   reads the contrast spec through kimi_plan.contrast_spec.
  kimi_apply.py    Kimi window ends at NB_T0 + 8.8 h (A's V1 deadline), so the GPT class LM starts no later than in A.
Inputs: 49 + 16 - 20 = 45 (design 4장).

    .venv/bin/python -I -W ignore analysis_v21/H56_kimint4/make_h56.py | tee analysis_v21/H56_kimint4/logs/make_h56.log
"""
import ast, difflib, hashlib, json, re, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / 'analysis_v21/H56_kimint4'
V27 = ROOT / 'analysis_v21/H41_kirilltym/nbfiles'; MODS = HERE / 'mods'
KAGGLE_META = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}
KIMI_RES, KIMI_END_H = 1860, 8.8
PLANS = {
    'A': dict(base_dir=ROOT / 'analysis_v21/H37_q38r/kernel_Av734q38', nb='ntl-v21-h37-av734q38.ipynb', off=1,
              sha='d0724c3e7d34e58f78d0ed6ba7b81100a01bc26e2e9cd5e5510b825fd32fa6e3',
              slug='ntl-v21-h56-av734q38kim', dir='kernel_Av734q38kim', req='av734q38kim',
              what='Av734q38 (H37, q38r 25 %)'),
    'B': dict(base_dir=ROOT / 'analysis_v21/H15_av734tp/kernel_Av734tp', nb='ntl-v21-h11-av734tp.ipynb', off=0,
              sha='1a7a4139b77e1410403968881096fcc057431ac95196bfa086b3c2f514a4a9c3',
              slug='ntl-v21-h56-av734tpkim', dir='kernel_Av734tpkim', req='av734tpkim',
              what='Av734tp (H15)'),
}
DEAD_DS = ['josephadamski91/ntl-atlas-qwen3-8b-v1', 'seyitkaangunes/ntl-extra-api-passages', 'abdullah1afify/ntl-generations',
           'dophuchung/ntl-proxy-generations', 'lucasboesen/ntl-free-proxy-generations', 'zbigniewkirchner/ntl-qwen3-8b-lora-claude-head',
           'pjmathematician/ultrabert-380m-ntl', 'prvsiyan/prvsiyans-extended-name-that-llm-dataset']
DEAD_K = ['lucasboesen/name-that-llm-glm4-9b-trunc25', 'lucasboesen/name-that-llm-extract-encoders2', 'lucasboesen/name-that-llm-electra-large-weights',
          'lucasboesen/name-that-llm-desklib-weights', 'lucasboesen/name-that-llm-train-lora24-s7', 'lucasboesen/name-that-llm-train-tokattn',
          'lucasboesen/name-that-llm-train-tokattn2', 'vnton37nguyn/ntl-train-lora-qwen25-instyle', 'estopadilla/ntl-glm-likelihood-train']
DEAD_M = ['qwen-lm/qwen-3/Transformers/8b/1', 'qwen-lm/qwen-3/Transformers/14b/1', 'qwen-lm/qwen2.5/Transformers/7b/1']
NEW_DS = ['siddhantrajhans/name-that-llm-pipeline-code', 'siddhantrajhans/name-that-llm-pipeline-weights']
NEW_M = [f'rameshln/ntl-glm53-int4-store/PyTorch/int4-g64-p{i}/1' for i in range(1, 7)] + \
        [f'andy2709/kimi-k3-int3-t4/PyTorch/int3-t4-p{i}/{2 if i == 7 else 1}' for i in range(8)]
DEAD_SHORT = [s.split('/')[1] for s in DEAD_DS + DEAD_K]
DEAD_MODEL_TAILS = ['qwen-3/transformers/8b/1', 'qwen-3/transformers/14b/1', 'qwen2.5/transformers/7b/1']
ok = True


def check(name, cond, info=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info else ''), flush=True)


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def sub1(text, old, new, name):
    assert text.count(old) == 1, (name, text.count(old), old[:80])
    return text.replace(old, new)


def func_src(text, name):
    """Source lines of a top-level function, by AST position."""
    t = ast.parse(text); lines = text.splitlines(keepends=True)
    f = next(n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(lines[f.lineno - 1:f.end_lineno]), f.lineno, f.end_lineno


# ------------------------------------------------------------------ modules
HDR = '# ours v21-H56: from kirilltym V27 (Apache-2.0); every change is marked "ours v21-H56".\n'


def make_mods(a_stage):
    MODS.mkdir(exist_ok=True)
    out = {}
    for f in ('run_pipeline.py', 'v1_token_features.py', 'glm_reader.py', 'stream_author.py', 'kimi_reader.py', 'features.py', 'segio.py'):
        out[f] = (V27 / f).read_text()
    # v1_stage: V27 with A's direct three-class PB-115 fit (the IQ3 fallback is then A's V1 exactly)
    s = (V27 / 'v1_stage.py').read_text()
    k_fit, k0, k1 = func_src(s, 'fit_and_predict_pb115')
    a_fit, _, _ = func_src(a_stage, 'fit_and_predict_pb115')
    a_p3, _, _ = func_src(a_stage, 'marginal_logodds_from_p3')
    s = s.replace(k_fit, '# ours v21-H56: A\'s own PB-115 fit (direct LR3 + LGB3 three-class term), so the IQ3 fallback equals A\'s V1.\n'
                  + a_p3 + '\n\n' + a_fit, 1)
    s = sub1(s, "f\"pb115_lr_lgb_marginal ({time.monotonic() - t_pb:.1f}s)\"", "f\"pb115_lr_lgb_direct3 ({time.monotonic() - t_pb:.1f}s)\"", 'mode')
    if not re.search(r'^import os$', s, re.M):
        s = sub1(s, '\nimport json\n', '\nimport json\nimport os  # ours v21-H56: used by A\'s fit\n', 'import os')
    out['v1_stage.py'] = HDR + s
    # paired_reader: R43 guard instead of the fixed 10,600 s gate
    s = (V27 / 'paired_reader.py').read_text()
    s = sub1(s, 'PACKET_SIZE = 4\n', 'PACKET_SIZE = 4\n# ours v21-H56 (R43): reserve one Kimi pass only if V1 still covers at least 20 % of the test with it.\n'
             '# Replaces the fixed gate left() >= 10,600 s, which never opens on our node (V1 starts near 6.5 h).\n'
             'KIMI_RES = float(os.environ.get("NTL_KIMI_RES", "1860"))\nKIMI_MIN_COVER = 0.20\n', 'consts')
    s = sub1(s, 'def queue_size(lengths, plen, seconds, flash_fixed, flash_rate):', 'def queue_size(lengths, plen, seconds, flash_fixed, flash_rate, limit=TOKEN_LIMIT):', 'qs def')
    s = sub1(s, 'np.count_nonzero((load <= TOKEN_LIMIT) & (STREAM_PLAN', 'np.count_nonzero((load <= limit) & (STREAM_PLAN', 'qs limit')
    s = sub1(s, '    def remaining():\n        return left() - GPT_RESERVE\n',
             '    reserve = [0.0]  # ours v21-H56: seconds kept back for the Kimi pass\n\n    def remaining():\n        return left() - GPT_RESERVE - reserve[0]\n', 'remaining')
    s = sub1(s, '    if base_logits is not None and os.environ.get("NTL_KIMI") == "1" and left() >= 10_600:\n        try:\n            import kimi_plan\n\n            kimi_plan.verify_inputs(root)\n',
             '    if base_logits is not None and os.environ.get("NTL_KIMI") == "1":\n        try:\n            import kimi_plan\n\n'
             '            # ours v21-H56 (R43): plan the V1 queue as if the Kimi time were already spent\n'
             '            first = frame.iloc[order[: int(a.max_cover * len(frame))]].text.tolist()\n'
             '            lens = [min(len(v.ids), MAX_TEXT_TOKENS) for v in tk.encode_batch(first, add_special_tokens=False)]\n'
             '            fit = queue_size(lens, len(prefix), remaining() - KIMI_RES, a.fixed_s_flash, a.row_s_flash,\n'
             '                             TOKEN_LIMIT - kimi_plan.GLM_POSITIONS_FOR_KIMI)\n'
             '            if fit < KIMI_MIN_COVER * len(frame):\n'
             '                raise TimeoutError(f"A Kimi pass would leave V1 {fit} of {len(frame)} rows")\n'
             '            kimi_plan.verify_inputs(root)\n', 'gate')
    s = sub1(s, '            order = kimi_plan.shared_priority(base_logits, labels, order)\n            share_enabled = True\n',
             '            order = kimi_plan.shared_priority(base_logits, labels, order)\n            share_enabled = True\n            reserve[0] = KIMI_RES  # ours v21-H56\n', 'reserve on')
    s = sub1(s, '    rows = [(np.asarray(prefix + v, dtype=np.int32), len(prefix)) for v in answers[:n] + side]\n',
             '    if reserve[0] and not share:\n        # ours v21-H56: no Kimi references will be saved, so V1 gets the reserved time back\n'
             '        reserve[0] = 0.0\n        n = queue_size(\n            [len(t) for t in answers], len(prefix), remaining(), a.fixed_s_flash, a.row_s_flash\n        )\n'
             '        if n < a.min_texts:\n            raise TimeoutError("Too few complete passages fit")\n'
             '    rows = [(np.asarray(prefix + v, dtype=np.int32), len(prefix)) for v in answers[:n] + side]\n', 'release')
    s = sub1(s, '        status="reading_int4",\n', '        status="reading_int4",\n        kimi_reserve_s=reserve[0],  # ours v21-H56\n', 'save')
    out['paired_reader.py'] = HDR + s
    # kimi_plan
    fus = (HERE / 'kint3_fusion_h56.json').read_bytes()
    if not fus.endswith(b'\n'):
        fus += b'\n'   # S1 12-13 12:4x: %%writefile adds a trailing newline on Kaggle -> pinned sha must include it (v1 commit: 'Unexpected contrast weights')
    s = (V27 / 'kimi_plan.py').read_text()
    s = sub1(s, 'PROBE_SECONDS = 3_000\nFULL_SECONDS = 4_000\n',
             '# ours v21-H56: one measured pass is 2,190 s (2,217 s with staging, v21-H35 P0, 86,688 positions); was 3,000 / 4,000.\n'
             'PROBE_SECONDS = 2_000\nFULL_SECONDS = 2_700\n', 'secs')
    s = sub1(s, 'PREFIX = "kimi_prefix.txt"\n',
             'PREFIX = "kimi_prefix.txt"\n# ours v21-H56: contrast weights fitted on our A-scale proxy (same four features and format as the\n'
             '# public file, which verify_inputs still checks); analysis_v21/H56_kimint4/proxy_h56.py.\n'
             f'OWN_CONTRAST = "kint3_fusion_h56.json"\nOWN_CONTRAST_SHA256 = "{sha(fus)}"\n', 'own')
    s = sub1(s, '\ndef verify_inputs(', '\ndef contrast_spec(data=None):\n    """ours v21-H56: our contrast weights, next to this file."""\n'
             '    path = Path(__file__).with_name(OWN_CONTRAST)\n    if digest(path) != OWN_CONTRAST_SHA256:\n'
             '        raise ValueError("Unexpected contrast weights")\n    return json.loads(path.read_text())\n\n\ndef verify_inputs(', 'spec fn')
    out['kimi_plan.py'] = HDR + s
    s = (V27 / 'kimi_worker.py').read_text()
    s = sub1(s, '    spec = json.loads((data / plan.CONTRAST).read_text())\n', '    spec = plan.contrast_spec(data)  # ours v21-H56\n', 'worker spec')
    out['kimi_worker.py'] = HDR + s
    s = (V27 / 'kimi_apply.py').read_text()
    s = sub1(s, 'import kimi_plan as plan\n', 'import kimi_plan as plan\n\nEND_HOURS = 8.8  # ours v21-H56: A\'s V1 deadline\n', 'end const')
    s = sub1(s, '        # Leave 30 minutes for the four-tag reader, the final check and startup variance.\n        seconds = started + 9 * 3600 - 1800 - time.time()\n',
             '        # ours v21-H56: end with A\'s V1 window, so the four-tag reader starts no later than in A.\n        seconds = started + END_HOURS * 3600 - time.time()\n', 'window')
    out['kimi_apply.py'] = HDR + s
    for f, t in out.items():
        compile(t, f, 'exec'); (MODS / f).write_text(t)
    (MODS / 'kint3_fusion_h56.json').write_bytes(fus)
    return out, fus


# ------------------------------------------------------------------ notebook pieces
def code(src):
    lines = src.splitlines(keepends=True)
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': lines}


def src_of(c):
    return ''.join(c['source'])


def edit_list(text, anchor, drop, add=(), name=''):
    """Filter one list literal that follows `anchor`; keep its exact one-line or multi-line style."""
    i = text.index(anchor) + len(anchor); j = text.index(']', i) + 1
    lit = text[i:j]; vals = ast.literal_eval(lit)
    multi = '\n' in lit
    def dump(v):
        if not multi:
            return json.dumps(v, ensure_ascii=False)
        ind = lit[lit.index('\n') + 1:len(lit) - len(lit.lstrip('[\n '))] if False else None
        first = lit.split('\n')[1]; pad = first[:len(first) - len(first.lstrip())]; close = lit.split('\n')[-1]
        return '[\n' + ',\n'.join(pad + json.dumps(x, ensure_ascii=False) for x in v) + '\n' + close
    assert dump(vals) == lit, (name, 'style')
    keep = [v for v in vals if not drop(v)] + [a for a in add if a not in vals]
    return text[:i] + dump(keep) + text[j:], len(vals), len(keep)


def is_dead_slug(s):
    return s in DEAD_SHORT


def is_dead_model(s):
    return any(s.lower().endswith(t) for t in DEAD_MODEL_TAILS)


CHECK_CELL = '''# ---- ours v21-H56: GLM-5.3 INT4 (rameshln) + Kimi-K3 INT3 (andy2709) inputs, before anything runs (design 92944f7 6장).
# A commit stops here if a mount, file size or hash is wrong. A scoring run prints the reason; V1 then uses A's IQ3 path
# and the Kimi cell skips, so the submission stays A's.
import importlib as _h56i, sys as _h56s
H56_USE_KIMI, H56_KIMI_RES, H56_DIR = True, __RES__, '/kaggle/working/h56'
_h56s.path.insert(0, H56_DIR)
try:
    _h56p, _h56k = _h56i.import_module('paired_reader'), _h56i.import_module('kimi_plan')
    _h56d, _h56r, _h56t = _h56p.assets(Path('/kaggle/input'))
    _h56kr, _h56kd, _h56kw = _h56k.verify_inputs(Path('/kaggle/input'))
    _h56k.contrast_spec(_h56kd)
    H56_INPUTS = 'PASS'
    print('H56 inputs PASS: GLM INT4 roots', len(_h56r), '| Kimi parts', len(_h56kr), '| contrast', _h56k.OWN_CONTRAST_SHA256[:12],
          '| PROBE/FULL', _h56k.PROBE_SECONDS, _h56k.FULL_SECONDS, '| reserve', H56_KIMI_RES, flush=True)
except Exception as _h56x:
    H56_INPUTS = 'FAIL ' + repr(_h56x)[:300]
    print('H56 inputs FAIL', H56_INPUTS, flush=True)
    if FAST_COMMIT:
        raise
finally:
    _h56s.path.remove(H56_DIR)
    for _m in ('paired_reader', 'kimi_plan', 'features', 'v1_token_features', 'segio'):
        _h56s.modules.pop(_m, None)
'''

SETUP_ADD = '''
    # ---- ours v21-H56: kirilltym V27 streamed V1 and Kimi planner over A's V1 files (v1_stage keeps A's IQ3 fallback) ----
    for _h56f in sorted(Path(H56_DIR).iterdir()):
        shutil.copyfile(_h56f, V1_DIR / _h56f.name)
    V1_ENV.update(NTL_KIMI='1' if (H56_USE_KIMI and H56_INPUTS == 'PASS') else '0', NTL_KIMI_RES=str(H56_KIMI_RES),
                  NTL_ORIGINAL_LIBS=os.environ.get('LD_LIBRARY_PATH', ''))
    print('H56 V1 files:', sorted(p.name for p in Path(H56_DIR).iterdir()), '| NTL_KIMI', V1_ENV['NTL_KIMI'], flush=True)
'''

KIMI_CELL = '''if not FAST_COMMIT:
    # ---- ours v21-H56: one Kimi-K3 INT3 pass on the closest decisions, after APEX and before the GPT class LM
    # (kirilltym V27 kimi_apply, window to NB_T0 + 8.8 h). Any failure, skip or timeout leaves OUT as it was.
    import time as _h56time
    _h56t0 = _h56time.time()
    kimi_report = {'status': 'disabled'}
    if H56_USE_KIMI:
        try:
            if str(V1_DIR) not in sys.path:
                sys.path.insert(0, str(V1_DIR))
            from kimi_apply import run as _h56run
            _h56ids = pd.read_csv(V1_TEST_CSV, dtype={'id': str}).id.tolist()

            def _h56valid(path):
                _f = pd.read_parquet(path)
                assert _f.columns.tolist() == ['id', 'model'] and _f.id.astype(str).tolist() == _h56ids and _f.model.isin(labels).all()
                return _f

            _h56before = pd.read_parquet(OUT)
            kimi_report = _h56run(V1_TEST_CSV, OUT, labels, base_lp, refined_lp, _post if _report.get('status') == 'applied' else None,
                                  NB_T0, _h56valid, root=Path('/kaggle/input'), scratch=Path('/kaggle/temp'))
            kimi_report['changed_vs_before'] = int((pd.read_parquet(OUT).model.values != _h56before.model.values).sum())
        except Exception as _h56e:
            kimi_report = {'status': 'skipped', 'reason': repr(_h56e)[:260]}
    kimi_report['elapsed_h'] = round((_h56time.time() - NB_T0) / 3600, 3)
    kimi_report['cell_s'] = round(_h56time.time() - _h56t0, 1)
    (V1_OUT / 'kimi_report.json').write_text(json.dumps(kimi_report, indent=1, default=str))
    print('H56 Kimi', json.dumps(kimi_report, default=str), flush=True)
'''


def build(plan, mods, fus):
    P = PLANS[plan]; base = P['base_dir'] / P['nb']; raw = base.read_bytes()
    check(f'{plan} base ipynb sha', sha(raw) == P['sha'], sha(raw)[:16])
    nb = json.loads(raw); cells = nb['cells']; o = P['off']
    i_pvs, i_setup, i_inv, i_apex = 30 + o, 31 + o, 32 + o, 34 + o
    check(f'{plan} anchor cells', src_of(cells[i_pvs]).startswith('%%writefile /kaggle/working/prefix_variant_stage.py')
          and '# ---- ours, V1 setup and checks' in src_of(cells[i_setup]) and "'--hybrid-alpha', '0.50'" in src_of(cells[i_inv])
          and 'refined_lp = post_model.predict_log_probability' in src_of(cells[i_apex]) and 'clm_member.py' in src_of(cells[i_apex + 1]))
    a_stage = src_of(cells[i_pvs]).split('\n', 1)[1]
    new = [dict(c) for c in cells]
    # inputs cells 3 / 6 / 7
    s3 = src_of(cells[3]); s3, n0, n1 = edit_list(s3, '_SLUGS = ', is_dead_slug, name='c3 slugs'); c3s = (n0, n1)
    s3, n0, n1 = edit_list(s3, '_models = [m for m in ', is_dead_model, name='c3 models'); c3m = (n0, n1)
    s6 = src_of(cells[6]); s6, n0, n1 = edit_list(s6, '_SLUGS = ', is_dead_slug, name='c6 slugs'); c6s = (n0, n1)
    s6, n0, n1 = edit_list(s6, '_MODELS = ', is_dead_model, name='c6 models'); c6m = (n0, n1)
    s7 = src_of(cells[7]); s7, n0, n1 = edit_list(s7, '_SLUGS = ', is_dead_slug, add=[d.split('/')[1] for d in NEW_DS], name='c7 slugs'); c7s = (n0, n1)
    s7, n0, n1 = edit_list(s7, '_MODELS = ', is_dead_model, name='c7 models'); c7m = (n0, n1)
    print(f'  {plan} cell 3 slugs {c3s} models {c3m} | cell 6 slugs {c6s} models {c6m} | cell 7 slugs {c7s} models {c7m}')
    for i, s in ((3, s3), (6, s6), (7, s7)):
        compile(s, f'cell{i}', 'exec'); new[i] = dict(cells[i], source=s.splitlines(keepends=True))
    # V1 setup / invocation
    ss = src_of(cells[i_setup]); new[i_setup] = dict(cells[i_setup], source=(ss.rstrip('\n') + '\n' + SETUP_ADD).splitlines(keepends=True))
    si = sub1(src_of(cells[i_inv]), "        _cmd += ['--pack'] if V1_PACK else []\n",
              "        _cmd += ['--streamed']   # ours v21-H56: GLM-5.3 INT4 + Flash IQ3 on the same tokens first, A's IQ3 path on any failure\n"
              "        _cmd += ['--pack'] if V1_PACK else []\n", 'inv')
    new[i_inv] = dict(cells[i_inv], source=si.splitlines(keepends=True))
    files = ['segio.py', 'features.py', 'v1_token_features.py', 'run_pipeline.py', 'glm_reader.py', 'stream_author.py', 'paired_reader.py',
             'v1_stage.py', 'kimi_plan.py', 'kimi_reader.py', 'kimi_worker.py', 'kimi_apply.py']
    h56 = [code("import os\nos.makedirs('/kaggle/working/h56', exist_ok=True)   # ours v21-H56: the V27 files below (Apache-2.0, kirilltym)\n")]
    h56 += [code(f'%%writefile /kaggle/working/h56/{f}\n' + mods[f]) for f in files]
    h56 += [code('%%writefile /kaggle/working/h56/kint3_fusion_h56.json\n' + fus.decode())]
    h56 += [code(CHECK_CELL.replace('__RES__', str(KIMI_RES)))]
    out = new[:i_pvs + 1] + h56 + new[i_setup:i_apex + 1] + [code(KIMI_CELL)] + new[i_apex + 1:]
    nb['cells'] = out
    nb['metadata']['kaggle'] = dict(KAGGLE_META)
    # checks: unchanged cells, compile
    changed = {3, 6, 7, i_setup, i_inv}
    same = all(out[i] == cells[i] for i in range(len(cells)) if i <= i_pvs and i not in changed)
    shift = len(h56); same &= all(out[i + shift] == cells[i] for i in range(i_setup, i_apex + 1) if i not in changed)
    same &= all(out[i + shift + 1] == cells[i] for i in range(i_apex + 1, len(cells)))
    check(f'{plan} unchanged cells byte-identical ({len(cells) - len(changed)} of {len(cells)}); new cells {shift + 1}', same)
    bad = []
    for k, c in enumerate(out):
        s = src_of(c)
        if c['cell_type'] != 'code':
            continue
        if s.startswith('%%writefile'):
            body = s.split('\n', 1)[1]
            if s.split('\n', 1)[0].endswith('.py'):
                try: compile(body, f'c{k}', 'exec')
                except SyntaxError as e: bad.append((k, repr(e)))
            continue
        body = '\n'.join(l for l in s.splitlines() if not l.lstrip().startswith(('%', '!')))
        try: compile(body, f'c{k}', 'exec')
        except SyntaxError as e: bad.append((k, repr(e)))
    check(f'{plan} all code cells compile ({len(out)} cells)', not bad, bad)
    check(f'{plan} metadata.kaggle 5 keys', nb['metadata']['kaggle'] == KAGGLE_META)
    check(f'{plan} pool v20 assert cell untouched', out[8] == cells[8] and '245586' in src_of(out[8]) or '245,586' in src_of(out[8]))
    kd = HERE / P['dir']; kd.mkdir(exist_ok=True)
    name = P['slug'] + '.ipynb'
    text = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'; (kd / name).write_text(text)
    meta = json.loads((P['base_dir'] / 'kernel-metadata.json').read_text())
    meta.update(id=f'blkbeansoymilk/{P["slug"]}', title=P['slug'], code_file=name)
    meta['dataset_sources'] = [d for d in meta['dataset_sources'] if d not in DEAD_DS] + NEW_DS
    meta['kernel_sources'] = [k for k in meta['kernel_sources'] if k not in DEAD_K]
    meta['model_sources'] = [m for m in meta['model_sources'] if m not in DEAD_M] + NEW_M
    nin = sum(len(meta[k]) for k in ('dataset_sources', 'kernel_sources', 'model_sources', 'competition_sources'))
    check(f'{plan} inputs {nin} <= 50 (datasets {len(meta["dataset_sources"])}, kernels {len(meta["kernel_sources"])}, models {len(meta["model_sources"])}, comp 1)',
          nin == 45 and 'docker_image' not in meta and meta['machine_shape'] == 'NvidiaTeslaT4' and meta['enable_gpu'] and not meta['enable_internet'])
    (kd / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(nb=str((kd / name).relative_to(ROOT)), sha=sha(text.encode()), cells=len(out), inputs=nin, a_stage=a_stage)


def main():
    nbA = json.loads((PLANS['B']['base_dir'] / PLANS['B']['nb']).read_text())
    a_stage = src_of(nbA['cells'][30]).split('\n', 1)[1]
    nbQ = json.loads((PLANS['A']['base_dir'] / PLANS['A']['nb']).read_text())
    check('A prefix_variant_stage same in both bases', src_of(nbQ['cells'][31]).split('\n', 1)[1] == a_stage)
    mods, fus = make_mods(a_stage)
    # our v1_stage vs A: the IQ3 path must be A's (AST of every top-level function except main and the new predict_pb115)
    A_t = {n.name: ast.dump(n) for n in ast.parse(a_stage).body if isinstance(n, ast.FunctionDef)}
    O_t = {n.name: ast.dump(n) for n in ast.parse(mods['v1_stage.py']).body if isinstance(n, ast.FunctionDef)}
    diff_f = sorted(k for k in A_t if k != 'main' and O_t.get(k) != A_t[k])
    check('v1_stage: every A function except main() is AST-identical (fit_and_predict_pb115 = A direct3)', not diff_f, diff_f)
    check('v1_stage: new functions only predict_pb115', sorted(set(O_t) - set(A_t)) == ['predict_pb115'], sorted(set(O_t) - set(A_t)))
    a_main = ast.unparse(next(n for n in ast.parse(a_stage).body if getattr(n, 'name', '') == 'main')).splitlines()
    o_main = ast.unparse(next(n for n in ast.parse(mods['v1_stage.py']).body if getattr(n, 'name', '') == 'main')).splitlines()
    d = [l for l in difflib.unified_diff(a_main, [x[4:] if x.startswith('        ') and False else x for x in o_main], lineterm='', n=0)]
    # main(): the IQ3 block is the same code one level deeper (under `if streamed is None`) -> compare after dedent
    o_flat = [l.strip() for l in o_main]; a_flat = [l.strip() for l in a_main]
    extra = [l for l in difflib.ndiff(a_flat, o_flat) if l[:2] in ('- ', '+ ')]
    print('  v1_stage main() vs A (whitespace-blind):'); [print('    ' + l[:200]) for l in extra]
    allowed_minus = {"rep = {'status': 'started', 'deadline_left_s': a.deadline_mono - t0}"}
    removed = [l[2:] for l in extra if l.startswith('- ')]
    check('v1_stage main(): A lines removed only the start record and the applied record (whitespace-blind)',
          all(r in allowed_minus or r.startswith("save(status='applied'") for r in removed), removed)
    builds = {p: build(p, mods, fus) for p in ('A', 'B')}
    for p in builds: builds[p].pop('a_stage')
    reqs = {}
    for plan, P in PLANS.items():
        req = dict(requester_name='T1 v21-H56', requester_dispatch='ctx_e7f55469e569', kind='kaggle_kernel', job_id=f'v21_h56_{P["req"]}',
                   title=f'v21-H56 {P["dir"][7:]} FAST_COMMIT (T4x2, S1이 자리 날 때): {P["what"]} + kirilltym V27 INT4 GLM V1(Flash IQ3 같은 토큰) + Kimi-K3 한 패스(APEX 뒤, R43 가드 덮개 >= 20 %, 창 8.8h). 입력 45',
                   kernel_dir=f'analysis_v21/H56_kimint4/{P["dir"]}', download_dir=f'out/v21/H56/kernel_out_{P["req"]}',
                   outputs=[f'out/v21/H56/kernel_out_{P["req"]}/submission.parquet'],
                   done_marker='rows: [245586] (v20 = 245,586)', fail_marker='H56 inputs FAIL', timeout_h=4.0)
        sub = dict(title=f'v21-H56 {P["dir"][7:]} 제출 (S1 결정 때만). LB 문턱(결과 전): >=0.736 채택 · >0.734 v22 · 0.733~0.734 묶음 · <=0.732 닫음. '
                         f'R83(<=0.730): Kimi 끈 INT4만 판(H56_USE_KIMI=False 같은 바이트) 한 번으로 V1 · Kimi 몫 가름',
                   requester_name='S1', requester_dispatch='ctx_e33261833b1a', kind='kaggle_submit', job_id=f'v21_h56_{P["req"]}_submit', s1_decision=True,
                   competition='name-that-llm', kernel=f'blkbeansoymilk/{P["slug"]}', kernel_version=1, file='submission.parquet',
                   message=f'v21-H56 {P["dir"][7:]}: Av734p20 (public 0.734 copy) + precomputed gauss train pass' + (' + q38r 27B late reader (25%)' if plan == 'A' else '')
                   + ' + kirilltym V27 GLM-5.3 INT4 streamed V1 + one Kimi-K3 INT3 pass (R43 guard)')
        (HERE / 'req').mkdir(exist_ok=True)
        (HERE / f'req/{P["req"]}.json').write_text(json.dumps(req, ensure_ascii=False, indent=2) + '\n')
        (HERE / f'req/submit_{P["req"]}.json').write_text(json.dumps(sub, ensure_ascii=False, indent=2) + '\n')
        reqs[plan] = [f'req/{P["req"]}.json', f'req/submit_{P["req"]}.json']
    sys.path.insert(0, str(ROOT / 'tools/exp_queue')); import expq
    cfg = expq.Config(repo_root=str(ROOT))
    errs = [e for p in reqs.values() for f in p for e in expq.validate(json.loads((HERE / f).read_text()), cfg)[0]]
    check('expq.validate 0 errors (4 requests)', not errs, errs)
    json.dump(dict(design='92944f7 + 78de36f', builds=builds, mods={f: sha((MODS / f).read_bytes())[:16] for f in sorted(p.name for p in MODS.iterdir())},
                   kimi_res=KIMI_RES, kimi_end_h=KIMI_END_H, requests=reqs), open(HERE / 'build_h56.json', 'w'), indent=1)
    print('== MAKE H56', 'PASS' if ok else 'FAIL', '==')


if __name__ == '__main__':
    main()
