"""v21-H58 P0-a kernel builder: the v21-H35 P0 kernel (same nb_h35.py cell, same code sha, same 8 Kimi instances, same guard)
reading a DIFFERENT 584 train rows (no overlap with analysis_v21/H35_kimi/ids.json) → kernel_kimi2/, ids_kimi2.json.

    .venv/bin/python analysis_v21/H58_kagglefill/make_h58.py

Row order (design.md 2, before any result), all rows not read by H35:
  T1 int4_at_c (v21-H36 p0_logits) top-3 holds kimi-k3, closest first   — the combined-B proxy's unread candidates
  T2 iq3_A_at_0.243 (base0) top-3 holds kimi-k3, closest first          — the H35-alone-on-base0 unread candidates
  T3 A_w top-4 holds kimi-k3 (4th place), closest first                 — next ring of the A_w candidates
  T4 seeded random fill (RandomState(58)) of the remaining train rows   — AUC / null rows
Labels are not sent (ids only).
"""
import base64, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H12_gptclm'))
import judge_h12 as H  # noqa: E402
from judge_h12 import J, LABELS  # noqa: E402

HERE = Path(__file__).resolve().parent
H35 = ROOT / 'analysis_v21/H35_kimi'
KD = HERE / 'kernel_kimi2'
NAME = 'ntl-v21-h58-kimi2'
SLUG = f'blkbeansoymilk/{NAME}'
SIDD = ROOT / 'out/v21/H35/ext/sidd_code'
FILES = ('kimi_reader.py', 'kimi_stage.py', 'kimi_prefix.txt')
MODEL_VER = {f'int3-t4-p{i}': 1 for i in range(7)} | {'int3-t4-p7': 2}
GUARD_S, BUDGET_S, N_ROWS, SEED = 4500, 4200, 584, 58
H36_LOGITS = ROOT / 'out/v21/H36/p0_logits.npz'


def lsm(x):
    x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))


def order():
    tr, _, y, fold = J.load_base(); k = LABELS.index('kimi-k3'); n = len(y)
    old = set(json.load(open(H35 / 'ids.json'))['ids'])
    ids_all = tr.id.astype(str).values
    free = np.array([i not in old for i in ids_all])
    d = np.load(H36_LOGITS, allow_pickle=True)
    assert [str(x) for x in d['labels']] == LABELS and (d['y'] == y).all()
    bases = [('T1_int4c_top3', lsm(d['int4_at_c'].astype(np.float64)), 3),
             ('T2_base0_top3', lsm(d['iq3_A_at_0.243'].astype(np.float64)), 3),
             ('T3_Aw_top4', H.a_w(tr), 4)]
    taken = np.zeros(n, bool); out, tiers = [], {}
    for name, B, t in bases:
        c = np.flatnonzero((np.argsort(-B, 1)[:, :t] == k).any(1) & free & ~taken)
        mg = np.abs(B[c, k] - np.delete(B[c], k, 1).max(1))
        c = c[np.argsort(mg, kind='stable')][:N_ROWS - len(out)]
        taken[c] = True; out += list(c); tiers[name] = len(c)
    rest = np.flatnonzero(free & ~taken)
    fill = np.random.RandomState(SEED).permutation(rest)[:N_ROWS - len(out)]
    out += list(fill); tiers['T4_random_s58'] = len(fill)
    ids = [ids_all[i] for i in out]
    assert len(ids) == N_ROWS == len(set(ids)) and not (set(ids) & old)
    tiers['true_kimi_in_rows'] = int((y[out] == k).sum())   # count only, never sent
    return ids, tiers


def main():
    ids, tiers = order()
    sha = {f: hashlib.sha256((SIDD / f).read_bytes()).hexdigest() for f in FILES}
    src = (H35 / 'nb_h35.py').read_text()
    src = (src.replace('@@GUARD_S@@', str(GUARD_S)).replace('@@BUDGET_S@@', str(BUDGET_S))
           .replace('@@IDS_B64@@', base64.b64encode(json.dumps(ids).encode()).decode()).replace('@@SHA_JSON@@', json.dumps(sha))
           .replace("/kaggle/working/h35", "/kaggle/working/h58").replace("/kaggle/temp/h35", "/kaggle/temp/h58")
           .replace('== H35 P0 DONE', '== H58 P0a DONE').replace('H35 P0 FAIL', 'H58 P0a FAIL')
           .replace("# v21-H35 P0 notebook", "# v21-H58 P0-a (H35 kernel, other 584 rows) notebook"))
    assert '@@' not in src and 'H35 P0 DONE' not in src
    nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(True)}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'},
                       'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook', 'isGpuEnabled': True}},
          'nbformat': 4, 'nbformat_minor': 4}
    KD.mkdir(exist_ok=True)
    (KD / f'{NAME}.ipynb').write_text(json.dumps(nb, indent=1))
    meta = json.loads((H35 / 'kernel_p0/kernel-metadata.json').read_text())
    meta.update(id=SLUG, title=NAME, code_file=f'{NAME}.ipynb')
    assert meta['model_sources'] == [f'andy2709/kimi-k3-int3-t4/PyTorch/{k}/{v}' for k, v in MODEL_VER.items()]
    (KD / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    (HERE / 'ids_kimi2.json').write_text(json.dumps({'ids': ids, 'tiers': tiers}))
    print(f'kernel_kimi2 written: {len(ids)} ids, tiers {tiers}, sha {[(k, v[:12]) for k, v in sha.items()]}')


if __name__ == '__main__':
    main()
