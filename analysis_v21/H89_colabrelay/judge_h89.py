"""v21-H89 judge (server CPU, rule fixed in design.md §5 before results; = judge_h85.py with paths · names changed + H85 reference line). Base Bn (R78), guard Bnl (= Bn + nested lora24 public, A overlap),
reference Cq. nested / g3_rho / split_gate copied verbatim from v21-H80 measure_h80.py (= H63 = H62; that module runs on import), paired = judge_h20.paired.
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H89_colabrelay/judge_h89.py out/v21/H89/state > analysis_v21/H89_colabrelay/logs/judge_h89.log
    (--dry: any npz with the same keys, e.g. the dry-run output; verdict line marked DRY)
Lines: main = h89_oof.npz (5-fold honest, Stage 1 pool + Stage 2 B0 folds); reference = s1_train_logits.npz (Stage-1 pool-only reader, no train row).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); sys.path.insert(0, str(ROOT / 'analysis_v21/H44_mounted'))
import cq_base  # noqa: E402
import cands_h44 as C44  # noqa: E402
PC = Path(sys.argv[1]); DRY = '--dry' in sys.argv
b = cq_base.load(); y, fold, G, J, LABELS, wba, Bn, Cq = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Bn', 'Cq'))
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; N = len(y)
allr = np.ones(N, bool)
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)


def nested(base, add, sel, cols=None):
    """bare H34 nested, grid 0..3/0.05; add only on rows `sel` (and columns `cols` if given); BA on all rows of fold != k."""
    out = base.copy(); ws = []
    A = add if cols is None else np.where(np.isin(np.arange(18), cols)[None, :], add, 0.0)
    A = A * sel[:, None]
    for k in range(5):
        a = fold != k; bm = fold == k
        w = max(GRID, key=lambda w: (wba(y[a], (base[a] + w * A[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * A[bm]
    return out, ws


def g3_rho(lp, cols, rs, nrep=200, rows=None):
    """true-prompt-group signature: var over prompts of per-prompt column means, vs label-stratified within-fold pseudo-groups (H62; rows= restricts)."""
    X = lp if cols is None else lp[:, cols]
    m_ = allr if rows is None else rows
    ug, gi = np.unique(G[m_], return_inverse=True); X = X[m_]; fo, yy = fold[m_], y[m_]
    def stat(gidx):
        s = np.zeros((len(ug), X.shape[1])); n = np.bincount(gidx, minlength=len(ug))[:, None]
        np.add.at(s, gidx, X); m = s / n; return float(m.var(0).mean())
    t = stat(gi); null = []
    cells = [np.flatnonzero((fo == k) & (yy == c)) for k in range(5) for c in range(18)]
    for _ in range(nrep):
        g2 = gi.copy()
        for cl in cells:
            if len(cl) > 1: g2[cl] = gi[rs.permutation(cl)]
        null.append(stat(g2))
    return round(t / float(np.median(null)), 3)


def load_line(fn):
    z = np.load(fn, allow_pickle=False)
    assert list(z['labels']) == LABELS and (z['ids'] == ids).all() and (z['y'] == y).all(), f'{fn}: order'
    if not DRY:
        assert (z['fold'] == fold).all(), f'{fn}: fold != B0'
    return J.lsm(z['logits'].astype(np.float64))


L24 = C44.stackfile((ROOT / 'out/v21/H63/dl/lv') / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
Bnl, wl = nested(Bn, L24, allr)
res = dict(Bn=round(wba(y, Bn.argmax(1)), 4), Bnl=round(wba(y, Bnl.argmax(1)), 4), Bnl_w=wl, Cq=round(wba(y, Cq.argmax(1)), 4), dry=DRY)
s1 = json.loads((PC / 'stage1.json').read_text()); curve = s1.get('curve', [])
last_q = round(curve[-1]['mon_ba18'] - curve[-2]['mon_ba18'], 4) if len(curve) >= 2 else None
res['stage1'] = dict(steps=s1['steps'], rows=s1['rows'], all_train_ba18=s1['all_train_ba18'], curve=curve, last_quarter_rise=last_q)
for tag, fn in (('main_h89_oof', PC / 'h89_oof.npz'), ('ref_stage1_only', PC / 's1_train_logits.npz')):
    lp = load_line(fn); pc = lp.argmax(1); rs3 = np.random.RandomState(3)
    eb, ec = (Bn.argmax(1) != y).astype(float), (pc != y).astype(float)
    r = dict(ba_single=round(wba(y, pc), 4), fold_ba=[round(wba(y[fold == k], pc[fold == k]), 4) for k in range(5)],
             agree_Bn=round(float((Bn.argmax(1) == pc).mean()), 4), err_phi=round(float(np.corrcoef(eb, ec)[0, 1]), 4),
             acc_on_Bn_wrong=round(float(1 - ec[eb == 1].mean()), 4), G3_rho=g3_rho(lp, None, rs3))
    r['leak'] = bool(r['ba_single'] > 0.76)
    for bt, base in (('over_Bn', Bn), ('over_Bnl', Bnl), ('over_Cq_ref', Cq)):
        Cc, w = nested(base, lp, allr); r[bt] = dict(w=w, **J.paired(y, base.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
    o, g = r['over_Bn'], r['over_Bnl']
    gates_ok = r['G3_rho'] >= 0.5 and not r['leak']
    if not gates_ok: v = 'GATE-FAIL'
    elif o['delta'] >= o['two_sd'] and o['ci95'][0] > 0 and g['delta'] > 0: v = 'PASS'
    elif last_q is not None and tag.startswith('main') and last_q > 0.02: v = '미결(예산 부족)'
    elif o['delta'] > 0: v = '묶음'
    else: v = '기각'
    r['spec_frame'] = 'adopt-candidate' if (o['delta'] >= 0.007 and o['ci95'][0] > 0) else ('bundle' if o['delta'] > 0 else 'reject')
    r['verdict'] = ('DRY ' if DRY else '') + v; res[tag] = r
    print(tag, r['verdict'], json.dumps(r), flush=True)
m = res['main_h89_oof']; o = m['over_Bn']
line = (f"판정 입력 v21-H89 Llama-3.2-3B NF4 LoRA 정직 5 fold OOF (Colab 이어 하기): {m['verdict']} — Bn 위 nested Δ {o['delta']:+.4f} [{o['ci95'][0]:+.4f}, {o['ci95'][1]:+.4f}] "
        f"(2 SD {o['two_sd']:.4f}), 고침 {o['fix']} / 망침 {o['brk']}, f {o['f']:.4f}, w {o['w']}; Bnl 위 Δ {m['over_Bnl']['delta']:+.4f}; "
        f"Cq 위 Δ {m['over_Cq_ref']['delta']:+.4f} [{m['over_Cq_ref']['ci95'][0]:+.4f}, {m['over_Cq_ref']['ci95'][1]:+.4f}]; 단독 BA {m['ba_single']} "
        f"(fold {m['fold_ba']}), err φ {m['err_phi']}, G3 ρ {m['G3_rho']}; Stage 1 {res['stage1']['rows']}행 마지막 1/4 {last_q}; "
        f"참고 Stage-1만 Bn Δ {res['ref_stage1_only']['over_Bn']['delta']:+.4f} 단독 {res['ref_stage1_only']['ba_single']}; spec 틀 {m['spec_frame']}")
# reference (not part of the verdict, design §5): with the H85 Gemma-2-9B OOF if it is on the server — H89 over Bn + nested H85
H85 = ROOT / 'out/v21/H85/pc/h85_oof.npz'
if H85.exists():
    B85, w85 = nested(Bn, load_line(H85), allr); Cc, w = nested(B85, load_line(PC / 'h89_oof.npz'), allr)
    res['ref_over_Bn_plus_h85'] = dict(base_ba=round(wba(y, B85.argmax(1)), 4), w85=w85, w=w, **J.paired(y, B85.argmax(1), Cc.argmax(1), G, np.random.RandomState(62)))
    line += f"; 참고 Bn+H85 위 Δ {res['ref_over_Bn_plus_h85']['delta']:+.4f}"
res['line'] = line; print(line)
out = ROOT / 'out/v21/H89/judge'; out.mkdir(parents=True, exist_ok=True)
(out / ('judge_h89_dry.json' if DRY else 'judge_h89.json')).write_text(json.dumps(res, indent=1, ensure_ascii=False))
