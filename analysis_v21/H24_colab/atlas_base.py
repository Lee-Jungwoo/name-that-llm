"""v21-H24 ATLAS 카드 공용: H34 기준 B(measure_h34.py 줄 그대로) + q38r4 nested = 'B + q38r4' 바탕과 행 고르기.
  python atlas_base.py rows   → out/v21/H24/atlas/{rows_gpt.npy, rows_claude.npy, rows_ref.npy, rows_meta.json}"""
import json, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
import judge_h20 as J  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402
OUT = ROOT / 'out/v21/H24/atlas'


def base():
    tr, S0m, y, fold = J.load_base(); ids = tr.id.astype(str).values; N = len(y)
    R = {n: J.lsm(np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz')['logits'].astype(np.float64)) for n in J.READERS}
    spine = J.lsm((3 * R['q14v5'] + 2 * R['q8v5'] + R['ll8v5']) / 6)
    bank = np.load(ROOT / 'out/v20/H9/dl/stage1_10model_oof_bank.npz', allow_pickle=True)
    bl = [str(x) for x in bank['labels']]; perm = [bl.index(l) for l in LABELS]
    pos = {s: i for i, s in enumerate(bank['ids'].astype(str))}; ix = np.array([pos[s] for s in ids])
    def lp(p):
        p = p[ix][:, perm].astype(np.float64)
        return J.lsm(p) if p.min() < 0 else np.log(np.clip(p / p.sum(1, keepdims=True), 1e-6, 1))
    nq8 = lp(bank['m_nq8'])
    pb = np.load(ROOT / 'out/v21/H5/dl/pb115_L160_max_diverse_oofs.npz', allow_pickle=False); assert (pb['y'] == bank['y']).all()
    PBmt = lp(pb['mt_lr'])
    g = np.round(np.arange(0, 2.01, 0.1), 2)
    def nested(b0, add, sel, grid=g):
        out = b0.copy(); ws = []
        for k in range(5):
            a = sel & (fold != k); b = sel & (fold == k)
            if b.sum() == 0: continue
            w = max(grid, key=lambda w: (wba(y[a], (b0[a] + w * add[a]).argmax(1)), -w)); ws.append(float(w)); out[b] = b0[b] + w * add[b]
        return out, ws
    allr = np.ones(N, bool)
    S1, _ = nested(spine, nq8, allr); B, _ = nested(S1, PBmt, allr)
    assert abs(wba(y, B.argmax(1)) - 0.7109) <= 0.001, 'B 재현 실패'
    z = np.load(ROOT / 'out/v21/H34/dl/code/oof__q38r4__oof.npz', allow_pickle=False); lab = [str(x) for x in z['labels']]
    assert (z['ids'].astype(str) == ids).all()
    q38 = J.lsm(z['lp'][:, [lab.index(l) for l in LABELS]].astype(np.float64))
    BQ, wq = nested(B, q38, allr)
    return dict(tr=tr, y=y, fold=fold, ids=ids, G=tr.prompt_id.values, B=B, BQ=J.lsm(BQ), wq=wq, nested=nested, wba=wba, LABELS=LABELS, J=J)


FAMC = {f: [i for i, l in enumerate(LABELS) if l.startswith(f)] for f in ('gpt', 'claude')}
TOPK = {'gpt': 2, 'claude': 3}   # atl_fusion_s1_s1set4_t4.json

if __name__ == '__main__' and sys.argv[1:] == ['rows']:
    b = base(); BQ = b['BQ']; OUT.mkdir(parents=True, exist_ok=True)
    srt = np.sort(BQ, 1); conf = srt[:, -1] - srt[:, -2]
    meta = dict(ba_B=round(b['wba'](b['y'], b['B'].argmax(1)), 4), ba_BQ=round(b['wba'](b['y'], BQ.argmax(1)), 4), wq=b['wq'])
    for f, k in TOPK.items():
        top = np.argsort(-BQ, 1)[:, :k]; sel = np.flatnonzero(np.isin(top, FAMC[f]).any(1))
        sel = sel[np.argsort(conf[sel], kind='stable')]          # 낮은 확신 먼저(부분 결과도 쓸모 있게)
        np.save(OUT / f'rows_{f}.npy', sel); meta[f'n_{f}'] = int(len(sel))
    ref = np.load(ROOT / 'out/v21/H24/atlas/dl/atl_ref16_t4.npz'); np.save(OUT / 'rows_ref.npy', ref['rows'].astype(int))
    assert (ref['ids'].astype(str) == b['ids'][ref['rows']]).all(), 'ref 행 id 다름'
    (OUT / 'rows_meta.json').write_text(json.dumps(meta, indent=1)); print(meta)
