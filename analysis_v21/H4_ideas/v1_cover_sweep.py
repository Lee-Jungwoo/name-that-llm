"""v21-H4: V1(GLM 우도) 덮개를 바꾸면 BA가 얼마나 움직이나 — v20-H5 V1 대리(refit_heads.v1_proxy, A 셀 29 바이트 사본 식) 재사용, 새 맞춤 없음.

    nice -n 10 .venv/bin/python -I analysis_v21/H4_ideas/v1_cover_sweep.py > analysis_v21/H4_ideas/logs/v1_cover_sweep.log

사전 분포 둘: (가) v20-H5와 같은 v11 SK(ntl_eval Base, 공식 fold) — 재현 점검: 덮개 0.25 BA 0.6950, 0.40 BA 0.6972 와 같아야 함.
(나) A 근사(L24 세 칸 B0 정직 OOF, A 무게 3/2/1) + ntl_eval SK 꼴 Sinkhorn(0.30 끌기는 노트북 값이지만 여기서는 ntl_eval.SK 그대로).
V1 머리 OOF(p18, l54) = out/v20/H5/refit/base_oof.npz(공개 PB-115 특징, 공식 fold 정직 OOF).
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H5_apfull'))
import refit_heads as R  # noqa: E402
ne = R.ne
from scipy.special import log_softmax  # noqa: E402

COVERS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.246, 0.30, 0.35, 0.40, 0.50)


def boot(y, a, b, groups, n=1000):
    rs = np.random.RandomState(0); G = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in G}; ds = []
    for _ in range(n):
        r = np.concatenate([idx[g] for g in rs.choice(G, len(G))]); ds.append(ne.wba(y[r], b[r]) - ne.wba(y[r], a[r]))
    return np.percentile(ds, 2.5), np.percentile(ds, 97.5)


def sweep(tag, zl, y, p18, l54, model, groups):
    print(f'\n== {tag}: 사전 BA {ne.wba(y, zl.argmax(1)):.4f}')
    preds = {}
    for c in COVERS:
        if c == 0: preds[c] = zl.argmax(1); continue
        pred, info = R.v1_proxy(zl, np.log(p18), l54, c, model); preds[c] = pred
    ref = preds[0.246]
    for c in COVERS:
        f = float((preds[c] != ref).mean()); d = ne.wba(y, preds[c]) - ne.wba(y, ref)
        lo, hi = boot(y, ref, preds[c], groups) if c != 0.246 else (0, 0)
        print(f'  덮개 {c:.3f}: BA {ne.wba(y, preds[c]):.4f}  vs 0.246 Δ {d:+.4f} [{lo:+.4f},{hi:+.4f}]  f {f:.3f}  SD(mde) {(f / 1600) ** .5:.4f}')
    return {c: ne.wba(y, p) for c, p in preds.items()}


def main():
    model = json.loads((ROOT / 'out/v20/H5/payload/ll_model.json').read_text())
    d = np.load(ROOT / 'out/v20/H5/refit/base_oof.npz', allow_pickle=True)
    B = ne.Base(); assert (d['y'] == B.y).all() and list(d['ids'].astype(str)) == list(np.asarray(B.ids).astype(str))
    tr = R.pd.read_csv(R.TRAIN_CSV, dtype={'id': str}).set_index('id').loc[list(B.ids)]
    groups = tr.prompt_id.values
    zl, sk = R.prior(B)
    out = {'v11_SK': sweep('(가) v11 SK 사전(v20-H5 재현)', zl, B.y, d['p18'], d['l54'], model, groups)}
    # (나) A 근사
    sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); import judge_h20 as J
    trj = R.pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); WA = {'q14v5': 3.0, 'q8v5': 2.0, 'll8v5': 1.0}
    L = 0
    for n in J.READERS:
        z = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True)
        assert [str(x) for x in z['labels']] == ne.LABELS; L = L + WA[n] * J.lsm(z['logits'].astype(np.float64))
    pos = {i: k for k, i in enumerate(trj.id.astype(str))}; ix = np.array([pos[str(i)] for i in B.ids])
    LA = J.lsm(L)[ix]
    zA = log_softmax(ne.sinkhorn_balance(LA, **ne.SK), 1)
    out['A_approx'] = sweep('(나) A 근사(L24 세 칸 3/2/1) + SK', zA, B.y, d['p18'], d['l54'], model, groups)
    json.dump({k: {str(c): round(v, 4) for c, v in o.items()} for k, o in out.items()}, open(ROOT / 'analysis_v21/H4_ideas/v1_cover_sweep.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
