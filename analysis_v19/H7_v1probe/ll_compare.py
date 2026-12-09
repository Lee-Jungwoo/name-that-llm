"""v19-H7 (added after the results): per-text likelihood features of the probe's no-pack and pack runs against the
public train features the V1 head is fit on (lumibee/ntl-prefixb-full-115, CC0; computed with seq-batch 8).

    .venv/bin/python analysis_v19/H7_v1probe/ll_compare.py out/v19/H7/kernel_out_v1probe2/h7 out/v19/H7/pb115
"""
import sys

import pandas as pd

D, PUB = sys.argv[1], sys.argv[2]
for m in ('glm53', 'flash'):
    P = pd.read_csv(f'{PUB}/{m}_features.csv', dtype={'id': str}).set_index('id')
    a = pd.read_csv(f'{D}/{m}_nopack/{m}_features.csv', dtype={'id': str}).set_index('id')
    b = pd.read_csv(f'{D}/{m}_pack/{m}_features.csv', dtype={'id': str}).set_index('id').loc[a.index]
    P = P.loc[a.index]
    print(m, 'texts', len(a), '| n_tok equal: public/nopack', (P.n_tok == a.n_tok).mean(), 'public/pack', (P.n_tok == b.n_tok).mean())
    for c in ('lp_mean', 'fdg', 'ent_mean', 'top1', 'z_mean'):
        da, db, dab = (a[c] - P[c]).abs(), (b[c] - P[c]).abs(), (a[c] - b[c]).abs()
        print(f'  {c:8s} |nopack-public| median {da.median():.2e} p90 {da.quantile(.9):.2e} n>1e-3 {(da > 1e-3).sum():3d} | '
              f'|pack-public| median {db.median():.2e} p90 {db.quantile(.9):.2e} n>1e-3 {(db > 1e-3).sum():3d} | '
              f'|nopack-pack| median {dab.median():.2e} | public sd {P[c].std():.3f}')
