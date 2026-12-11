"""v20-H17: survey.md 표 재료(작은 csv, 커밋함) 만들기. 입력은 out/v20/H17/(git 밖).
    nice -n 10 .venv/bin/python -I analysis_v20/H17_datasurvey/tables.py
"""
import csv, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; H = ROOT / 'out/v20/H17'; O = Path(__file__).resolve().parent
sys.path.insert(0, str(O)); from scan import LAB
A = pd.read_parquet(H / 'rows.parquet', columns=['ds', 'key', 'model'])
E = pd.read_parquet(H / 'rows_extra.parquet', columns=['ds', 'view', 'key', 'model'])
E = E[E.view != 'short']; E['ds'] = E.ds.where(E.view != 'quarantine_luna', E.ds + ' [quarantine_luna]')
R = pd.concat([A, E[['ds', 'key', 'model']]]).drop_duplicates(['ds', 'key'])
L = R.groupby(['ds', 'model']).size().unstack(fill_value=0).reindex(columns=LAB, fill_value=0)
L.to_csv(O / 'per_ds_labels.csv')
T = pd.read_csv(H / 'per_ds2.csv', index_col=0)
M = pd.read_csv(H / 'meta_table.csv').set_index('ref')
hits = {r[0]: r for r in csv.reader(open(H / 'all_hits.csv')) if len(r) >= 4}
N = pd.read_parquet(H / 'new_keys.parquet', columns=['origin', 'style', 'wband', 'agg_only'])
nn = N[N['style'] == 'ntl'].groupby('origin').agg(new_ntl=('wband', 'size'), new_30_300=('wband', lambda s: int((s == '30-300').sum())))
base = lambda d: d.split(' [')[0]
rows = []
for d in T.index:
    if d.endswith('[short]'):
        continue
    b = base(d); h = hits.get(b, ['', '', '', ''])
    lic = M.license.get(b, '') if b in M.index else ''
    rows.append(dict(slug=d, owner=b.split('/')[0], updated=(M.updated.get(b) if b in M.index else h[3][:16]) or '', license=lic,
                     ukeys=int(T.loc[d, 'rows']), labels=int(T.loc[d, 'labels']), lab_min=int(L.loc[d].min()) if d in L.index else 0,
                     lab_max=int(L.loc[d].max()) if d in L.index else 0, in_pool22_keys=int(T.loc[d, 'p22']), traintest_keys=int(T.loc[d, 'tt']),
                     outside=int(T.loc[d, 'out']), agg=bool(T.loc[d, 'aggr']), new_ntl=int(nn.new_ntl.get(d, 0)), new_30_300=int(nn.new_30_300.get(d, 0))))
S = pd.DataFrame(rows).sort_values(['new_ntl', 'outside'], ascending=False)
S.to_csv(O / 'survey_table.csv', index=False)
print(len(S)); print(S.head(5).to_string())
# 판 22 출처의 판 22 뒤 갱신
src = set(open(H / 'pool22_sources.txt').read().split('\n'))
up = [(s, hits[s][3][:16]) for s in sorted(src) if s in hits and hits[s][3][:10] > '2026-12-08']
print('판 22(12-08) 뒤 갱신된 판 22 출처:', up)
