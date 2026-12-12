"""v21-H1 (c): public kernels and datasets of >=0.740 team members. Read only, resumable, slow (shared Kaggle rate limit)."""
import sys, time, json, os
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
users = [u.strip() for u in open(sys.argv[1]) if u.strip()]
path, budget = sys.argv[2], float(sys.argv[3])
out = json.load(open(path)) if os.path.exists(path) else {'done': [], 'kernels': [], 'datasets': [], 'errors': []}
T0 = time.time()
def call(f):
    for t in range(3):
        try: return f()
        except Exception as e:
            if '429' in repr(e): time.sleep(60); continue
            raise
    raise RuntimeError('429 x3')
for u in users:
    if u in out['done']: continue
    if time.time() - T0 > budget: break
    try:
        for k in call(lambda: api.kernels_list(user=u, page_size=100, sort_by='dateRun')) or []:
            d = k.to_dict(); out['kernels'].append(dict(user=u, ref=d.get('ref'), title=d.get('title'), lastRunTime=str(d.get('lastRunTime')), votes=d.get('totalVotes')))
    except Exception as e: out['errors'].append((u, 'k', repr(e)[:120]))
    time.sleep(2)
    try:
        for x in call(lambda: api.dataset_list(user=u, sort_by='updated')) or []:
            d = x.to_dict(); out['datasets'].append(dict(user=u, ref=d.get('ref'), title=d.get('title'), lastUpdated=str(d.get('lastUpdated')), size=d.get('totalBytes')))
    except Exception as e: out['errors'].append((u, 'd', repr(e)[:120]))
    time.sleep(2)
    out['done'].append(u)
    json.dump(out, open(path, 'w'), indent=1, ensure_ascii=False)
print('done users', len(out['done']), '/', len(users), 'kernels', len(out['kernels']), 'datasets', len(out['datasets']), 'errors', len(out['errors']))
if len(out['done']) == len(users): print('== SCAN DONE ==')
