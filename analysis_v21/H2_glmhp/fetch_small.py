"""v21-H2: download only the small files (README, LICENSE, SHA256SUMS, manifests, the 9 MB GGUF header shard) and list kernels. 2 s apart."""
import sys, time, json, os
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
lst, outdir = sys.argv[1], sys.argv[2]
o = json.load(open(lst))
tot = 0
for d in o['datasets']:
    ref = d['ref']; dd = os.path.join(outdir, ref.split('/')[1]); os.makedirs(dd, exist_ok=True)
    for f in d.get('files', []):
        if (f['size'] or 0) > 20_000_000: continue
        if os.path.exists(os.path.join(dd, f['name'])): continue
        for t in range(4):
            try:
                api.dataset_download_file(ref, f['name'], path=dd, quiet=True); break
            except Exception as e:
                if '429' in repr(e): time.sleep(60); continue
                print('ERR', ref, f['name'], repr(e)[:150]); break
        tot += f['size'] or 0
        time.sleep(2)
        print(ref, f['name'], f['size'], flush=True)
print('downloaded bytes', tot)
ks = api.kernels_list(user=sys.argv[3], page_size=100, sort_by='dateRun') or []
time.sleep(2)
kk = [dict(ref=k.to_dict().get('ref'), title=k.to_dict().get('title'), lastRunTime=str(k.to_dict().get('lastRunTime'))) for k in ks]
json.dump(kk, open(os.path.join(outdir, 'kernels.json'), 'w'), indent=1, default=str)
print('kernels', len(kk)); [print(' ', k) for k in kk]
