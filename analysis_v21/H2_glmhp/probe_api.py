"""v21-H2: sizes of the iq3xxs segment mirrors A attaches + NTL public kernel/dataset search for GLM precision words. 2 s apart."""
import sys, time, json
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
def call(f):
    for t in range(4):
        try: r = f(); time.sleep(2); return r
        except Exception as e:
            time.sleep(2)
            if '429' in repr(e): time.sleep(60); continue
            return e
out = {'mirrors': {}, 'kernels': {}, 'datasets': {}}
for ref in ['tbn12321/glm53-iq3xxs-segs-a-mirror2', 'tbn12321/glm53-iq3xxs-segs-b-mirror2', 'tbn12321/glm53-flash-iq3xxs-segs-mirror2']:
    r = call(lambda: api.dataset_list_files(ref, page_size=200))
    if isinstance(r, Exception): out['mirrors'][ref] = repr(r)[:200]; continue
    out['mirrors'][ref] = [dict(name=f.to_dict().get('name'), size=f.to_dict().get('totalBytes')) for f in (r.files or [])]
for q in ['q8', 'Q8_0', 'GLM-5.3 GGUF', 'glm precision', 'iq3', 'GLM likelihood', 'shookiyama', 't4f', 'kimi likelihood', 'qwen3.8-max likelihood']:
    r = call(lambda: api.kernels_list(competition='name-that-llm', search=q, page_size=50))
    out['kernels'][q] = repr(r)[:200] if isinstance(r, Exception) else [dict(ref=k.to_dict().get('ref'), title=k.to_dict().get('title'), last=str(k.to_dict().get('lastRunTime'))) for k in (r or [])]
for q in ['glm-5.3 gguf', 'glm53 q8', 'glm-5.3 q8', 'glm53 segs', 'GLM-5.3-Flash GGUF']:
    r = call(lambda: api.dataset_list(search=q, sort_by='updated'))
    out['datasets'][q] = repr(r)[:200] if isinstance(r, Exception) else [dict(ref=d.to_dict().get('ref'), size=d.to_dict().get('totalBytes'), upd=str(d.to_dict().get('lastUpdated'))) for d in (r or [])]
json.dump(out, open(sys.argv[1], 'w'), indent=1, default=str)
for ref, fs in out['mirrors'].items():
    if isinstance(fs, str): print(ref, fs); continue
    g = [f for f in fs if f['name'].endswith('.gguf')]
    print(ref, 'gguf', len(g), 'sum %.1f GB' % (sum(f['size'] for f in g) / 1e9), 'max %.1f GB' % (max(f['size'] for f in g) / 1e9), [f['name'] for f in g][:3], [f['name'] for f in fs if not f['name'].endswith('.gguf')])
for q, ks in out['kernels'].items():
    print('K', q, len(ks) if isinstance(ks, list) else ks); [print('   ', k) for k in (ks if isinstance(ks, list) else [])[:12]]
for q, ds in out['datasets'].items():
    print('D', q, len(ds) if isinstance(ds, list) else ds); [print('   ', d) for d in (ds if isinstance(ds, list) else [])[:15]]
