"""v21-H2: file lists of IQ4_XS / Q8 GLM-5.3 candidates and the public kernels that attach them. 2 s apart."""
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
out = {'files': {}, 'users_of': {}, 'search': {}}
refs = ['tbn12321/glm53-iq4xs-segs-a-mirror2', 'tbn12321/glm53-iq4xs-segs-b-mirror2', 'kilupy/ntl-glm53-q8-1', 'kilupy/ntl-glm53-q8-5']
for ref in refs:
    r = call(lambda: api.dataset_list_files(ref, page_size=200))
    out['files'][ref] = repr(r)[:200] if isinstance(r, Exception) else [dict(name=f.to_dict().get('name'), size=f.to_dict().get('totalBytes')) for f in (r.files or [])]
    m = call(lambda: api.dataset_list(search=ref.split('/')[1], user=ref.split('/')[0]))
    if not isinstance(m, Exception):
        for d in m or []:
            dd = d.to_dict()
            if dd.get('ref') == ref: out['files'][ref + '#meta'] = dict(license=dd.get('licenseName'), upd=str(dd.get('lastUpdated')), size=dd.get('totalBytes'), version=dd.get('currentVersionNumber'))
for ref in refs[:3] + ['shookiyama/ntl-w-g8-a', 'shookiyama/ntl-w-f8-a', 'shookiyama/ntl-t4f-p1', 'shookiyama/ntl-t4f-p2', 'shookiyama/ntl-t4f-p3']:
    r = call(lambda: api.kernels_list(dataset=ref, page_size=50))
    out['users_of'][ref] = repr(r)[:200] if isinstance(r, Exception) else [dict(ref=k.to_dict().get('ref'), title=k.to_dict().get('title'), last=str(k.to_dict().get('lastRunTime'))) for k in (r or [])]
for q in ['glm53 iq4xs', 'flash iq4xs', 'glm53 flash q8', 'glm53 q6', 'glm53 q4_k']:
    r = call(lambda: api.dataset_list(search=q, sort_by='updated'))
    out['search'][q] = repr(r)[:200] if isinstance(r, Exception) else [dict(ref=d.to_dict().get('ref'), size=d.to_dict().get('totalBytes'), upd=str(d.to_dict().get('lastUpdated'))) for d in (r or [])]
json.dump(out, open(sys.argv[1], 'w'), indent=1, default=str)
for ref, fs in out['files'].items():
    if isinstance(fs, (str, dict)): print(ref, fs); continue
    g = [f for f in fs if (f['size'] or 0) > 1e8]
    print(ref, 'big', len(g), 'sum %.1f GB' % (sum(f['size'] for f in g) / 1e9), [f['name'] for f in g][:12], 'small', [(f['name'], f['size']) for f in fs if (f['size'] or 0) <= 1e8])
for ref, ks in out['users_of'].items():
    print('USED BY', ref, len(ks) if isinstance(ks, list) else ks); [print('   ', k) for k in (ks if isinstance(ks, list) else [])[:15]]
for q, ds in out['search'].items():
    print('D', q, len(ds) if isinstance(ds, list) else ds); [print('   ', d) for d in (ds if isinstance(ds, list) else [])[:10]]
