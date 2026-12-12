"""v21-H2: list every public dataset of shookiyama (+ files, sizes). Read only; 2 s between API calls."""
import sys, time, json
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
user, out_path = sys.argv[1], sys.argv[2]
def call(f):
    for t in range(4):
        try: return f()
        except Exception as e:
            if '429' in repr(e): time.sleep(60); continue
            raise
    raise RuntimeError('429 x4')
out = {'user': user, 'datasets': []}
page = 1
refs = []
while True:
    xs = call(lambda: api.dataset_list(user=user, sort_by='updated', page=page)) or []
    time.sleep(2)
    if not xs: break
    for x in xs:
        d = x.to_dict(); refs.append(d)
    if len(xs) < 20: break
    page += 1
for d in refs:
    ref = d.get('ref')
    rec = dict(ref=ref, title=d.get('title'), lastUpdated=str(d.get('lastUpdated')), totalBytes=d.get('totalBytes'),
               license=d.get('licenseName'), version=d.get('currentVersionNumber'), isPrivate=d.get('isPrivate'))
    try:
        files, tok = [], None
        while True:
            r = call(lambda: api.dataset_list_files(ref, page_token=tok, page_size=200))
            time.sleep(2)
            for f in (r.files or []):
                fd = f.to_dict(); files.append(dict(name=fd.get('name'), size=fd.get('totalBytes'), created=str(fd.get('creationDate'))))
            tok = getattr(r, 'next_page_token', None) or getattr(r, 'nextPageToken', None)
            if not tok: break
        rec['files'] = files
    except Exception as e:
        rec['files_error'] = repr(e)[:200]
    out['datasets'].append(rec)
    json.dump(out, open(out_path, 'w'), indent=1, ensure_ascii=False, default=str)
    print(ref, rec.get('totalBytes'), len(rec.get('files', [])), rec.get('license'), rec['lastUpdated'], flush=True)
print('== DONE', len(out['datasets']))
