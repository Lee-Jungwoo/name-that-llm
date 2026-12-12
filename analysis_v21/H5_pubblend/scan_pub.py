"""v21-H5: public Code list for name-that-llm by score (top pages) + output file lists of chosen kernels. Read only, >=2 s between calls."""
import json, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
out = {'list': [], 'files': {}, 'errors': []}
for page in (1, 2, 3):
    try:
        for k in api.kernels_list(competition='name-that-llm', sort_by='scoreDescending', page=page, page_size=50) or []:
            d = k.to_dict(); out['list'].append(dict(rank=len(out['list']) + 1, ref=d.get('ref'), title=d.get('title'), lastRunTime=str(d.get('lastRunTime')), votes=d.get('totalVotes')))
    except Exception as e: out['errors'].append(('list', page, repr(e)[:160]))
    time.sleep(2.5)
for ref in sys.argv[2:]:
    try:
        r = api.kernels_output_list(ref) if hasattr(api, 'kernels_output_list') else None
    except Exception as e: r = None; out['errors'].append((ref, 'olist', repr(e)[:160]))
    try:
        r = api.kernels_list_files(ref, page_size=100)
        fs = getattr(r, 'files', None) or getattr(r, 'kernel_files', None) or r
        out['files'][ref] = [(f.to_dict() if hasattr(f, 'to_dict') else str(f)) for f in (fs or [])][:100]
    except Exception as e: out['errors'].append((ref, 'files', repr(e)[:200]))
    time.sleep(2.5)
json.dump(out, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False, default=str)
print(len(out['list']), 'kernels;', len(out['files']), 'file lists;', len(out['errors']), 'errors')
