"""v21-H16 카드 1 P0 판정(문턱은 design.md 2장, 결과 전 고정). usage: python judge_h16.py OUTDIR  (OUTDIR = out/v21/H16)"""
import json, statistics as st, sys, glob, os
d = sys.argv[1]
b = json.load(open(os.path.join(d, 'build.json')))
runs = {k: [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, f'load_{k}_*.json')))] for k in ('orig', 'trunc')}
assert runs['orig'] and runs['trunc'], 'load json 없음'
med = lambda k, f: st.median(r[f] for r in runs[k])
rb_o, rb_t, s_o, s_t = med('orig', 'read_bytes'), med('trunc', 'read_bytes'), med('orig', 'load_s'), med('trunc', 'load_s')
valid = rb_o >= 0.5 * b['kept_tensor_bytes']          # 관문 V: page cache가 비워져 차가운 읽기였음
same_par = len({r['param_sha256'] for r in runs['orig'] + runs['trunc']}) == 1
fs = {r.get('feat_sha256') for r in runs['orig'] + runs['trunc'] if r.get('feat_sha256')}
same_feat = (len(fs) == 1) if fs else None
a_ok = same_par and same_feat is not False
b_ok = rb_t <= 0.80 * rb_o
c_ok = s_t <= 0.85 * s_o
verdict = 'INVALID' if not valid else ('PASS' if (a_ok and b_ok and c_ok) else 'FAIL')
r = dict(verdict=verdict, valid_cold=valid, a_same_params=same_par, a_same_feat=same_feat, b_read_ratio=round(rb_t / max(1, rb_o), 4),
         c_time_ratio=round(s_t / max(1e-9, s_o), 4), read_bytes_orig_med=rb_o, read_bytes_trunc_med=rb_t, load_s_orig_med=s_o, load_s_trunc_med=s_t,
         kept_tensor_bytes=b['kept_tensor_bytes'], all_tensor_bytes=b['all_tensor_bytes'], unused_frac=round(1 - b['kept_tensor_bytes'] / b['all_tensor_bytes'], 4),
         n_runs={k: len(v) for k, v in runs.items()}, device={r_['device'] for r_ in runs['orig'] + runs['trunc']}.pop())
json.dump(r, open(os.path.join(d, 'verdict.json'), 'w'), indent=1)
print('== H16 P0', verdict, json.dumps(r))
