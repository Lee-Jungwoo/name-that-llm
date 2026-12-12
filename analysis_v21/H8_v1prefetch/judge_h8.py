"""v21-H8 판정(design.md eba1c9d 3장 식 그대로, 서버에서 받은 출력으로 다시 셈) + 실제 V1 실효 덮개 모의(보고만).

    .venv/bin/python -I analysis_v21/H8_v1prefetch/judge_h8.py out/v21/H8/kernel_out_p0 > analysis_v21/H8_v1prefetch/logs/judge_h8.log

게이트: (a) 두 모델 모두 prefetch 판 · 없음 판 scores npz(ids · offsets · tokens · scores · n_prefix) array_equal ∧ features.csv 바이트 같음
        (b) (T_없음 − T_prefetch) / T_없음 ≥ 0.15, T = Σ 두 모델 timing.json total_s
        (c) prefetch 두 판 (MemTotal − MemAvailable) 최대 < 27 GiB
모의: v21-H4 v1_regime.py 식(계획 = V1_COST 상수, Flash 계획 글 전부, GLM-5.3 상수로 다시 계획, 실측 속도로 shrink)에
      이 노드의 판별 고정 초(= total − GPU 바쁜 초) · 행당 초(= GPU 바쁜 초 / 행)를 넣음. 글이 80개라 prefetch가 숨길 틈이
      실제 V1보다 작음 → prefetch 쪽 고정 초는 과대(보수적).
"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(sys.argv[1]) / 'h8'
S = json.loads((OUT / 'summary.json').read_text())
R = S['runs']


def eq(model):
    a, b = OUT / f'{model}_none', OUT / f'{model}_prefetch'
    A, B = np.load(a / f'{model}_scores.npz', allow_pickle=True), np.load(b / f'{model}_scores.npz', allow_pickle=True)
    o = {k: bool(A[k].shape == B[k].shape and np.array_equal(A[k], B[k])) for k in ('ids', 'offsets', 'tokens', 'scores', 'n_prefix')}
    if A['scores'].shape == B['scores'].shape:
        o['scores_max_abs'] = float(np.nanmax(np.abs(A['scores'].astype(np.float64) - B['scores'].astype(np.float64))))
    o['features_bytes_equal'] = (a / f'{model}_features.csv').read_bytes() == (b / f'{model}_features.csv').read_bytes()
    o['equal'] = all(o[k] for k in ('ids', 'offsets', 'tokens', 'scores', 'n_prefix', 'features_bytes_equal'))
    return o


print('== node', json.dumps(S['node']))
for k, v in R.items():
    print(f"== run {k}: code {v.get('code')} texts {v.get('n_done')}/{v.get('n_texts')} rows {v.get('n_rows')} total {v.get('total_s', float('nan')):.0f} s "
          f"tokenize {v.get('tokenize_s', float('nan')):.0f} load(ready) {v.get('sum_load_s', float('nan')):.0f} seg {v.get('sum_dt_s', float('nan')):.0f} "
          f"busy {v.get('sum_busy_s', float('nan')):.0f} RAM max {v.get('ram_used_max_gib', float('nan')):.1f} GiB cached max {v.get('cached_max_gib', float('nan')):.1f} GiB "
          f"drop_caches rc {v.get('drop_caches_rc')} seq_batch_reduced {v.get('seq_batch_reduced_to')}")
    if v.get('prefetch_mb_s'):
        print('   prefetch MB/s', {f: round(x, 1) for f, x in v['prefetch_mb_s'].items() if x})
    if v.get('seg_dt_s'):
        print('   seg dt', [round(x) for x in v['seg_dt_s']], '| load', [round(x) for x in v['seg_load_s']], '| busy', [round(x) for x in v['seg_busy_s']])
EQ = {m: eq(m) for m in ('flash', 'glm53')}
print('== bytes equal', json.dumps(EQ))
T_none = sum(R[f'{m}_none']['total_s'] for m in ('flash', 'glm53'))
T_pf = sum(R[f'{m}_prefetch']['total_s'] for m in ('flash', 'glm53'))
gain = (T_none - T_pf) / T_none
ram = max(R['flash_prefetch']['ram_used_max_gib'], R['glm53_prefetch']['ram_used_max_gib'])
a_ok, b_ok, c_ok = EQ['flash']['equal'] and EQ['glm53']['equal'], gain >= 0.15, ram < 27.0
verdict = 'PASS' if a_ok and b_ok and c_ok else 'FAIL'
print(f'== gate: (a) bytes equal {a_ok} | (b) T none {T_none:.0f} s, prefetch {T_pf:.0f} s, gain {gain:+.3f} (>= 0.15: {b_ok}) | '
      f'(c) RAM max {ram:.2f} GiB (< 27: {c_ok}) -> {verdict}  [kernel gate: {S["gate"]["verdict"]}]')
if not a_ok and all(EQ[m].get('scores_max_abs', 1) <= 1e-4 for m in EQ):
    print('== note: (a) fails with max |Δ| <= 1e-4 -> design 3: decision request to S1, not PASS')

# ---- 실제 V1 모의 (보고만)
N, RPT, RES, CAP = 4000, 154.0, 180.0, 0.40
C = dict(ff=638.4, rf=0.01172, fg=1325.7, rg=0.019489)


def node(arm):
    f, g = R[f'flash_{arm}'], R[f'glm53_{arm}']
    return dict(ff=f['total_s'] - f['sum_busy_s'], rf=f['sum_busy_s'] / f['n_rows'], fg=g['total_s'] - g['sum_busy_s'], rg=g['sum_busy_s'] / g['n_rows'])


def sim(real, window):
    left = window - RES
    n = min(int((left / 1.1 - C['ff'] - C['fg']) / ((C['rf'] + C['rg']) * RPT)), int(CAP * N))
    t_f = real['ff'] + real['rf'] * RPT * n
    m = min(n, int(((left - t_f) / 1.1 - C['fg']) / (C['rg'] * RPT)))
    return n, max(0, min(m, int((left - t_f - real['fg']) / (real['rg'] * RPT))))


for arm in ('none', 'prefetch'):
    nd = node(arm)
    print(f'== node model {arm}: Flash fixed {nd["ff"]:.0f} s row {nd["rf"]:.5f} | GLM-5.3 fixed {nd["fg"]:.0f} s row {nd["rg"]:.5f}')
    for w in (1.80, 2.10, 2.40):
        n, m = sim(nd, w * 3600)
        print(f'   V1 window {w:.2f} h: plan {n} ({n / N:.3f}) -> effective {m} ({m / N:.3f})')
json.dump(dict(verdict=verdict, gain=gain, T_none=T_none, T_prefetch=T_pf, ram_max_gib=ram, bytes_equal=EQ,
               node_none=node('none'), node_prefetch=node('prefetch')), open(Path(sys.argv[1]) / 'judge_h8.json', 'w'), indent=1)
print(f'판정 입력: v21-H8 P0 {verdict} — (a) {a_ok} (b) gain {gain:+.3f} (c) RAM {ram:.2f} GiB')
