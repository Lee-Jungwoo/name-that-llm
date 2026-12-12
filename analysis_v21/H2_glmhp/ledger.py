"""v21-H2 R43 time ledger: V1 cover in A's window if GLM-5.3 / Flash segments get higher precision.
Model = A's own v1_stage estimate: 1.1*(fixed_f + fixed_g + (row_f + row_g)*rows) <= window.
Fixed (weight read) scales with segment bytes (measured iq3: 278.1 GB <-> 1325.7 s, ~210 MB/s); row cost x1.0 / x1.3."""
import json
C = dict(fixed_f=638.4, row_f=0.01172, fixed_g=1325.7, row_g=0.019489)   # V46 cell 28 V1_COST
WINDOW, A_TEXTS, A_COVER = 2.10 * 3600, 985, 0.246                          # v20-T design 7.4 row 1 (A ledger)
N_TEST = round(A_TEXTS / A_COVER)
r = (WINDOW / 1.1 - C['fixed_f'] - C['fixed_g']) / (C['row_f'] + C['row_g']) / A_TEXTS   # rows per covered text, calibrated
GB = dict(g_iq3=278.1, g_iq4=360.8, g_q8k=790.8, g_q8s=801.0, f_iq3=117.6, f_q8s=341.0)  # API file lists (logs/probe_api*.log, list_shookiyama.log)
NSEG = dict(g_iq3=19, g_iq4=39, g_q8k=78, g_q8s=17, f_iq3=6, f_q8s=8)
SEG_OVH = 5.0   # s per extra segment (context set-up), assumed
def fixed(kind, base_fixed, base_kind):
    return base_fixed * GB[kind] / GB[base_kind] + SEG_OVH * max(NSEG[kind] - NSEG[base_kind], 0)
print(f'calibration: N_TEST ~{N_TEST}, rows per covered text {r:.1f} (A: {A_TEXTS} texts in {WINDOW:.0f} s)')
rows_out = []
for g in ('g_iq3', 'g_iq4', 'g_q8k', 'g_q8s'):
    for f in ('f_iq3', 'f_q8s'):
        for rf in (1.0, 1.3):
            fg, ff = fixed(g, C['fixed_g'], 'g_iq3'), fixed(f, C['fixed_f'], 'f_iq3')
            rg = C['row_g'] * (rf if g != 'g_iq3' else 1.0); rff = C['row_f'] * (rf if f != 'f_iq3' else 1.0)
            n = max(0.0, (WINDOW / 1.1 - fg - ff) / ((rg + rff) * r))
            n = min(n, 0.40 * N_TEST)  # --max-cover 0.40
            rows_out.append(dict(glm=g, flash=f, row_x=rf, fixed_g=round(fg), fixed_f=round(ff), texts=int(n), cover=round(n / N_TEST, 3)))
            if g == 'g_iq3' and f == 'f_iq3' and rf == 1.3: continue
            print(f'{g:6s} {f:6s} row x{rf:.1f}: fixed glm {fg:6.0f} s flash {ff:5.0f} s -> V1 texts {n:5.0f}, cover {n / N_TEST:6.1%}'
                  + ('  <20% R43 BLOCK' if n / N_TEST < 0.20 else ('  (20-22% tight)' if n / N_TEST < 0.22 else '')))
# train re-score (R51): 2,699 rows, avg rows/text from v19-H7 probe (200 texts, 29,087 rows), and P0 900 top-GLM-mass rows at r
r_tr = 29087 / 200
print(f'train rows/text {r_tr:.1f}')
for g in ('g_iq3', 'g_iq4', 'g_q8k'):
    for rf in (1.0, 1.3):
        x = rf if g != 'g_iq3' else 1.0
        fg = fixed(g, C['fixed_g'], 'g_iq3')
        full = fg + C['row_g'] * x * 2699 * r_tr; p0 = fg + C['row_g'] * x * 900 * r
        if g == 'g_iq3' and rf == 1.3: continue
        print(f'{g:6s} row x{rf:.1f}: train 2,699 GLM-5.3 {full / 3600:4.2f} h | P0 900 rows {p0 / 3600:4.2f} h')
json.dump(rows_out, open('analysis_v21/H2_glmhp/logs/ledger.json', 'w'), indent=1)
print('== LEDGER DONE ==')
