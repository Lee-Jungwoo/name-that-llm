"""v19-H7: from the probe's summary.json, simulate ApackDc's V1 stage (design.md 5) and print the verdict input.

    .venv/bin/python analysis_v19/H7_v1probe/analyze_v1probe.py out/v19/H7/kernel_out_v1probe/h7/summary.json

Plan (prefix_variant_stage.py): n = #texts with 1.1 * (Ff + Fg + c * (rf + rg) * cum) <= left (cap 40 %), Flash with
budget left - reserve_flash, then GLM-5.3 re-planned (only shrinks) with budget = left. Inside a run_pipeline.py call
(--pack: no shrink) the call stops with exit 3 if, after any segment, mean(segment times) * (rest + 1) > time left,
or if it runs past its budget. Either way the kernel falls back to S10 (V1 lost).

Two ways to get the real times (design.md 5):
  (A) relative: glm689's constants (seq-batch 8, measured in the scoring runs) with the row part divided by the
      measured pack ratio s of that model; spread over the segments like the probe's pack run.
  (B) absolute: the probe's pack run itself, segment k = load_k + compute_k * rows / probe_rows.
"""
import json
import math
import sys

import numpy as np

CONST = dict(Ff=638.4, rf=0.01172, Fg=1325.7, rg=0.019489)   # glm689 (A, A', ApackD use these; ApackDc rows x 0.83)
LEFT_DC = 6480.0          # V1 window of D''/ApackD/ApackDc (H6 design 3: S10 6.7h, 27B 0.25h, deadline 8.8h, reserve 180 s)
LEFT_A = 7380.0           # A / A'
N_TEST, ROWS_PER_TEXT, MAX_COVER, MIN_TEXTS = 4000, 154.0, 0.40, 50


def plan_n(left, c, rows_per_text=ROWS_PER_TEXT):
    cum = rows_per_text * np.arange(1, N_TEST + 1)
    fits = 1.1 * (CONST['Ff'] + CONST['Fg'] + c * (CONST['rf'] + CONST['rg']) * cum) <= left
    return int(min(fits.sum(), int(MAX_COVER * N_TEST)))


def run_call(seg_times, other_s, budget):
    """seg_times: list of seconds per segment; other_s: tokenize + features (before/after). -> (ok, elapsed, why)."""
    t = other_s * 0.5   # tokenize before the segments (about half of the non-segment time), features after
    done = []
    for k, dt in enumerate(seg_times):
        if t + dt > budget:
            return False, budget, f'timeout in segment {k + 1}'
        t += dt
        done.append(dt)
        rest = len(seg_times) - k - 1
        proj = float(np.mean(done)) * (rest + (1 if rest > 0 else 0))
        if proj > budget - t:
            return False, t, f'projection after segment {k + 1}: {proj:.0f} s > {budget - t:.0f} s left'
    t += other_s * 0.5
    return t <= budget, t, ''


def seg_model(run, mode, model, s_model=None):
    """Function rows -> list of segment times for one model, by (A) or (B)."""
    load = np.array(run['seg_load_s'], float)
    comp = np.array(run['seg_compute_s'], float) if run.get('split', 'ready') == 'ready' else np.array(run['seg_compute_util_s'], float)
    if run.get('split') == 'util':
        load = np.array(run['seg_dt_s'], float) - comp
    rows0 = run['n_rows']
    other = run['total_s'] - float(np.sum(run['seg_dt_s']))
    if mode == 'B':
        return (lambda rows: list(load + comp * rows / rows0)), other
    if mode == 'C':   # added after the results (stricter): GPU-busy decode scales with rows, the idle pause after
        util = np.array(run['seg_compute_util_s'], float)   # "context ready" (~65-70 s in many segments) does not
        stall = np.clip(np.array(run['seg_compute_s'], float) - util, 0, None)
        return (lambda rows: list(load + stall + util * rows / rows0)), other
    F, r = (CONST['Ff'], CONST['rf']) if model == 'flash' else (CONST['Fg'], CONST['rg'])
    if mode == 'A2':   # added after the results: rows spread by GPU-busy (decode) shares, not by shares with the pauses
        comp = np.array(run['seg_compute_util_s'], float)
    wl, wc = load / load.sum(), comp / comp.sum()
    return (lambda rows: list(wl * (F - other) + wc * r * rows / s_model)), other


def simulate(left, c, segf, segg, other_f, other_g, real_over_plan):
    n = plan_n(left, c)
    cum = ROWS_PER_TEXT * np.arange(1, N_TEST + 1)
    out = {'c': c, 'left': left, 'n_plan': n}
    reserve_flash = 1.05 * (CONST['Fg'] + c * CONST['rg'] * cum[min(MIN_TEXTS, n) - 1])
    ok, tf, why = run_call(segf(cum[n - 1] * real_over_plan), other_f, left - reserve_flash)
    out.update(flash_s=tf, flash_budget=left - reserve_flash)
    if not ok:
        out.update(status='fallback_s10', why='flash ' + why, total_s=tf, margin=float('nan'))
        return out
    lg = left - tf
    m = int(min(n, (1.1 * (CONST['Fg'] + c * CONST['rg'] * cum[:n]) <= lg).sum()))
    out['n_glm53'] = m
    if m < MIN_TEXTS:
        out.update(status='fallback_s10', why='glm53 re-plan < 50', total_s=tf, margin=float('nan'))
        return out
    ok, tg, why = run_call(segg(cum[m - 1] * real_over_plan), other_g, lg)
    out.update(glm53_s=tg, glm53_budget=lg, total_s=tf + tg, glm53_margin=(lg - tg) / lg,
               margin=(left - tf - tg) / left, status='applied' if ok else 'fallback_s10', why=('glm53 ' + why) if not ok else '')
    return out


def fmt(o):
    keys = ('c', 'n_plan', 'n_glm53', 'flash_s', 'flash_budget', 'glm53_s', 'glm53_budget', 'total_s', 'margin', 'glm53_margin', 'status', 'why')
    return ' '.join(f'{k}={o[k]:.4g}' if isinstance(o.get(k), float) else f'{k}={o.get(k)}' for k in keys if k in o)


def main():
    S = json.load(open(sys.argv[1]))
    R = S['runs']
    print('== H7 analysis ==')
    for k, v in R.items():
        print(k, {x: v.get(x) for x in ('code', 'n_texts', 'n_rows', 'total_s', 'tokenize_s', 'sum_load_s', 'sum_compute_s',
                                        'fixed_s', 'row_s', 'row_s_util', 'split', 'gpu_max_mib', 'seq_batch_reduced_to', 'skipped')})
    print('ratio', S['ratio'])
    need = all(R[f'{m}_{p}'].get('code') == 0 for m in ('glm53', 'flash') for p in ('nopack', 'pack'))
    if not need:
        print('판정 입력: 미결 — 네 판 중 끝나지 않은 판 있음', {k: v.get('code', v.get('skipped')) for k, v in R.items()})
        return
    sf, sg = S['ratio']['flash']['row'], S['ratio']['glm53']['row']
    s = S['ratio']['combined_row']
    rop = float(np.mean([R[k]['real_over_plan_rows'] for k in R]))
    print(f's_flash {sf:.4f}  s_glm53 {sg:.4f}  s(combined) {s:.4f}  real/plan rows {rop:.4f}')

    # design 5 (A) in its one-line form (H6 design 3): actual = 1964 + 984 x 4.81 / s
    n_dc = plan_n(LEFT_DC, 0.83)
    per_text = (CONST['rf'] + CONST['rg']) * ROWS_PER_TEXT
    act_line = CONST['Ff'] + CONST['Fg'] + n_dc * per_text / s
    margin_line = (LEFT_DC - act_line) / LEFT_DC
    print(f'(A-line) ApackDc n={n_dc} actual={act_line:.0f} s of {LEFT_DC:.0f} s -> margin {margin_line:+.2%} (breakeven s={n_dc * per_text / (LEFT_DC - CONST["Ff"] - CONST["Fg"]):.4f})')

    sims = {}
    for mode in ('A', 'B'):
        segf, of = seg_model(R['flash_pack'], mode, 'flash', sf)
        segg, og = seg_model(R['glm53_pack'], mode, 'glm53', sg)
        rr = rop if mode == 'B' else 1.0   # (A): glm689's constants are per planned row already
        for name, left, c in (('ApackDc', LEFT_DC, 0.83), ('ApackD', LEFT_DC, 1.0), ("A'", LEFT_A, 1.0)):
            o = simulate(left, c, segf, segg, of, og, rr)
            sims[(mode, name)] = o
            print(f'({mode}) {name}: {fmt(o)}')
        # c*: the smallest c (0.01 steps, most cover) with total margin >= 5 % and no exit 3
        cstar = None
        for c in np.round(np.arange(0.70, 1.2001, 0.01), 2):
            o = simulate(LEFT_DC, float(c), segf, segg, of, og, rr)
            if o['status'] == 'applied' and o['margin'] >= 0.05:
                cstar = (float(c), o)
                break
        sims[(mode, 'cstar')] = cstar
        print(f'({mode}) c* (margin >= 5 %, LEFT {LEFT_DC:.0f}): ' + (fmt(cstar[1]) if cstar else 'none in 0.70..1.20'))

    # ---- added after the results (stricter reading; not the pre-registered verdict input) ----
    sfu, sgu = S['ratio']['flash']['row_util'], S['ratio']['glm53']['row_util']
    s_u = (CONST['rf'] + CONST['rg']) / (CONST['rf'] / sfu + CONST['rg'] / sgu)
    act_u = CONST['Ff'] + CONST['Fg'] + n_dc * per_text / s_u
    print(f'[after results] decode-only ratios: Flash {sfu:.4f}, GLM-5.3 {sgu:.4f}, weighted s_u {s_u:.4f}; '
          f'(A2-line) ApackDc actual={act_u:.0f} s -> margin {(LEFT_DC - act_u) / LEFT_DC:+.2%}')
    for mode, sf_, sg_ in (('A2', sfu, sgu), ('C', None, None)):
        m_ = mode
        segf, of = seg_model(R['flash_pack'], m_, 'flash', sf_)
        segg, og = seg_model(R['glm53_pack'], m_, 'glm53', sg_)
        rr = rop if mode == 'C' else 1.0
        for name, left, c in (('ApackDc', LEFT_DC, 0.83), ('ApackD', LEFT_DC, 1.0), ("A'", LEFT_A, 1.0)):
            o = simulate(left, c, segf, segg, of, og, rr)
            sims[(mode, name)] = o
            print(f'[after results] ({mode}) {name}: {fmt(o)}')
        best = None
        for c in np.round(np.arange(0.70, 1.2001, 0.01), 2):
            o = simulate(LEFT_DC, float(c), segf, segg, of, og, rr)
            if o['status'] == 'applied' and o['margin'] >= 0.05:
                best = (float(c), o)
                break
        print(f'[after results] ({mode}) c* (margin >= 5 %): ' + (fmt(best[1]) if best else 'none in 0.70..1.20'))
        # cover V1 really gets = texts GLM-5.3 scores (Flash-only texts are dropped)
        for c in (0.83, 0.90, 1.0):
            o = simulate(LEFT_DC, c, segf, segg, of, og, rr)
            print(f'[after results] ({mode}) c={c:.2f}: final V1 texts {o.get("n_glm53")} of plan {o["n_plan"]}, margin {o["margin"]:+.2%}, {o["status"]}')

    a, b = sims[('A', 'ApackDc')], sims[('B', 'ApackDc')]
    a_ok = a['status'] == 'applied'
    b_ok = b['status'] == 'applied'
    if not a_ok or margin_line < 0:
        prop = 'ApackDc 내지 말 것'
    elif margin_line >= 0.05 and a['margin'] >= 0.05 and b_ok:
        prop = 'ApackDc 그대로'
    else:
        cs = [sims[(m, 'cstar')][0] for m in ('A', 'B') if sims[(m, 'cstar')]]
        prop = f'계수 조정 c*={max(cs):.2f}' if cs else 'ApackDc 내지 말 것'
    if s < 1 / 1.1:
        prop += " (s < 0.91: A'·ApackD도 넘칠 수 있음)"
    print(f"판정 입력: s={s:.4f} (Flash {sf:.4f}, GLM-5.3 {sg:.4f}) 여유(가)={margin_line:+.2%} 모의(가)={a['status']} {a['margin']:+.2%} "
          f"(나)={b['status']} {b.get('margin', float('nan')):+.2%} 제안={prop}")


if __name__ == '__main__':
    main()
