"""v21-H84 (design 67e0e8a §2): scale rehearsal measurements of Avkir (kirilltym V27) to the 4,053-row scoring run.

The same file is embedded in the rehearsal notebook (cells R3-R7 set the guard clock from it) and used offline by ledger_h84.py.
Constants are the author's (paired_reader.py, v1_stage.py, kimi_apply.py, kimi_plan.py, cell 74 CLM, duel_apply.py).
"""
import numpy as np

N_FULL = 4053
H = 3600.0
# V1 (paired_reader / v1_stage / cell 35)
PLEN, TOKEN_LIMIT, MAX_TEXT_TOKENS = 29, 184_000, 512
STREAM_PLAN, FIT_RESERVE, GPT_RESERVE, V1_RESERVE = 1450.0, 145.0, 960.0, 180.0
FLASH_FIXED, FLASH_RATE = 638.4, 0.01172
V1_DEADLINE_H, MAX_COVER, MIN_TEXTS = 8.8, 0.40, 50
H74_INT4 = (82996, 686.08)  # v21-H74 probe b: text tokens, int4_seconds (same paired_reader metric)
# Kimi (kimi_apply.run, kimi_plan)
KIMI_RESERVE, KIMI_PROBE_S, KIMI_FULL_S, KIMI_MIN_QUEUE = 1800.0, 3000.0, 4000.0, 24
# CLM (cell 74)
CLM_END_RESERVE, CLM_MIN_LEFT, CLM_DEADLINE_GAP = 300.0, 1200.0, 600.0
# ATLAS (duel_apply)
ATLAS_RESERVE, ATLAS_MIN, ATLAS_MAX, ATLAS_POS, ATLAS_MIN_ROWS = 600.0, 780.0, 1800.0, 500_000, 48


def flash_plan(sigma):
    return FLASH_FIXED + FLASH_RATE * sigma


def int4_model(tokens_reh, int4_reh):
    """a + b * tokens through the H74 point and this rehearsal's point (proportional if the points are < 20k tokens apart)."""
    t0, s0 = H74_INT4
    if tokens_reh and abs(tokens_reh - t0) >= 20_000:
        b = (s0 - int4_reh) / (t0 - tokens_reh)
        if b >= 0:
            return int4_reh - b * tokens_reh, b, 'two-point'
        return max(s0, int4_reh), 0.0, 'fixed (negative slope)'
    return 0.0, int4_reh / max(tokens_reh, 1), 'proportional'


def v1_full(s10_h, m, n_full=N_FULL):
    """V1 on the scoring run that starts at s10_h. m: rehearsal numbers (tokens, requested, int4_s, flash_s, flash_rows, fit_s)."""
    tok = min(MAX_TEXT_TOKENS, m['tokens'] / max(m['requested'], 1))
    left = (V1_DEADLINE_H - s10_h) * H - V1_RESERVE
    remaining = left - GPT_RESERVE
    out = dict(s10_h=s10_h, left_s=round(left), remaining_s=round(remaining), tok_per_text=round(tok, 1))
    if remaining < 3450:
        out.update(status='skip (remaining < 3450 s)', rows=0, seconds=0.0)
        return out
    cand = int(MAX_COVER * n_full)
    n = np.full(cand, tok)
    load = np.cumsum(n + 1)
    plan = STREAM_PLAN + FIT_RESERVE + 1.25 * flash_plan(np.cumsum(n + PLEN))
    rows = int(np.count_nonzero((load <= TOKEN_LIMIT) & (plan <= remaining)))
    if rows < MIN_TEXTS:
        out.update(status='skip (too few texts fit)', rows=rows, seconds=0.0)
        return out
    tokens = float(n[:rows].sum())
    sigma_full = float((n[:rows] + PLEN).sum())
    a, b, kind = int4_model(m['tokens'], m['int4_s'])
    int4 = a + b * tokens
    sigma_reh = m['tokens'] * (m['flash_rows'] / max(m['requested'], 1)) + PLEN * m['flash_rows']
    k = m['flash_s'] / flash_plan(sigma_reh) if m.get('flash_s') else float('nan')
    flash = k * flash_plan(sigma_full)
    cap = remaining - int4 - FIT_RESERVE  # Flash timeout in paired_read; --shrink keeps a prefix past it
    shrunk = flash > cap
    flash_rows = rows if not shrunk else int(rows * max(0.0, cap - k * FLASH_FIXED) / max(1e-9, k * FLASH_RATE * sigma_full))
    flash = min(flash, max(cap, 0.0))
    total = int4 + flash + m.get('fit_s', 45.0) + 15.0
    out.update(status='applied' if flash_rows >= MIN_TEXTS else 'fallback (flash too short)', int4_rows=rows, flash_rows=flash_rows,
               tokens=round(tokens), int4_s=round(int4), int4_model=kind, int4_a=round(a, 1), int4_b=round(b, 6), flash_k=round(k, 3),
               flash_s=round(flash), shrunk=bool(shrunk), seconds=round(total), cover=round(flash_rows / n_full, 4))
    return out


def kimi_gate(elapsed_s):
    seconds = 9 * H - KIMI_RESERVE - elapsed_s
    return dict(seconds=round(seconds), open=seconds >= KIMI_PROBE_S, full_time=seconds >= KIMI_FULL_S,
                need_probe=KIMI_PROBE_S, need_full=KIMI_FULL_S)


def clm_full(elapsed_s, m, n_reh, n_full=N_FULL):
    """m: CLM report numbers (routed, warm_s, load_s, s_per_text, gpus, seconds)."""
    left = 9 * H - CLM_END_RESERVE - elapsed_s
    out = dict(left_s=round(left), need=CLM_MIN_LEFT)
    if left < CLM_MIN_LEFT or not m:
        out.update(status='skip (left < 20 min)' if left < CLM_MIN_LEFT else 'unknown', seconds=0.0)
        return out
    routed = m['routed'] * n_full / n_reh
    ng = max(1, m.get('gpus', 2))
    est = 180 + 0.6 * routed / ng
    deadline_left = left - CLM_DEADLINE_GAP - m.get('warm_s', 0.0)
    if est > deadline_left:
        out.update(status='skip (est past deadline)', est_s=round(est), seconds=round(m.get('warm_s', 0.0)))
        return out
    sec = m.get('warm_s', 0.0) + m.get('load_s', 180.0) + m.get('s_per_text', 0.6) * routed / ng
    out.update(status='run', routed=round(routed), est_s=round(est), seconds=round(min(sec, left - CLM_DEADLINE_GAP + 120)))
    return out


def atlas_full(elapsed_s, m, n_reh, n_full=N_FULL):
    """m: ATLAS rehearsal numbers (read, positions, seconds, load_s)."""
    seconds = 9 * H - ATLAS_RESERVE - elapsed_s
    out = dict(seconds_left=round(seconds), need=ATLAS_MIN)
    if seconds < ATLAS_MIN:
        out.update(status='skip (< 780 s)', rows=0, cover=0.0, seconds=0.0)
        return out
    budget = min(ATLAS_MAX, seconds)
    if not m or not m.get('read'):
        out.update(status='unknown (no rehearsal read)', budget_s=round(budget), rows=None, cover=None, seconds=round(budget))
        return out
    ratio = n_full / n_reh
    pos = m['positions'] * ratio
    rows = m['read'] * ratio
    if pos > ATLAS_POS:
        rows *= ATLAS_POS / pos
        pos = ATLAS_POS
    fixed = m.get('load_s') or 60.0
    per_pos = max(0.0, m['seconds'] - fixed) / max(m['positions'], 1)
    need = fixed + per_pos * pos
    done = need <= budget
    out.update(status='applied' if done else 'late -> all discarded', budget_s=round(budget), need_s=round(need), fixed_s=round(fixed, 1),
               per_kpos_s=round(per_pos * 1000, 3), positions=round(pos), rows=round(rows) if done else 0,
               cover=round(rows / n_full, 4) if done else 0.0, seconds=round(min(need, budget)))
    return out


def ledger(s10_h, v1m, sib_s, clm_m, atlas_m, n_reh):
    """The whole scoring-run ledger from s10_h on: V1 -> sibling -> Kimi -> CLM -> ATLAS."""
    v1 = v1_full(s10_h, v1m)
    e = s10_h * H + v1['seconds'] + sib_s
    kimi = kimi_gate(e)
    kimi_s = (KIMI_FULL_S if kimi['full_time'] else KIMI_PROBE_S) if kimi['open'] else 0.0
    e_clm = e + kimi_s
    clm = clm_full(e_clm, clm_m, n_reh)
    e_atlas = e_clm + clm['seconds']
    atlas = atlas_full(e_atlas, atlas_m, n_reh)
    return dict(s10_h=s10_h, v1=v1, v1_end_h=round((s10_h * H + v1['seconds']) / H, 3), kimi_at_h=round(e / H, 3), kimi=kimi,
                kimi_s=kimi_s, clm_at_h=round(e_clm / H, 3), clm=clm, atlas_at_h=round(e_atlas / H, 3), atlas=atlas,
                end_h=round((e_atlas + atlas['seconds']) / H, 3))
