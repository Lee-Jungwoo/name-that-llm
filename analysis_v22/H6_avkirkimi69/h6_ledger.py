"""v22-H6 ledger: Avkir's scoring-run ledger (v21-H84 h84_ledger) with the Kimi stage opened by our layer-69 door.

Cell 71 of Avkirkimi69 sets kimi_plan.PROBE_SECONDS = DOOR_L69 (2,180 s) instead of the author's 3,000 s. Everything else in the Kimi path
is the author's: the 30-minute reserve (9 h - 1,800 s - elapsed = the worker's budget and its kill deadline), the 4,000 s full-pass door,
the 104,000-position queue cap, the >= 24-row queue rule. With 2,180 <= budget < 4,000 the worker stops after layer 69 (probe only).

Kimi time to layer 69 for P queue positions (Kimi tokenizer, +1 per text):
  pre  (design): v22-H5 (6): 2,033 s at 137,828 positions + 120 s worker start (estimate) + SLOPE * (P - 137,828)
  post (rehearsal): T_reh + SLOPE * (P - P_reh), T_reh = this rehearsal's whole Kimi cell on its own queue
SLOPE = 0.0135 s/position (v22-H5 two-point fit of full passes, 584 / 926 rows) x 2,033 / 2,852 (layer-69 share measured in H5).
The same file is embedded in the rehearsal notebook (cells R4-R7).
"""
import json, sys
from pathlib import Path

H = 3600.0
N_FULL = 4053
KIMI_RESERVE, DOOR_L69, DOOR_FULL, KIMI_MIN_QUEUE = 1800.0, 2180.0, 4000.0, 24
KIMI_POS_CAP = 104_000 - 513          # kimi_worker.prepare_pass: token_limit - 513 * (devices - 1)
H5_L69 = (137_828, 2033.0)            # v22-H5 (6): positions, seconds to layer 69 incl. 20 s outside the pass
H5_PM = 30.0
WORKER_START = 120.0                  # Avkir kimi_worker outside H5's loop: torch import, verify_inputs, tokenize, torch.compile (estimate)
SLOPE = 0.0135 * 2033.0 / 2852.4      # s per position to layer 69
TOK_PER_ROW = 137_828 / 926           # v22-H5 Kimi tokens + 1 per train text
FULL_ASSUMED = 4000.0                 # the author's full pass, as v21-H84 assumed (not our door)
H84_E_KIMI_S = 28357.9                # v21-H84 report e_kimi_s: S10 6.70 h on the H84 node -> 2,242 s left


def kimi_time(P, t_reh=None, p_reh=None):
    if t_reh is None:
        return H5_L69[1] + WORKER_START + SLOPE * (P - H5_L69[0])
    return t_reh + SLOPE * (P - p_reh)


def positions(queue_rows_reh, n_reh, p_reh=None, n_full=N_FULL):
    """Scoring queue positions: 'scaled' (rehearsal queue x n_full / n_reh) and 'cap' (the worker's 104k cap)."""
    if p_reh:
        scaled = p_reh * n_full / n_reh
    else:
        scaled = queue_rows_reh * n_full / n_reh * TOK_PER_ROW
    return dict(scaled=min(KIMI_POS_CAP, scaled), cap=float(KIMI_POS_CAP))


def kimi_full(e_s, P, t_reh=None, p_reh=None):
    left = 9 * H - KIMI_RESERVE - e_s
    out = dict(at_h=round(e_s / H, 4), left_s=round(left), door=DOOR_L69, positions=round(P))
    if left < DOOR_L69:
        out.update(status='closed', open=False, seconds=0.0)
    elif left >= DOOR_FULL:
        out.update(status='full (author path, 4,000 s assumed)', open=True, seconds=FULL_ASSUMED)
    else:
        t = kimi_time(P, t_reh, p_reh)
        done = t <= left
        out.update(status='L69 applied' if done else 'L69 killed at deadline (OUT unchanged)', open=True, need_s=round(t),
                   margin_s=round(left - t), seconds=round(min(t, left)))
    return out


def ledger(s10_h, v1m, sib_s, clm_m, atlas_m, n_reh, L, P, t_reh=None, p_reh=None):
    """Scoring-run ledger from s10_h: V1 -> sibling -> Kimi (our door) -> CLM -> ATLAS (H84 functions for all but Kimi)."""
    v1 = L.v1_full(s10_h, v1m)
    e = s10_h * H + v1['seconds'] + sib_s
    k = kimi_full(e, P, t_reh, p_reh)
    e_clm = e + k['seconds']
    clm = L.clm_full(e_clm, clm_m, n_reh)
    e_atlas = e_clm + clm['seconds']
    atlas = L.atlas_full(e_atlas, atlas_m, n_reh)
    return dict(s10_h=s10_h, v1=v1, v1_end_h=round((s10_h * H + v1['seconds']) / H, 3), kimi=k, clm_at_h=round(e_clm / H, 3), clm=clm,
                atlas_at_h=round(e_atlas / H, 3), atlas=atlas, end_h=round((e_atlas + atlas['seconds']) / H, 3))


def s10_open_max(v1m, sib_s, L, lo=4.0, hi=8.0):
    """Largest S10 (h) at which the layer-69 door opens (bisection on the V1 ledger)."""
    f = lambda s: 9 * H - KIMI_RESERVE - (s * H + L.v1_full(s, v1m)['seconds'] + sib_s) >= DOOR_L69
    if not f(lo):
        return None
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m) else (lo, m)
    return round(lo, 3)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / 'analysis_v21/H84_avkirrehearsal'))
    import h84_ledger as L  # noqa: E402
    nodes = dict(H84=ROOT / 'analysis_v21/H84_avkirrehearsal/logs/rehearsal/report.json',
                 H1=ROOT / 'analysis_v22/H1_avkirq38/logs/rehearsal/report.json')
    post = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else None
    if post:
        nodes['H6'] = Path(sys.argv[1])
    print(f'SLOPE {SLOPE:.5f} s/pos, door {DOOR_L69:.0f} s, cap {KIMI_POS_CAP} pos')
    for name, p in nodes.items():
        rep = json.loads(p.read_text())
        st = rep['stages']
        km = (post or {}).get('kimi_m') or {}
        t_reh, p_reh = (km.get('seconds'), km.get('positions')) if name == 'H6' and km.get('seconds') else (None, None)
        q = rep['guards']['kimi'].get('queue_rows') or 50
        P = positions(q, rep['n'], p_reh)
        print(f'\n## node {name} (V1 flash {rep["v1m"]["flash_s"]:.0f} s; Kimi time {"rehearsal T_reh %.0f s @ %d pos" % (t_reh, p_reh) if t_reh else "H5 model"}); '
              f'scoring queue positions scaled {P["scaled"]:.0f} / cap {P["cap"]:.0f}; L69 door opens for S10 <= {s10_open_max(rep["v1m"], st["sibling_s"], L)} h')
        print('| S10(h) | V1 끝(h) · 행 | Kimi 시작(h) · 남음 s | Kimi(scaled) 필요 s · 상태 | Kimi(cap) 필요 s · 상태 | CLM | ATLAS 시작(h) · 예산 · 덮개 (scaled / cap) | 끝(h) scaled / cap |')
        print('|---|---|---|---|---|---|---|---|')
        for s in (5.5, 6.0, 6.25, 6.5, 6.6, 6.7, 6.72, 7.0):
            a = ledger(s, rep['v1m'], st['sibling_s'], rep['clm_m'], rep['atlas_m'], rep['n'], L, P['scaled'], t_reh, p_reh)
            b = ledger(s, rep['v1m'], st['sibling_s'], rep['clm_m'], rep['atlas_m'], rep['n'], L, P['cap'], t_reh, p_reh)
            ka, kb = a['kimi'], b['kimi']
            print(f"| {s} | {a['v1_end_h']} · {a['v1'].get('flash_rows')} | {ka['at_h']} · {ka['left_s']} | {ka.get('need_s', '-')} · {ka['status']} | "
                  f"{kb.get('need_s', '-')} · {kb['status']} | {a['clm']['status']} / {b['clm']['status']} | {a['atlas_at_h']} · {a['atlas'].get('budget_s')} · "
                  f"{a['atlas'].get('cover')} / {b['atlas_at_h']} · {b['atlas'].get('budget_s')} · {b['atlas'].get('cover')} | {a['end_h']} / {b['end_h']} |")
