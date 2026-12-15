"""v23-H2 time ledger: koz51 (Avkir V27 V1 code) scoring run with the V1 GLM cover constants of each E1 stage.

Model = v21-H84 h84_ledger (the functions its rehearsal notebook used; rehearsal numbers from out/v21/H84/.../report.json:
INT4 two-point 468.1 s + 0.002627 s/token, Flash IQ3 k 0.996 x author constants 638.4 + 0.01172 s/position, CLM, ATLAS),
with MAX_COVER / TOKEN_LIMIT set per stage. Kimi run time two ways: the author's gate constants (full 4,000 / probe 3,000 s,
as h84_ledger) and our v22-H5 single-pass measurements (full 2,852 s / L69 probe 2,033 s).
Then (R97) the S10 that reproduces the measured scoring-run time of koz51 (tracker, logs/r97_tracker.json).
    .venv/bin/python -I analysis_v23/H2_e1glm/ledger_h2.py | tee analysis_v23/H2_e1glm/logs/ledger_h2.log
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H84_avkirrehearsal'))
import h84_ledger as L  # noqa: E402

REP = json.loads((ROOT / 'out/v21/H84/kernel_out/h84_rehearsal/report.json').read_text())
V1M, CLM_M, ATLAS_M, N_REH, SIB = REP['v1m'], REP['clm_m'], REP['atlas_m'], REP['n'], REP['stages']['sibling_s']
TAIL_S = 60.0     # sibling/typography, validate, write (H84: 2.9 s + commit tail; generous)
H = 3600.0
# stage: (name, max_cover, token_limit). Stage 0 = koz51 as published.
STAGES = [('S0 koz51 (0.40, 184k)', 0.40, 184_000), ('S1 50 % (0.50, 280k)', 0.50, 280_000),
          ('S2 75 % (0.75, 420k)', 0.75, 420_000), ('S3 all (1.00, 560k)', 1.00, 560_000)]
KIMI = {'gate': (L.KIMI_FULL_S, L.KIMI_PROBE_S), 'measured': (2852.0, 2033.0)}


def run(s10_h, cover, limit, kimi='gate'):
    L.MAX_COVER, L.TOKEN_LIMIT = cover, limit
    v1 = L.v1_full(s10_h, V1M)
    e = s10_h * H + v1['seconds'] + SIB
    g = L.kimi_gate(e)
    full, probe = KIMI[kimi]
    ks = (full if g['full_time'] else probe) if g['open'] else 0.0
    clm = L.clm_full(e + ks, CLM_M, N_REH)
    at = L.atlas_full(e + ks + clm['seconds'], ATLAS_M, N_REH)
    end = e + ks + clm['seconds'] + at['seconds'] + TAIL_S
    after_s10 = end - s10_h * H
    return dict(s10=s10_h, rows=v1.get('flash_rows', 0), int4_rows=v1.get('int4_rows', 0), cover=v1.get('cover', 0.0), tokens=v1.get('tokens'),
                int4_s=v1.get('int4_s'), flash_s=v1.get('flash_s'), v1_s=v1['seconds'], shrunk=v1.get('shrunk'), status=v1['status'],
                v1_end=round((s10_h * H + v1['seconds']) / H, 3),
                kimi='full' if g.get('full_time') else ('probe' if g['open'] else 'closed'), kimi_left=g['seconds'],
                clm=clm['status'], atlas=at['status'], end_h=round(end / H, 3), end_min=round(end / 60), after_s10_s=round(after_s10),
                rule30=bool((9 * H - s10_h * H) >= 1.3 * after_s10))


def implied_s10(target_min, kimi):
    """Largest S10 on a 0.01 h grid whose stage-0 run ends at <= target (end is not monotone where the Kimi gate flips)."""
    grid = [round(4.0 + 0.01 * i, 2) for i in range(301)]
    hits = [s for s in grid if run(s, 0.40, 184_000, kimi)['end_min'] <= target_min]
    return max(hits) if hits else None


def main():
    r97 = json.loads((HERE / 'logs/r97_tracker.json').read_text())
    koz = r97['ours_v27'][-1]; med = r97['v51_cluster']['median']
    print(f'R97 anchors: koz51 scoring run {koz} min, V51 cluster median {med} min (IQR {r97["v51_cluster"]["q25"]}-{r97["v51_cluster"]["q75"]}), '
          f'ledger stage 0 @ S10 6.70 h ends {run(6.70, 0.40, 184_000)["end_min"]} min')
    imp = {}
    for kimi in ('gate', 'measured'):
        for tgt in (koz - 30, koz, koz + 30):
            imp[(kimi, tgt)] = implied_s10(tgt, kimi)
        print(f'  implied S10 (Kimi time = {kimi}): koz51 {koz} min -> {imp[(kimi, koz)]} h | -30 min {imp[(kimi, koz - 30)]} h | '
              f'+30 min {imp[(kimi, koz + 30)]} h')
    print('\n| S10 (h) | Kimi time | stage | V1 rows (cover) | INT4 tokens · s | Flash s | V1 s | V1 end (h) | Kimi (left s) | CLM | ATLAS | end (h · min) | rule +30 % |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    out = []
    for s10 in (4.9, 5.2, 5.5, 5.75, 6.0, 6.25, 6.48, 6.7):
        for kimi in ('measured', 'gate'):
            for name, c, lim in STAGES:
                r = run(s10, c, lim, kimi); r.update(stage=name, kimi_time=kimi); out.append(r)
                print(f"| {s10} | {kimi} | {name} | {r['rows']} ({100 * r['cover']:.1f} %){' shrunk' if r['shrunk'] else ''} | {r['tokens']} · {r['int4_s']} | "
                      f"{r['flash_s']} | {r['v1_s']} | {r['v1_end']} | {r['kimi']} ({r['kimi_left']}) | {r['clm']} | {r['atlas']} | {r['end_h']} · {r['end_min']} | "
                      f"{'OK' if r['rule30'] else 'no'} |")
    # how far stage 1 can go before the Kimi state drops, per S10
    print('\nKimi state and rule +30 % by S10 (Kimi measured times):')
    for s10 in [round(4.8 + 0.05 * i, 2) for i in range(36)]:
        a = run(s10, 0.40, 184_000, 'measured'); b = run(s10, 0.50, 280_000, 'measured')
        print(f'  S10 {s10:4.2f}: S0 {a["rows"]} rows kimi {a["kimi"]:6s} end {a["end_min"]} | S1 {b["rows"]} rows kimi {b["kimi"]:6s} end {b["end_min"]} '
              f'rule30 {"OK" if b["rule30"] else "no"}{"  <- Kimi drops" if a["kimi"] != b["kimi"] else ""}')
    (HERE / 'logs/ledger_h2.json').write_text(json.dumps(dict(implied={f'{k}|{t}': v for (k, t), v in imp.items()}, rows=out), indent=1, default=str))


if __name__ == '__main__':
    main()
