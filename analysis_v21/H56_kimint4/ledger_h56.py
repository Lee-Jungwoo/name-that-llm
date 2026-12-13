"""v21-H56 R43 9h 장부 (design 3장 규칙, 라벨 안 씀).
    nice -n 10 .venv/bin/python analysis_v21/H56_kimint4/ledger_h56.py  → logs/ledger_h56.log · ledger_h56.json
V1 = V27 paired_read 식(queue_size: 184k position · STREAM_PLAN 1,450 · FIT 145 · Flash 1.25×(638.4 + 0.01172 Σ(n+29)), GPT_RESERVE 960,
큐 상한 0.40), Kimi 예약 KIMI_RES 1,860(= FULL 2,700 + APEX 120 − GPT_RESERVE 960, 덧붙임 1) · R43 가드(예약 덮개 ≥ 0.20), Kimi 창 끝 8.8h, FULL 2,700 · PROBE 2,000, 한 패스 2,217(P0).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import cq_base  # noqa: E402

N_TE, TOKEN_LIMIT, STREAM_PLAN, FIT, PLEN, GPT_RES = 4053, 184_000, 1450.0, 145.0, 29, 960.0
F_FIX, F_ROW, MAX_COVER = 638.4, 0.01172, 0.40
KIMI_RES, FULL_S, PROBE_S, KIMI_PASS, KIMI_PROBE_PASS, END_H = 1860.0, 2700.0, 2000.0, 2217.0, 1700.0, 8.8
APEX_S = 120.0   # V1 끝 → APEX · Kimi 시작 사이(추정)


def queue(ntok_ord, seconds, limit=TOKEN_LIMIT):
    s = N_TE / len(ntok_ord); n = ntok_ord[:int(MAX_COVER * len(ntok_ord))]
    load = np.cumsum(n + 1) * s; flash = 1.25 * (F_FIX + F_ROW * np.cumsum(n + PLEN) * s)
    k = int(np.count_nonzero((load <= limit) & (STREAM_PLAN + FIT + flash <= seconds)))
    t = STREAM_PLAN + FIT + (float(flash[k - 1]) if k else 0.0)
    return k / len(ntok_ord), t


def row(name, s10_h, q38_h, ntok):
    v1_start = s10_h + q38_h; left = (END_H - v1_start) * 3600 - GPT_RES
    c_full, t_full = queue(ntok, left)
    c_res, t_res = queue(ntok, left - KIMI_RES, TOKEN_LIMIT - 20_000)   # Kimi 기준 ≤ 20k position(V27 GLM_POSITIONS_FOR_KIMI)
    share = c_res >= 0.20
    c, t = (c_res, t_res) if share else (c_full, t_full)
    v1_end = v1_start + t / 3600; k_left = (END_H - v1_end) * 3600 - APEX_S
    mode = ('full' if k_left >= FULL_S else 'probe' if k_left >= PROBE_S else 'skip') if share else 'skip(가드: 덮개 < 0.20)'
    k_end = v1_end + (APEX_S + (KIMI_PASS if mode == 'full' else KIMI_PROBE_PASS if mode == 'probe' else 0)) / 3600
    return dict(case=name, v1_start_h=round(v1_start, 3), cover_no_kimi=round(c_full, 4), cover_with_res=round(c_res, 4), r43_share=share,
                v1_cover=round(c, 4), v1_s=round(t), v1_end_h=round(v1_end, 3), kimi_left_s=round(k_left), kimi=mode,
                kimi_end_h=round(k_end, 3), clm_like_A=bool(k_end <= END_H + 1e-9))


def main():
    b = cq_base.load(); Bn, LAB = b['Bn'], b['LABELS']
    g = [LAB.index('glm-5.3'), LAB.index('glm-5.3-flash')]
    mass = np.exp(Bn[:, g]).sum(1); order = np.argsort(-mass, kind='stable')
    P = pd.read_parquet(ROOT / 'out/v21/H29/ext/sidd/pb_train_int4_d9.parquet').set_index('id').loc[b['ids']]
    ntok = np.minimum(P['glm53:n_tok'].to_numpy(int), 512)[order]
    cases = [('B nominal (tp S10 6.533h)', 6.533, 0.0), ('B slow (S10 6.70h)', 6.70, 0.0),
             ('A q38r 건너뜀', 6.533, 0.0), ('A q38r 0.289h', 6.533, 0.289), ('A q38r 0.38h', 6.533, 0.38),
             ('A slow + q38r 0.289h', 6.70, 0.289)]
    rows = [row(n, s, q, ntok) for n, s, q in cases]
    for r in rows: print(json.dumps(r, ensure_ascii=False))
    out = dict(design='92944f7', consts=dict(N_TE=N_TE, KIMI_RES=KIMI_RES, FULL_S=FULL_S, PROBE_S=PROBE_S, KIMI_PASS=KIMI_PASS, END_H=END_H, GPT_RES=GPT_RES),
               rows=rows, c_kim=rows[0]['v1_cover'])
    (HERE / 'ledger_h56.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print('c_kim (B nominal, 예약 덮개)', out['c_kim'])


if __name__ == '__main__':
    main()
