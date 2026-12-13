"""v21-H71 R1e-04 R43 장부(design ebb1177 5장, 라벨 안 씀): H56 Kimi 단계 probe 덮개 넓히기 — (a) 한 패스 position 상한 104k → 138k, (b) 40 %(L69 전용 패스 추가).
H56 `ledger_h56.row`(V27 V1 식 · R43 가드 · 창 끝 8.8h)를 그대로 부르고 Kimi 예약 · 패스 시간만 바꿈.

    nice -n 10 .venv/bin/python analysis_v21/H71_notwin/ledger_h71.py > analysis_v21/H71_notwin/logs/ledger_h71.log
상수(실측): Kimi 한 패스 2,216.6 s / 86,688 토큰(H35) · 2,180.5 s / 89,718 토큰(H58) — 둘째가 토큰이 많은데 빠름 → 토큰 비례 몫은 잡음 안,
가중치 스트림 1.189 TB / 660 MB/s ≈ 1,800 s(H35 result). position당 상한 추정 = (2,200 − 1,800) / 88,203 = 0.0045 s.
L69 전용 패스 = 70/93 × 1,800 + 0.75 × 0.0045 × positions(H35 design B2 1,475 s와 맞춤). 행당 position = 88,203 / 584 + 37(prefix) = 188.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H56_kimint4')); sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import numpy as np, pandas as pd  # noqa: E402
import ledger_h56 as L  # noqa: E402
import cq_base  # noqa: E402

N_TE = 4053; POS_ROW = 88_203 / 584 + 37; PER_POS = (2200 - 1800) / 88_203; STREAM = 1800.0
CAP0, CAP_A = 104_000, 138_000
H56_RES0, H56_FULL0, H56_PASS0 = L.KIMI_RES, L.FULL_S, L.KIMI_PASS


def l69_pass(pos):
    return 70 / 93 * STREAM + 0.75 * PER_POS * pos


def run(name, extra_s, s10, ntok):
    L.KIMI_RES, L.FULL_S, L.KIMI_PASS = H56_RES0 + extra_s, H56_FULL0 + extra_s, H56_PASS0 + extra_s
    r = L.row(name, s10, 0.0, ntok); L.KIMI_RES, L.FULL_S, L.KIMI_PASS = H56_RES0, H56_FULL0, H56_PASS0
    r['extra_kimi_s'] = round(extra_s); r['r43_v1_cover_ge_020'] = bool(r['v1_cover'] >= 0.20 and r['kimi'] == 'full')
    return r


def main():
    b = cq_base.load(); Bn, LAB = b['Bn'], b['LABELS']
    g = [LAB.index('glm-5.3'), LAB.index('glm-5.3-flash')]
    order = np.argsort(-np.exp(Bn[:, g]).sum(1), kind='stable')
    P = pd.read_parquet(ROOT / 'out/v21/H29/ext/sidd/pb_train_int4_d9.parquet').set_index('id').loc[b['ids']]
    ntok = np.minimum(P['glm53:n_tok'].to_numpy(int), 512)[order]
    rows0 = CAP0 / POS_ROW
    plans = {
        'H56 지금(104k 한 패스)': dict(rows=rows0, extra=0.0),
        '(a) 한 패스 138k': dict(rows=CAP_A / POS_ROW, extra=PER_POS * (CAP_A - CAP0)),
    }
    for k in (1, 2):   # (b) L69 전용 패스 k개 추가(각 104k position)
        plans[f'(b) L69 패스 +{k}'] = dict(rows=rows0 * (1 + k), extra=k * l69_pass(CAP0))
    need40 = 0.40 * N_TE
    out = dict(design='ebb1177', consts=dict(POS_ROW=round(POS_ROW, 1), PER_POS=PER_POS, L69_PASS_104k=round(l69_pass(CAP0)), rows_40pct=round(need40)), plans={})
    for pname, p in plans.items():
        res = [run(f'{pname} · {cn}', p['extra'], s10, ntok) for cn, s10 in (('nominal 6.533h', 6.533), ('slow 6.70h', 6.70))]
        out['plans'][pname] = dict(kimi_rows=round(p['rows']), kimi_cover=round(p['rows'] / N_TE, 3), reaches_40pct=bool(p['rows'] >= need40), cases=res,
                                   r43_ok_both=bool(all(r['r43_v1_cover_ge_020'] for r in res)))
        print(json.dumps({pname: out['plans'][pname]}, ensure_ascii=False), flush=True)
    # 40 %에 필요한 L69 패스 수와 그때 V1
    k40 = int(np.ceil(need40 / rows0)) - 1
    res = [run(f'(b) 40 % = +{k40} 패스 · {cn}', k40 * l69_pass(CAP0), s10, ntok) for cn, s10 in (('nominal', 6.533), ('slow', 6.70))]
    out['plans']['(b) 40 %'] = dict(extra_passes=k40, cases=res, r43_ok_both=bool(all(r['r43_v1_cover_ge_020'] for r in res)))
    print(json.dumps({'(b) 40 %': out['plans']['(b) 40 %']}, ensure_ascii=False), flush=True)
    (HERE / 'logs/ledger_h71.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print('== H71 LEDGER DONE')


if __name__ == '__main__':
    main()
