"""v21-H74 build gate G (design 5c5e1b2 2.2 · 2.3장), from the probe's measured times. Labels only through the B0 proxy.
  STREAM_PLAN' = max(1,450, 1.15 x T1 x max(1, P / 83,596))       T1 = probe int4_seconds, P = planned INT4 positions
  Flash plan   = 1.25 x k x (638.4 + 0.01172 x F),  k = probe Flash seconds / (638.4 + 0.01172 x F_probe)
  queue = first 0.20 of the test in Bn GLM-mass order (H56 ledger lengths, N_te 4,053), S = STREAM_PLAN' + 145 + Flash plan,
  S_cap = 1.10 x S; failure -> IQ3 left = 7,981 - S_cap -> IQ3 cover c_f (H73 iq3_window table);
  G: E = 0.85 x d(INT4@0.20) + 0.15 x d(IQ3-A@c_f) >= +0.002 and S_cap <= 7,021.
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H74_streamprobe/gate_h74.py <probe dir> [--t1 S --flash S --frows N]
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H36_glmint4')); sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import p0_int4 as H36  # noqa: E402
from p0_int4 import load_base, LABELS, wba  # noqa: E402
import cq_base  # noqa: E402

N_TE, P_PROBE, C_S, LEFT0, GPT_RES = 4053, 83_596, 0.20, 7981.0, 960.0
F_FIX, F_ROW = 638.4, 0.01172


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('probe', nargs='?'); ap.add_argument('--t1', type=float); ap.add_argument('--flash', type=float)
    ap.add_argument('--frows', type=float); a = ap.parse_args()
    sid = pd.read_parquet(ROOT / 'out/v21/H35/ext/sidd_code/pb_train_int4_d9.parquet').set_index('id')
    if a.probe:
        rep = json.loads((Path(a.probe) / 'report.json').read_text())
        kept = (Path(a.probe) / 'ids_kept.txt').read_text().split()
        t1, fl = rep['int4_seconds'], rep['flash_seconds']; frows = float((sid.loc[kept, 'glm53:n_tok'] + 29).sum())
    else:
        t1, fl, frows = a.t1, a.flash, a.frows
    k = fl / (F_FIX + F_ROW * frows)
    b = cq_base.load(); Bn, LAB = b['Bn'], b['LABELS']; g = [LAB.index('glm-5.3'), LAB.index('glm-5.3-flash')]
    order = np.argsort(-np.exp(Bn[:, g]).sum(1), kind='stable')
    ntok = np.minimum(sid.loc[b['ids'], 'glm53:n_tok'].to_numpy(int), 512)[order]
    s = N_TE / len(ntok); n = ntok[:int(C_S * len(ntok))]
    P = float((n + 1).sum() * s); F = float((n + 29).sum() * s)
    sp = max(1450.0, 1.15 * t1 * max(1.0, P / P_PROBE)); fp = 1.25 * k * (F_FIX + F_ROW * F)
    S = sp + 145.0 + fp; cap = 1.10 * S; left_f = LEFT0 - cap
    tab = [tuple(map(float, re.findall(r'left\s+(\d+) s -> cover ([\d.]+)', l)[0])) for l in
           (ROOT / 'analysis_v21/H73_tpkimdiag/logs/iq3_window.log').read_text().splitlines() if '-> cover' in l]
    xs, ys = zip(*tab); c_f = float(np.interp(left_f, xs, ys, left=0.0))
    tr, logA, y, fold = load_base(); L = np.load(ROOT / 'out/v21/H36/p0_ll18.npz', allow_pickle=True)
    o = np.argsort(-np.exp(logA[:, [LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')]]).sum(1), kind='stable')
    baA = wba(y, H36.v1_update(logA, L['iq3_A'], o, 0.243)[0].argmax(1))
    d_int4 = wba(y, H36.v1_update(logA, L['int4'], o, C_S)[0].argmax(1)) - baA
    d_f = (wba(y, H36.v1_update(logA, L['iq3_A'], o, c_f)[0].argmax(1)) if c_f > 0 else wba(y, logA.argmax(1))) - baA
    E = 0.85 * d_int4 + 0.15 * d_f
    G = E >= 0.002 and cap <= LEFT0 - GPT_RES
    out = dict(t1=t1, flash_s=fl, frows_probe=frows, k_flash=k, P_plan=P, F_plan=F, stream_plan=sp, flash_plan=fp, S=S, S_cap=cap,
               iq3_left_on_fail=left_f, c_f=c_f, d_int4_020=d_int4, d_iq3_cf=d_f, E=E, gate=G)
    for kk, v in out.items():
        print(f'{kk:18s} {v:.4f}' if isinstance(v, float) else f'{kk:18s} {v}')
    print('H74 GATE', 'PASS' if G else 'FAIL', flush=True)
    (HERE / 'logs/gate_h74.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
