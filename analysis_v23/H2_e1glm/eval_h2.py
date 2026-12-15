"""v23-H2 P0 judge (design 3장 문턱, committed before any result). From the kernel output folder (probe/):
  1  INT4 one pass int4_seconds in ledger 1,188 s +- 20 % = [950, 1,426], status past reading_flash (no OOM)
  2  INT4 rows_scored = rows requested (check_scores passed)
  3  Flash 50 % extrapolation k * (638.4 + 0.01172 * 329,481), k = Flash measured on the 600-row prefix / its author plan,
     in ledger 4,522 s +- 20 % = [3,618, 5,426], Flash rows_scored >= 50
  4  V1(50 %) = 1 + 3 + fit_s + 15 in ledger 5,771 s +- 20 % = [4,617, 6,925]
  5  glm53:* columns of XT vs siddhant pb_train_int4_d9 on the kept ids: median Spearman >= 0.98 (H74 600 rows: 0.9899)
  6  VRAM per device (record only)
    .venv/bin/python -I analysis_v23/H2_e1glm/eval_h2.py <probe dir> [--self-check] [--json out.json]
--self-check replaces XT by the siddhant rows themselves (dry-run positive control: 5 must pass).
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
SID = ROOT / 'out/v21/H35/ext/sidd_code/pb_train_int4_d9.parquet'; SPEC = ROOT / 'out/v20/H5/pb115_public/spec.json'
LED = dict(int4=1188.0, flash=4522.0, v1=5771.0); BAND = 0.20; SIGMA_50 = 329_481; RHO = 0.98


def band(x, ref):
    return x is not None and (1 - BAND) * ref <= x <= (1 + BAND) * ref


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('probe'); ap.add_argument('--self-check', action='store_true'); ap.add_argument('--json', default='')
    a = ap.parse_args(); P = Path(a.probe)
    rep = json.loads((P / 'report.json').read_text()); hist = rep.get('history', [])
    st = [h['status'] for h in hist]
    get = lambda s, k: next((h.get(k) for h in hist if h['status'] == s and k in h), None)
    int4_s = rep.get('int4_seconds'); req = get('reading_int4', 'requested')
    c1 = band(int4_s, LED['int4']) and 'reading_flash' in st
    c2 = req is not None and get('copied_int4_scores', 'rows_scored') == req == get('copied_int4_scores', 'rows_requested')
    fl_s, sig = rep.get('flash_seconds'), get('flash_subset', 'flash_positions'); fl_rows = get('copied_flash_scores', 'rows_scored')
    k = fl_s / (638.4 + 0.01172 * sig) if fl_s and sig else None
    flash50 = k * (638.4 + 0.01172 * SIGMA_50) if k else None
    c3 = band(flash50, LED['flash']) and (fl_rows or 0) >= 50
    v1 = int4_s + flash50 + (rep.get('fit_s') or 46.0) + 15 if (int4_s and flash50) else None
    c4 = band(v1, LED['v1'])
    rho_med, n_cols = None, 0
    if (P / 'XT.npy').exists() and (P / 'ids_kept.txt').exists():
        spec = json.loads(SPEC.read_text()); cols = spec['features_54'] + spec['features_61']
        ids = (P / 'ids_kept.txt').read_text().split()
        sd = pd.read_parquet(SID).set_index('id').loc[ids][cols]
        XT = sd.to_numpy(np.float64) if a.self_check else np.load(P / 'XT.npy')
        rs = []
        for j, c in enumerate(cols):
            if c.startswith('glm53:') and np.std(sd[c].to_numpy()) > 0 and np.std(XT[:, j]) > 0:
                rs.append(spearmanr(XT[:, j], sd[c].to_numpy()).correlation)
        rho_med, n_cols = (float(np.median(rs)), len(rs)) if rs else (None, 0)
    c5 = rho_med is not None and rho_med >= RHO
    vram = json.loads((P / 'vram.json').read_text()) if (P / 'vram.json').exists() else None
    res = dict(status=rep.get('status'), reason=rep.get('streamed_reason'), driver_exit=rep.get('driver_exit'),
               c1=c1, int4_s=int4_s, requested=req, c2=c2, c3=c3, flash_s_600=fl_s, flash_positions=sig, flash_rows=fl_rows,
               k=None if k is None else round(k, 3), flash50_s=None if flash50 is None else round(flash50), c4=c4, v1_50_s=None if v1 is None else round(v1),
               c5=c5, glm53_rho_median=rho_med, glm53_cols=n_cols, vram=vram)
    res['verdict'] = 'PASS' if all(res[c] for c in ('c1', 'c2', 'c3', 'c4', 'c5')) else 'FAIL'
    for kk, v in res.items():
        print(f'{kk}: {v}')
    line = (f"판정 입력: v23-H2 P0 | ① INT4 {int4_s} s ({'PASS' if c1 else 'FAIL'}, 장부 1,188 ± 20 %) | ② 행 {req} ({'PASS' if c2 else 'FAIL'}) | "
            f"③ Flash 50 % 외삽 {res['flash50_s']} s, k {res['k']} ({'PASS' if c3 else 'FAIL'}) | ④ V1 50 % {res['v1_50_s']} s ({'PASS' if c4 else 'FAIL'}, 5,771 ± 20 %) | "
            f"⑤ glm53 ρ 중앙 {rho_med} ({'PASS' if c5 else 'FAIL'}) | VRAM {vram} | {res['verdict']}")
    print(line); res['line'] = line
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
