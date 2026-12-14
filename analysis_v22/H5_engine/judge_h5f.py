"""v22-H5 P0-1 판정 (design.md 2장, 0670f03 결과 전 문턱). 커널 출력 h5f/{flash_int4_scores.npz, summary.json}.
 ① T_f(성공 시도 벽시계) ≤ 900 s PASS · > 1,800 s FAIL
 ② 성공 시도 OOM 0 ∧ RAM 정점(ru_maxrss 자식) < 25 GiB; 두 시도 모두 OOM이면 FAIL
 ③ flash:* 37 + d:* 6 = PB-115 Flash 의존 43열: INT4 특징(features.one + _single_extra, d = INT4 flash − siddhant glm53) vs siddhant IQ3
    같은 id Spearman. 열마다 ρ ≥ 0.95 또는 ρ ≥ ρ_H74(그 열, IQ3 재실행) − 0.02 → PASS. 열 중앙값 < 0.95 → FAIL.
    글자 그대로 '모든 열 ≥ 0.95'도 따로 적음.
 ④ GLM 이진 BA: v21-H74 ④와 같은 5묶음 교차 맞춤 PB-115(묶음 = RandomState(0) 순열 % 5, 맞춤 = 그 묶음 id를 뺀 train 전체 siddhant X),
    XT = siddhant X에서 flash:* · d:*만 INT4로 바꿈 vs 대조 siddhant X. ≥ 0.90 ∧ ≥ 대조 − 0.01 → PASS, < 0.90 → FAIL.
 판정: PASS = ①∧②∧③∧④; FAIL = ① FAIL ∨ ② FAIL ∨ ③ 중앙값 < 0.95 ∨ ④ < 0.90; 그 밖 = 부분.

    OMP_NUM_THREADS=1 PYTHONPATH=<lightgbm> out/venv_torch/venv/bin/python analysis_v22/H5_engine/judge_h5f.py <h5f dir> [--self-check] [--json f]
--self-check: INT4 특징 대신 siddhant 값 그대로(양성 대조: ③ ρ = 1, ④ = 대조).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
MODS = ROOT / 'analysis_v21/H56_kimint4/mods'
SID = ROOT / 'out/v21/H35/ext/sidd_code/pb_train_int4_d9.parquet'; SPEC = ROOT / 'out/v20/H5/pb115_public/spec.json'
TRAIN = ROOT / 'data/name-that-llm/train.csv'
H74 = ROOT / 'analysis_v21/H74_streamprobe/logs/eval_h74.json'
T1P, T1F, RAM, SP, FLOOR, BA, BA_D = 900.0, 1800.0, 25.0, 0.95, 0.02, 0.90, 0.01


def ba_bin(y, pred):
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('kd'); ap.add_argument('--self-check', action='store_true'); ap.add_argument('--json', default='')
    a = ap.parse_args(); kd = Path(a.kd)
    sys.path.insert(0, str(MODS))
    import lightgbm
    _L = lightgbm.LGBMClassifier

    class L1(_L):
        def __init__(self, **kw):
            kw['n_jobs'] = 1; super().__init__(**kw)
    lightgbm.LGBMClassifier = L1
    import v1_stage as V
    from features import one
    from v1_token_features import _single_extra
    spec = json.loads(SPEC.read_text()); cols = spec['features_54'] + spec['features_61']
    fcols = [c for c in cols if c.startswith('flash:') or c.startswith('d:')]
    assert len(fcols) == 43, len(fcols)
    tr = pd.read_csv(TRAIN, dtype={'id': str}); labels = sorted(tr.model.unique())
    sd = pd.read_parquet(SID).set_index('id').loc[tr.id]
    X = sd[cols].to_numpy(np.float64); y = tr.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
    pos = {i: k for k, i in enumerate(tr.id)}; text = tr.set_index('id').text.fillna('').astype(str)
    S = json.loads((kd / 'summary.json').read_text()) if (kd / 'summary.json').exists() else {}
    res = dict(self_check=a.self_check, summary={k: v for k, v in S.items() if k != 'attempts'})
    # ① ②
    att = S.get('attempts') or []
    ok_att = [x for x in att if x['rc'] == 0]
    T_f = ok_att[-1]['wall_s'] if ok_att else None
    c1 = None if T_f is None else ('PASS' if T_f <= T1P else ('FAIL' if T_f > T1F else 'mid'))
    ram = max([x.get('ru_maxrss_gib', 0) for x in att] or [0])
    c2 = 'PASS' if (ok_att and not ok_att[-1]['oom'] and ram < RAM) else ('FAIL' if (att and all(x['oom'] for x in att)) else ('FAIL' if not ok_att else 'mid'))
    rep = ok_att[-1]['report'] if ok_att else {}
    res.update(c1=c1, T_f=T_f, c2=c2, ram_gib=ram, retried=len(att) > 1, attempts=[{k: v for k, v in x.items() if k != 'report'} for x in att],
               vram_peak_gib=rep.get('vram_peak_gib'), read_gb=rep.get('read_gb'), reader_total=(rep.get('times') or {}).get('total'),
               per_layer=(rep.get('times') or {}).get('per_layer'), positions=rep.get('positions'))
    print(f'① T_f {T_f} s (≤ {T1P:.0f} PASS, > {T1F:.0f} FAIL) -> {c1} | reader loop {res["reader_total"]} s, read {rep.get("read_gb")} GB')
    print(f'② attempts {[(x["res"], x["rc"], x["oom"], x["wall_s"]) for x in att]} RAM {ram} GiB VRAM {rep.get("vram_peak_gib")} -> {c2}')
    # features
    ids_q = json.load(open(HERE / 'ids_flash.json'))['ids']
    if a.self_check:
        ids = ids_q; F = sd.loc[ids, fcols].reset_index(drop=True)
    else:
        z = np.load(kd / 'flash_int4_scores.npz'); off = z['offsets']; ids = [str(x) for x in z['ids']]
        assert ids == ids_q[:len(ids)], 'ids differ from ids_flash.json'
        vals = z['scores'].astype(np.float64); rows = []
        for j, i in enumerate(ids):
            s = vals[off[j]:off[j + 1]]; r = {f'flash:{k}': v for k, v in one(s, len(text[i])).items()}; r.update(_single_extra(s, 'flash')); rows.append(r)
        F = pd.DataFrame(rows)
        for c in spec['diff_features']:
            F[f'd:{c}'] = F[f'flash:{c}'].to_numpy() - sd.loc[ids, f'glm53:{c}'].to_numpy()
        F = F[fcols]
    idx = np.array([pos[i] for i in ids]); Xk = X[idx]; XT = Xk.copy()
    ci = [cols.index(c) for c in fcols]; XT[:, ci] = F.to_numpy(np.float64)
    assert np.isfinite(XT).all()
    floor = json.loads(H74.read_text())['rho_by_col']
    rho = {}; bad = []; lit = []
    for c, j in zip(fcols, ci):
        if Xk[:, j].std() == 0:
            rho[c] = None; continue
        r = float(spearmanr(XT[:, j], Xk[:, j]).correlation); rho[c] = round(r, 4)
        if r < SP:
            lit.append((c, round(r, 4)))
            if not (floor.get(c) is not None and r >= floor[c] - FLOOR):
                bad.append((c, round(r, 4), floor.get(c)))
    med = float(np.median([v for v in rho.values() if v is not None]))
    c3 = 'PASS' if not bad else ('FAIL' if med < SP else 'mid')
    dm = (XT[:, cols.index('flash:lp_mean')] - Xk[:, cols.index('flash:lp_mean')])
    res.update(c3=c3, rho_median=round(med, 4), rho_min=min(v for v in rho.values() if v is not None), bad_cols=bad, literal_below_095=lit,
               literal_all_095=not lit, rho_by_col=rho, lp_mean_diff=dict(mean=float(dm.mean()), sd=float(dm.std())))
    print(f'③ {len(fcols)} cols: median ρ {med:.4f} min {res["rho_min"]} | below floor rule: {len(bad)} {bad[:10]} -> {c3}')
    print(f'   literal every col ≥ 0.95: {not lit} ({len(lit)} below: {lit[:12]}) | flash:lp_mean INT4 − IQ3 mean {dm.mean():+.4f} sd {dm.std():.4f}')
    # ④
    grp = dict(zip(ids, np.random.RandomState(0).permutation(len(ids)) % 5))
    g53, gf = labels.index('glm-5.3'), labels.index('glm-5.3-flash')
    llT = np.zeros((len(ids), 18)); llX = np.zeros((len(ids), 18)); kg = np.array([grp[i] for i in ids])
    for f in range(5):
        m = kg == f; out_ids = {i for i in ids if grp[i] == f}; tr_m = np.array([i not in out_ids for i in tr.id])
        both = V.predict_pb115(X[tr_m], y[tr_m], np.vstack([XT[m], Xk[m]]), 18)
        llT[m], llX[m] = both[:m.sum()], both[m.sum():]
        print(f'  ④ group {f}: fit {tr_m.sum()} rows, predict {m.sum()}', flush=True)
    yk = y[idx]; gm = np.isin(yk, [g53, gf])
    pt = np.where(llT[gm][:, g53] >= llT[gm][:, gf], g53, gf); px = np.where(llX[gm][:, g53] >= llX[gm][:, gf], g53, gf)
    b4, bx = ba_bin(yk[gm], pt), ba_bin(yk[gm], px)
    ba18 = lambda ll: float(np.mean([np.mean(ll[yk == c].argmax(1) == c) for c in np.unique(yk)]))
    c4 = 'PASS' if (b4 >= BA and b4 >= bx - BA_D) else ('FAIL' if b4 < BA else 'mid')
    res.update(c4=c4, ba_glm_bin=round(b4, 4), ba_glm_bin_ref=round(bx, 4), n_glm=int(gm.sum()), ba18_xt=round(ba18(llT), 4), ba18_ref=round(ba18(llX), 4),
               changed_argmax=int((llT.argmax(1) != llX.argmax(1)).sum()))
    print(f'④ GLM binary BA ({gm.sum()} true GLM rows) INT4-swapped {b4:.4f} | reference {bx:.4f} | 18-way BA {res["ba18_xt"]} vs {res["ba18_ref"]} '
          f'| argmax changed {res["changed_argmax"]}/{len(ids)} -> {c4}')
    cs = (c1, c2, c3, c4)
    res['verdict'] = 'PASS' if all(c == 'PASS' for c in cs) else ('FAIL' if (c1 == 'FAIL' or c2 == 'FAIL' or c3 == 'FAIL' or c4 == 'FAIL' or c1 is None) else 'partial')
    line = (f"판정 입력(P0-1): ① T_f {T_f} s @ {rep.get('positions')} 위치 {c1} | ② OOM {[x['oom'] for x in att]} RAM {ram} GiB VRAM {rep.get('vram_peak_gib')} {c2} | "
            f"③ 43열 ρ 중앙값 {med:.4f} 최소 {res['rho_min']} 바닥 규칙 미달 {len(bad)} {c3} (글자 ≥ 0.95: {len(lit)}열 미달) | "
            f"④ GLM 이진 BA {b4:.4f} 대조 {bx:.4f} {c4} | P0-1 {res['verdict']}")
    res['line'] = line; print(line)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    main()
