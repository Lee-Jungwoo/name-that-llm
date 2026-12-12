"""v21-H39 P0(design.md): K1 꼴(W 0.25) K1_adisak · K1_D2 · K1_D2c5, 짝 판정. 참고: 작은 묶음 rel m 3."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H17_resid'))
import measure_h17 as M  # noqa: E402
H26 = ROOT / 'out/v21/H26'; OUT = ROOT / 'out/v21/H39'; OUT.mkdir(parents=True, exist_ok=True)
W = 0.25


def run(logA, y, fold, pid, X, heads, off={'gemini'}):
    predA = logA.argmax(1); pred = predA.copy()
    for fam, cols in M.FAMS.items():
        isf = np.isin(y, cols); routed = np.isin(predA, cols)
        for k in range(5):
            app = np.flatnonzero((fold == k) & routed); m = (fold != k) & isf
            hp, _ = M.fit_head(X[m], np.array([cols.index(v) for v in y[m]]), pid[m])
            s = logA[app][:, cols] + W * np.log(hp(X[app]) + 1e-9)
            if fam not in off: s = s + W * np.log(heads[fam][app] + 1e-9)
            new = np.asarray(cols)[s.argmax(1)]
            if (new != predA[app]).sum() / len(app) <= M.MAXCH: pred[app] = new
    return pred


def main():
    tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; predA = logA.argmax(1)
    S = np.load(ROOT / 'out/v21/H17/sty_feats.npz')['S']; T = np.load(ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True)['X'].astype(np.float64)
    h0 = dict(np.load(H26 / 'head_D0.npz')); h2 = dict(np.load(H26 / 'head_D2.npz')); h5 = dict(np.load(H26 / 'head_D5.npz'))
    h2c5 = dict(h2); h2c5['claude'] = h5['claude']
    heads = dict(adisak=h0, D2=h2, D2c5=h2c5); res = {}
    rs = np.random.RandomState(3); g = np.empty(len(y), dtype=object)
    for p in np.unique(pid):
        rows = rs.permutation(np.flatnonzero(pid == p))
        for s in range(0, len(rows), 3): g[rows[s:s + 3]] = f'{p}_{s}'
    for tag, grp in (('full', pid), ('m3', g.astype(str))):
        X = np.c_[S, M.rel(S, grp), T]; P = {}
        for nm, hz in heads.items():
            P[nm] = run(logA, y, fold, pid, X, hz); r = M.paired(y, predA, P[nm], pid, np.random.RandomState(0))
            r['fam'] = M.fam_breakdown(y, predA, P[nm]); res[f'{tag}_{nm}_vsA'] = r
            M.log(f'[{tag}] K1_{nm} vs A: Δ {r["delta"]:+.4f} {r["ci95"]} 2SD {r["two_sd"]} 고침 {r["fix"]} / 망침 {r["brk"]} 무리 {r["fam"]}')
            np.save(OUT / f'pred_{tag}_{nm}.npy', P[nm])
        for a, b, card in (('adisak', 'D2', 'C1'), ('D2', 'D2c5', 'C2')):
            rd = M.paired(y, P[a], P[b], pid, np.random.RandomState(0)); rd['fam'] = M.fam_breakdown(y, P[a], P[b])
            ok = rd['delta'] >= rd['two_sd'] and rd['ci95'][0] > 0
            if card == 'C2': ok = ok and rd['fam']['claude']['fix'] > 1.3 * rd['fam']['claude']['brk']
            v = ('PASS' if ok else ('묶음' if rd['delta'] > 0 else '이득 없음'))
            res[f'{tag}_{card}'] = dict(rd, verdict=v)
            pre = '판정 입력' if tag == 'full' else '참고(판정 아님)'
            M.log(f'{pre} [{tag}] {card} K1_{b} vs K1_{a}: {v} — Δ {rd["delta"]:+.4f} [{rd["ci95"][0]:+.4f}, {rd["ci95"][1]:+.4f}] (2 SD {rd["two_sd"]:.4f}), 고침 {rd["fix"]} / 망침 {rd["brk"]}; 무리 {rd["fam"]}')
    (OUT / 'res_p0.json').write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))


if __name__ == '__main__':
    main()
