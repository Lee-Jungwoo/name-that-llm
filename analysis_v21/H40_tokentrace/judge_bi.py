"""v21-H40 R2B-05 판정(design.md, 결과 전 고정).  .venv/bin/python analysis_v21/H40_tokentrace/judge_bi.py <bi_train.npz>
v21-H10 judge_h10.py 틀(A 근사 OOF 18열 + 특징 → fit_head, B0 5 fold) + judge_h20.paired(prompt 묶음 bootstrap).
팔: ctrl = A18 · F = A18 + fwd12(H10 재현) · B = A18 + fwd12 + bwd10 · Bo = A18 + bwd10 · Bsh = A18 + fwd12 + bwd10(행 섞음).
PASS = Δ(B − ctrl) ≥ max(0.004, 2SD) ∧ 구간 아래 > 0 ∧ Δ(B − F) > 0 ∧ Δ(Bsh − F) ≤ 0.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
from judge_h20 import load_base, fit_head, paired  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402
OUT = ROOT / 'analysis_v21/H40_tokentrace/logs'


def oof(X, y, fold, groups):
    P = np.zeros((len(y), len(LABELS)))
    for k in range(5):
        tr, va = fold != k, fold == k
        f, _ = fit_head(X[tr], y[tr], groups[tr]); P[va] = f(X[va])
    return P


def main(npz):
    tr, logA, y, fold = load_base(); z = np.load(npz, allow_pickle=True)
    assert (z['ids'].astype(str) == tr.id.astype(str).values).all(); F = z['F'].astype(np.float64); assert np.isfinite(F).all()
    g = tr.prompt_id.values; fw, bw = F[:, :12], F[:, 12:]; bsh = bw[np.random.RandomState(1).permutation(len(y))]
    X = dict(ctrl=logA, F=np.hstack([logA, fw]), B=np.hstack([logA, fw, bw]), Bo=np.hstack([logA, bw]), Bsh=np.hstack([logA, fw, bsh]))
    a = {k: oof(v, y, fold, g).argmax(1) for k, v in X.items()}; rs = np.random.RandomState(0)
    res = {k: paired(y, a['ctrl'], a[k], g, rs) for k in ('F', 'B', 'Bo', 'Bsh')}
    res['B_vs_F'] = paired(y, a['F'], a['B'], g, rs); res['Bsh_vs_F'] = paired(y, a['F'], a['Bsh'], g, rs)
    gpt = [i for i, l in enumerate(LABELS) if l.startswith('gpt')]; hm = np.isin(y, gpt)
    res['gpt4_recall'] = {k: round(float((v[hm] == y[hm]).mean()), 4) for k, v in a.items()}
    B = res['B']; ok = bool(B['delta'] >= max(0.004, B['two_sd']) and B['ci95'][0] > 0 and res['B_vs_F']['delta'] > 0 and res['Bsh_vs_F']['delta'] <= 0)
    res['pass_'] = ok; res['verdict'] = ('채택 후보' if B['delta'] >= 0.007 else '묶음 후보(PASS)') if ok else ('묶음(FAIL, Δ>0)' if B['delta'] > 0 else '기각')
    json.dump(res, open(OUT / 'judge_bi.json', 'w'), indent=1, ensure_ascii=False)
    line = (f"판정 입력: R2B-05 BiScope {res['verdict']} — B−ctrl Δ {B['delta']:+.4f} [{B['ci95'][0]:+.4f}, {B['ci95'][1]:+.4f}] 2SD {B['two_sd']:.4f} "
            f"고침 {B['fix']} / 망침 {B['brk']}; B−F {res['B_vs_F']['delta']:+.4f}; 섞음−F {res['Bsh_vs_F']['delta']:+.4f}; F(H10 재현) {res['F']['delta']:+.4f}; Bo {res['Bo']['delta']:+.4f}")
    open(OUT / 'verdict_bi.txt', 'w').write(line + '\n'); print(line)


if __name__ == '__main__':
    main(sys.argv[1])
