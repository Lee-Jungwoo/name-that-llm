"""v21-H10 판정(design.md, 결과 전 고정).  .venv/bin/python analysis_v21/H10_pclik/judge_h10.py <lik_train.npz> <out_dir>"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
from judge_h20 import load_base, fit_head  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

def oof(X, y, fold, groups):
    P = np.zeros((len(y), len(LABELS)))
    for k in range(5):
        tr, va = fold != k, fold == k
        f, _ = fit_head(X[tr], y[tr], groups[tr]); P[va] = f(X[va])
    return P

def main(npz, out):
    tr, logA, y, fold = load_base(); z = np.load(npz, allow_pickle=True)
    assert (z['ids'].astype(str) == tr.id.astype(str).values).all(); F = z['F'].astype(np.float64)
    assert np.isfinite(F).all(), 'NaN 특징'
    g = tr.prompt_id.values
    P0 = oof(logA, y, fold, g); P1 = oof(np.hstack([logA, F]), y, fold, g); PF = oof(F, y, fold, g)
    a0, a1 = P0.argmax(1), P1.argmax(1); f = float((a0 != a1).mean())
    d = wba(y, a1) - wba(y, a0); sd = np.sqrt(f / len(y)); fix = int(((a1 == y) & (a0 != y)).sum()); brk = int(((a1 != y) & (a0 == y)).sum())
    ok = d >= 2 * sd and fix > 1.3 * brk
    res = dict(ba_ctrl=wba(y, a0), ba_cand=wba(y, a1), delta=d, f=f, two_sd=2 * sd, fixes=fix, breaks=brk, pass_=bool(ok),
               ba_feat_alone=wba(y, PF.argmax(1)), ba_A_raw=wba(y, logA.argmax(1)))
    fam = np.array([l.split('-')[0] for l in LABELS])[y]
    res['by_family'] = {fm: dict(n=int((fam == fm).sum()), fixes=int(((a1 == y) & (a0 != y) & (fam == fm)).sum()), breaks=int(((a1 != y) & (a0 == y) & (fam == fm)).sum())) for fm in sorted(set(fam))}
    verdict = 'PASS' if ok else ('닫음' if d <= 0 else '묶음')
    line = f"판정 입력: P0 {verdict} — Δ {d:+.4f} (2SD {2*sd:.4f}, f {f:.4f}), 고침 {fix} / 망침 {brk}; 대조 BA {res['ba_ctrl']:.4f} → 후보 {res['ba_cand']:.4f}; 우도 단독 BA {res['ba_feat_alone']:.4f}"
    Path(out).mkdir(parents=True, exist_ok=True); json.dump(res, open(Path(out) / 'judge.json', 'w'), indent=1, ensure_ascii=False)
    open(Path(out) / 'verdict_line.txt', 'w').write(line + '\n'); print(json.dumps(res, indent=1, ensure_ascii=False)); print(line)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
