"""v21-H65 card 1 판정 (design 4e13274 카드 1, 결과 전 커밋). PC pool_h65.npz → 판정 입력 줄.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H65_kimint4pc/judge_h65.py out/v21/H65/pc/pool_h65.npz out/v21/H65/judge
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H65_kimint4pc/judge_h65.py --selftest <scratch dir>

머리: (층, 풀링) 12판, fold 안 StandardScaler → PCA 128 → 다항 LR(C 0.5). 바깥 fold j마다 안쪽 4-fold BA로 1판 고름(nested) → 2,699행 정직 OOF H.
융합: Cq′ = Cq + w · H · sel(Cq의 25 % 행), w ∈ {0.25, 0.5, 1.0, 1.5}는 바깥 학습 행의 안쪽 OOF로 고름. 비교 = Cq argmax. J.paired.
채택 후보: Δ ≥ max(2SD, 0.006) ∧ 아래 끝 > 0 ∧ 고침 > 망침 × 1.3. 묶음: 0 < Δ < 그. 기각: Δ ≤ 0 ∨ 머리 BA < q38r4 OOF BA − 0.10.
Kimi 몫: A_w top-3에 kimi ∧ H35 584행(547행)에서 kimi 대 나머지, 바깥 j마다 안쪽 AUC로 1판(PCA 32 + LR C 0.1) → AUC.
  ≥ 0.92 Kimi 단계 대체 카드 · ≥ 0.84 L69 probe(0.8391) 재현 → 공짜 kimi 열 카드 · < 0.80 갈래 닫음 · 사이 묶음.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); sys.path.insert(0, str(ROOT / 'analysis_v21/H12_gptclm'))
import cq_base  # noqa: E402
import judge_h12 as H12  # noqa: E402

WS = (0.25, 0.5, 1.0, 1.5); NPC, C18, NPC_K, CK = 128, 0.5, 32, 0.1
D_MIN, FIXR, HEAD_KILL = 0.006, 1.3, 0.10
AUC_REPL, AUC_PROBE, AUC_CLOSE = 0.92, 0.84, 0.80


def lsm(x):
    x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))


def fit18(X, y, k=18):
    sc = StandardScaler().fit(X); pc = PCA(min(NPC, X.shape[1], len(X) - 1), random_state=0).fit(sc.transform(X))
    lr = LogisticRegression(C=C18, max_iter=1000).fit(pc.transform(sc.transform(X)), y)
    def pred(Z):
        out = np.full((len(Z), k), -30.0); out[:, lr.classes_] = np.maximum(lr.predict_log_proba(pc.transform(sc.transform(Z))), -30.0); return lsm(out)   # R55 고침: log 0 = -inf × sel 0 = nan → argmax 오염
    return pred


def fitk(X, t):
    sc = StandardScaler().fit(X); pc = PCA(min(NPC_K, X.shape[1], len(X) - 1), random_state=0).fit(sc.transform(X))
    lr = LogisticRegression(C=CK, max_iter=3000).fit(pc.transform(sc.transform(X)), t)
    return lambda Z: lr.decision_function(pc.transform(sc.transform(Z)))


def inner_oof(F, y, rows, folds, fitter, kind):
    """rows 안에서 folds(값 목록)로 교차 맞춤한 점수. kind '18' → (n,18) log-prob, 'k' → (n,) 점수."""
    out = np.full((len(y), 18), np.nan) if kind == '18' else np.full(len(y), np.nan)
    for f in folds:
        fit = rows & (FOLD != f); app = rows & (FOLD == f)
        if app.any():
            out[app] = fitter(F[fit], y[fit] if kind == '18' else (y[fit] == KIM).astype(int))(F[app])
    return out


def run(pool, outdir, b=None):
    global FOLD, KIM
    b = b or cq_base.load(); J, y, fold, labels, wba = b['J'], b['y'], b['fold'], b['LABELS'], b['wba']
    FOLD, KIM = fold, labels.index('kimi-k3'); n = len(y); pid = b['tr'].prompt_id.values
    z = np.load(pool, allow_pickle=False); ids = [str(s) for s in z['ids']]; pos = {s: i for i, s in enumerate(ids)}
    assert sorted(ids) == sorted(b['ids']), 'pool ids != train ids'
    perm = np.array([pos[s] for s in b['ids']])
    cfgs = [(p, int(l)) for l in z['layers'] for p in ('mean', 'last')]
    FE = {c: z[f'{c[0]}_{c[1]}'][perm].astype(np.float32) for c in cfgs}
    nan = sum(int((~np.isfinite(v)).sum()) for v in FE.values()); assert nan == 0, nan
    Cq, Bn, Q = b['Cq'], b['Bn'], b['Q']; s = np.sort(Bn, 1); mg = s[:, -1] - s[:, -2]; sel = mg <= np.quantile(mg, 0.25)
    H = np.full((n, 18), np.nan); pred = Cq.argmax(1).copy(); chosen = []; F = list(range(5))
    for j in F:
        tr_ = fold != j; inner = [f for f in F if f != j]; best = None
        for c in cfgs:
            oo = inner_oof(FE[c], y, tr_, inner, fit18, '18'); ba = wba(y[tr_], oo[tr_].argmax(1))
            if best is None or ba > best[0]:
                best = (ba, c, oo)
        _, c, oo = best
        bw = max(WS, key=lambda w: wba(y[tr_], (Cq[tr_] + w * oo[tr_] * sel[tr_, None]).argmax(1)))
        app = fold == j; H[app] = fit18(FE[c][tr_], y[tr_])(FE[c][app])
        pred[app] = (Cq[app] + bw * H[app] * sel[app, None]).argmax(1)
        chosen.append(dict(fold=j, cfg=f'{c[0]}_{c[1]}', inner_ba=round(best[0], 4), w=bw)); print('fold', chosen[-1], flush=True)
    pC = Cq.argmax(1); st = J.paired(y, pC, pred, pid, np.random.RandomState(0)); st['changed'] = int((pred != pC).sum())
    ba_h, ba_q = round(wba(y, H.argmax(1)), 4), round(wba(y, Q.argmax(1)), 4)
    agree = round(float((H.argmax(1) == Q.argmax(1)).mean()), 4)
    corr = round(float(np.corrcoef(np.exp(H[sel]).max(1), np.exp(Q[sel]).max(1))[0, 1]), 4)
    thr = max(st['two_sd'], D_MIN)
    if st['delta'] <= 0 or ba_h < ba_q - HEAD_KILL:
        verdict = '기각'
    elif st['delta'] >= thr and st['ci95'][0] > 0 and st['fix'] > FIXR * st['brk']:
        verdict = '채택 후보'
    else:
        verdict = '묶음'
    # Kimi 몫: A_w top-3에 kimi ∧ H35 584행
    A = H12.a_w(b['tr']); ids584 = set(json.load(open(ROOT / 'analysis_v21/H35_kimi/ids.json'))['ids'])
    cand = (np.argsort(-A, 1)[:, :3] == KIM).any(1) & np.array([s in ids584 for s in b['ids']])
    ks = np.full(n, np.nan); kch = []
    for j in F:
        tr_ = cand & (fold != j); inner = [f for f in F if f != j]; best = None
        for c in cfgs:
            oo = inner_oof(FE[c], y, tr_, inner, fitk, 'k'); r = tr_ & np.isfinite(oo)
            a = roc_auc_score((y[r] == KIM).astype(int), oo[r]) if 0 < (y[r] == KIM).sum() < r.sum() else 0.5
            if best is None or a > best[0]:
                best = (a, c)
        app = cand & (fold == j)
        if app.any():
            ks[app] = fitk(FE[best[1]][tr_], (y[tr_] == KIM).astype(int))(FE[best[1]][app])
        kch.append(dict(fold=j, cfg=f'{best[1][0]}_{best[1][1]}', inner_auc=round(float(best[0]), 4)))
    auc = round(float(roc_auc_score((y[cand] == KIM).astype(int), ks[cand])), 4)
    kv = ('Kimi 단계 대체 카드' if auc >= AUC_REPL else 'L69 probe 재현 → 공짜 kimi 열 카드' if auc >= AUC_PROBE
          else '갈래 닫음' if auc < AUC_CLOSE else '묶음')
    res = dict(design='4e13274', n=n, sel=int(sel.sum()), cfgs=[f'{p}_{l}' for p, l in cfgs], chosen=chosen, fused=st, thr=round(thr, 4),
               ba_head=ba_h, ba_q38r4=ba_q, agree_head_q38r4=agree, corr_top_sel=corr, verdict=verdict,
               kimi=dict(n_cand=int(cand.sum()), n_kimi=int((y[cand] == KIM).sum()), auc=auc, chosen=kch, ref_L69_probe=0.8391, ref_F1=0.9419, verdict=kv))
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True); (out / 'judge_h65.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    line = (f"판정 입력: v21-H65 카드 1 (Cq 바탕, 27B LoRA 끔 풀링 머리 nested) Δ {st['delta']:+.4f} [{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] "
            f"(2SD {st['two_sd']}, 문턱 {thr:.4f}, 고침 {st['fix']} 망침 {st['brk']}, f {st['f']}, 바뀐 행 {st['changed']}) | 머리 BA {ba_h} vs q38r4 {ba_q} "
            f"(argmax 일치 {agree}) | {verdict} | Kimi 몫 AUC {auc} (후보 {int(cand.sum())}행, L69 probe 0.8391 · F1 0.9419) → {kv} | design 4e13274")
    (out / 'verdict_line.txt').write_text(line + '\n'); print(line, flush=True)
    return res


def selftest(outdir):
    """무작위 특징 → 기각 · Kimi 닫음, 라벨 누설 특징 → 채택 후보 · Kimi 대체 (작은 차원 256)."""
    b = cq_base.load(); y = b['y']; n = len(y); rng = np.random.default_rng(0); ok = True; out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    for name, leak in (('random', 0.0), ('leak', 1.0)):
        arr = {}
        for l in (16, 63):
            for p in ('mean', 'last'):
                X = rng.normal(size=(n, 256)).astype(np.float32)
                if leak:      # low-rank leak (class directions spread over all dims; an isolated dim is removed by standardize -> PCA)
                    X += leak * rng.normal(size=(18, 256)).astype(np.float32)[y]
                arr[f'{p}_{l}'] = X.astype(np.float16)
        idx = rng.permutation(n); f = out / f'{name}.npz'
        np.savez(f, ids=np.array([b['ids'][i] for i in idx]), layers=np.array([16, 63]), **{k: v[idx] for k, v in arr.items()})
        r = run(f, out / name, b)
        if name == 'random':
            c = r['verdict'] == '기각' and r['kimi']['auc'] < AUC_CLOSE
        else:
            c = r['verdict'] == '채택 후보' and r['kimi']['auc'] >= AUC_REPL
        print(('PASS ' if c else 'FAIL ') + f"selftest {name}: {r['verdict']} Δ {r['fused']['delta']} kimi AUC {r['kimi']['auc']}", flush=True); ok &= c
    print('== SELFTEST H65', 'PASS' if ok else 'FAIL', '==', flush=True)
    return ok


if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        sys.exit(0 if selftest(sys.argv[2]) else 1)
    run(sys.argv[1], sys.argv[2])
