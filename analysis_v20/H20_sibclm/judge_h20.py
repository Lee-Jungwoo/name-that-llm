"""v20-H20 판정(design.md 2장, 결과 전 커밋). 커널 출력 train_feats.npz(train 2,699행 × 태그 특징) → P0 판정 · 참고 지표.

    .venv/bin/python analysis_v20/H20_sibclm/judge_h20.py <train_feats.npz> <out_dir>
    .venv/bin/python analysis_v20/H20_sibclm/judge_h20.py --selftest <out_dir>      # 자기 대조: w 0 / 균등 head → Δ 0, A 근사 OOF BA 재현

A 근사 OOF = L24 세 칸(q8v5 · ll8v5 · q14v5) B0 정직 OOF의 log-softmax 평균(ntl_eval 열 순서, v20-H7 변환본).
head = StandardScaler + 다항 로지스틱, C 격자 {0.01, 0.03, 0.1, 0.3, 1}은 맞춤 행 안 프롬프트 묶음 5-fold logloss로 고름(sanpier 꼴).
결정 = A argmax가 무리 클래스인 행만 argmax_k(log p_A[무리 열] + W · log p_head), 바뀐 비율 > MAXCH면 전부 건너뜀.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/eval'))
from ntl_eval import LABELS, wba  # noqa: E402

W, MAXCH, CGRID, NBOOT = 0.5, 0.25, (0.01, 0.03, 0.1, 0.3, 1.0), 2000
REF_BA, REF_BA0 = 0.6402, 0.6426     # design.md 1(a)
READERS = ['q8v5', 'll8v5', 'q14v5']


def lsm(x):
    x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))


def load_base():
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv')
    Ls = []
    for n in READERS:
        d = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True)
        assert [str(x) for x in d['labels']] == LABELS and (d['ids'].astype(str) == tr.id.astype(str).values).all()
        Ls.append(lsm(d['logits'].astype(np.float64))); y = d['y'].astype(int); fold_saved = d['fold'].astype(int)
    assert (np.array(LABELS)[y] == tr.model.values).all(), '정답 라벨 순서가 다름'
    P = np.array(sorted(tr.prompt_id.unique())); np.random.RandomState(0).shuffle(P)
    fold = tr.prompt_id.map({p: i % 5 for i, p in enumerate(P)}).values.astype(int)
    assert (fold == fold_saved).all(), 'B0 분할이 H7 저장본과 다름'
    return tr, lsm(sum(Ls) / len(Ls)), y, fold


def fit_head(X, yy, groups):
    best = None
    for C in CGRID:
        ll, n = 0.0, 0
        gk = GroupKFold(min(5, len(np.unique(groups))))
        for a, b in gk.split(X, yy, groups):
            if len(np.unique(yy[a])) < len(np.unique(yy)): continue
            sc = StandardScaler().fit(X[a]); m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(X[a]), yy[a])
            p = np.clip(m.predict_proba(sc.transform(X[b])), 1e-9, 1); idx = np.searchsorted(m.classes_, yy[b])
            ll += -np.log(p[np.arange(len(b)), idx]).sum(); n += len(b)
        if best is None or ll < best[0]: best = (ll, C)
    sc = StandardScaler().fit(X); m = LogisticRegression(C=best[1], max_iter=5000).fit(sc.transform(X), yy)
    return (lambda Z: m.predict_proba(sc.transform(Z))), best[1]


def decide(logA, fam, rows, ph):
    """rows: 다시 고를 행 번호, ph: 그 행의 head 확률 (len(rows), k). 새 예측(18-way) 전체와 정보."""
    pred = logA.argmax(1).copy()
    if len(rows) == 0: return pred, dict(read=0, changed=0, share=0.0, applied=False)
    new = np.asarray(fam)[(logA[rows][:, fam] + W * np.log(ph + 1e-9)).argmax(1)]
    ch = int((new != pred[rows]).sum()); share = ch / len(rows)
    info = dict(read=int(len(rows)), changed=ch, share=round(share, 4), applied=bool(share <= MAXCH))
    if info['applied']: pred[rows] = new
    return pred, info


def paired(y, old, new, groups, rs):
    d = wba(y, new) - wba(y, old); fix = int(((new == y) & (old != y)).sum()); brk = int(((new != y) & (old == y)).sum())
    ug = np.unique(groups); gi = {g: np.flatnonzero(groups == g) for g in ug}; bs = []
    for _ in range(NBOOT):
        ix = np.concatenate([gi[g] for g in rs.choice(ug, len(ug))]); bs.append(wba(y[ix], new[ix]) - wba(y[ix], old[ix]))
    n = len(y); f = (fix + brk) / n; sd = float(np.sqrt(f / n))
    return dict(n=n, ba_old=round(wba(y, old), 4), ba_new=round(wba(y, new), 4), delta=round(d, 4), ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                fix=fix, brk=brk, f=round(f, 4), sd=round(sd, 4), two_sd=round(2 * sd, 4))


def run(F, out, classes, w_override=None, uniform=False):
    global W
    if w_override is not None: W = w_override
    tr, logA, y, fold = load_base()
    fam = [LABELS.index(c) for c in classes]; k = len(fam)
    ids = F['ids'].astype(str); assert (ids == tr.id.astype(str).values).all(), 'train_feats 행 순서가 train.csv와 다름'
    X, ok = F['feats'].astype(np.float64), F['ok'].astype(bool)
    pid = tr.prompt_id.values; isfam = np.isin(y, fam); predA = logA.argmax(1); routed = np.isin(predA, fam)
    res = dict(classes=classes, W=W, MAXCH=MAXCH, ba_A=round(wba(y, predA), 4), ba_A_fold0=round(wba(y[fold == 0], predA[fold == 0]), 4), ok_rows=int(ok.sum()))
    rs = np.random.RandomState(0)

    def head_probs(fit_mask, apply_mask):
        m = fit_mask & ok & isfam
        if uniform: return np.full((apply_mask.sum(), k), 1.0 / k), None
        hp, C = fit_head(X[m], np.searchsorted(fam, y[m]) if False else np.array([fam.index(v) for v in y[m]]), pid[m])
        return hp(X[apply_mask]), C

    # P0 (판정): head는 B0 fold 1~4 정답 무리 행, 적용은 fold 0의 A 무리 답 행
    app0 = (fold == 0) & routed & ok
    ph0, C0 = head_probs(fold != 0, app0)
    pred0, info0 = decide(logA, fam, np.flatnonzero(app0), ph0)
    f0 = fold == 0
    p0 = paired(y[f0], predA[f0], pred0[f0], pid[f0], rs); p0.update(info0, C=C0, routed_not_ok=int(((fold == 0) & routed & ~ok).sum()))
    p0['pass'] = bool(p0['delta'] >= p0['two_sd'] and p0['fix'] > 1.5 * p0['brk'] and p0['delta'] > 0)
    p0['verdict'] = 'PASS' if p0['pass'] else ('FAIL' if p0['delta'] <= 0 else '묶음')
    res['p0_fold0'] = p0
    # 참고: 5 fold 교차 맞춤 → 2,699행 전체
    predx = predA.copy(); infos = []; hb = np.full(len(y), -1)
    for j in range(5):
        appj = (fold == j) & routed & ok
        phj, Cj = head_probs(fold != j, appj)
        pj, ij = decide(logA, fam, np.flatnonzero(appj), phj); ij['C'] = Cj; infos.append(ij)
        sel = np.flatnonzero(appj); predx[sel] = pj[sel]
        tj = (fold == j) & isfam & ok
        if not uniform and tj.any():
            phh, _ = head_probs(fold != j, tj); hb[np.flatnonzero(tj)] = np.asarray(fam)[phh.argmax(1)]
    p5 = paired(y, predA, predx, pid, rs); p5['per_fold'] = infos; res['ref_5fold'] = p5
    m = (hb >= 0)
    if m.any():
        yy = np.array([fam.index(v) for v in y[m]]); hh = np.array([fam.index(v) for v in hb[m]])
        a4 = np.array([fam.index(v) for v in np.asarray(fam)[logA[m][:, fam].argmax(1)]])
        res['head_alone_ba_k'] = round(float(np.mean([(hh[yy == c] == c).mean() for c in range(k)])), 4)
        res['A_within_ba_k'] = round(float(np.mean([(a4[yy == c] == c).mean() for c in range(k)])), 4)
    out.mkdir(parents=True, exist_ok=True); (out / 'judge.json').write_text(json.dumps(res, indent=1, default=str))
    line = (f"판정 입력: P0 {p0['verdict']} — fold 0 Δ {p0['delta']:+.4f} [{p0['ci95'][0]:+.4f}, {p0['ci95'][1]:+.4f}] (2 SD {p0['two_sd']:.4f}, f {p0['f']:.4f}), "
            f"고침 {p0['fix']} / 망침 {p0['brk']} (× 1.5 조건 {p0['fix'] > 1.5 * p0['brk']}), 읽은 행 {p0['read']} 바뀜 {p0['changed']} ({p0['share']:.1%}, 적용 {p0['applied']}), C {p0['C']}; "
            f"참고 5 fold Δ {p5['delta']:+.4f} [{p5['ci95'][0]:+.4f}, {p5['ci95'][1]:+.4f}] 고침 {p5['fix']} / 망침 {p5['brk']} (2 SD {p5['two_sd']:.4f}); "
            f"head 단독 {k}-way BA {res.get('head_alone_ba_k')} vs A 무리 안 {res.get('A_within_ba_k')}")
    print(json.dumps(res, indent=1, default=str)); print(line)
    (out / 'verdict_line.txt').write_text(line + '\n')
    return res


GEM = ['gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash']

if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        out = Path(sys.argv[2]); tr, logA, y, fold = load_base()
        ba, ba0 = wba(y, logA.argmax(1)), wba(y[fold == 0], logA.argmax(1)[fold == 0])
        assert abs(ba - REF_BA) < 5e-5 and abs(ba0 - REF_BA0) < 5e-5, (ba, ba0)
        rs = np.random.RandomState(1); n = len(y)
        F = dict(ids=tr.id.astype(str).values, ok=np.ones(n, bool), feats=rs.randn(n, 54))
        r1 = run(F, out / 'w0', GEM, w_override=0.0)
        assert r1['p0_fold0']['delta'] == 0 and r1['p0_fold0']['fix'] == 0 and r1['p0_fold0']['brk'] == 0 and r1['ref_5fold']['delta'] == 0, 'w 0인데 Δ ≠ 0'
        r2 = run(F, out / 'uniform', GEM, w_override=0.5, uniform=True)
        assert r2['p0_fold0']['delta'] == 0 and r2['p0_fold0']['changed'] == 0 and r2['ref_5fold']['delta'] == 0, '균등 head인데 Δ ≠ 0'
        # 정답 누설 head(정답 클래스 특징)면 Δ > 0이어야 함: 판정 길이 실제로 행을 바꾸는지
        Xl = rs.randn(n, 54) * 0.1
        for i in range(n):
            if y[i] in [LABELS.index(c) for c in GEM]: Xl[i, GEM.index(LABELS[y[i]])] += 3.0
        r3 = run(dict(ids=F['ids'], ok=F['ok'], feats=Xl), out / 'leak', GEM, w_override=0.5)
        assert r3['p0_fold0']['delta'] > 0 and r3['p0_fold0']['fix'] > 0, '누설 head인데 Δ ≤ 0'
        print(f'SELFTEST PASS: BA {ba:.4f} / fold0 {ba0:.4f}, w0 Δ 0, 균등 Δ 0, 누설 Δ {r3["p0_fold0"]["delta"]:+.4f} (고침 {r3["p0_fold0"]["fix"]}, 바뀜 {r3["p0_fold0"]["share"]:.1%}, 적용 {r3["p0_fold0"]["applied"]})')
    else:
        F = dict(np.load(sys.argv[1], allow_pickle=False))
        classes = [str(c) for c in F['classes']] if 'classes' in F else GEM
        run(F, Path(sys.argv[2]), classes)
