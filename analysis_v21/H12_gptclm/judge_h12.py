"""v21-H12 판정 (design.md 3장, 결과 전 커밋). 커널 출력 두 개(sanpier 어댑터 읽기 · 우리 어댑터 읽기, train 2,699행 × 54 특징) → P0 판정.

    .venv/bin/python analysis_v21/H12_gptclm/judge_h12.py <train_feats_sanpier.npz> <train_feats_ours.npz> <out_dir> [--ref out/v21/H12/sanpier/ntl_classlm_reference.json]
    .venv/bin/python analysis_v21/H12_gptclm/judge_h12.py --selftest <out_dir>

(1) 재현 관문: sanpier 특징 head 4-way OOF BA(공식 GPT 600행, B0 프롬프트 묶음 5 fold 교차 맞춤, C 격자 안쪽 CV) = 0.672 ± 0.02.
(2) 주 지표: 같은 교차 맞춤으로 우리 특징 head 4-way BA − sanpier, f = (고침 + 망침)/600, 문턱 max(0.025, 2√(f/600)), 묶음 bootstrap 95% 아래 > 0.
(3) A_w 흉내: A_w = log-softmax(3·q14v5 + 2·q8v5 + 1·ll8v5)(v20-H7 B0 정직 OOF), A_w 답이 GPT 넷인 행만 argmax_4(log p_A + 0.5 log p_head),
    바뀜 > 25 %면 그 fold 건너뜀(sanpier 단계 꼴). 18-way Δ(우리 단계 − sanpier 단계) > 0 그리고 고침 > 망침.
PASS = (1) ∧ (2) ∧ (3). FAIL = (2)의 Δ ≤ 0. 그 밖(관문 통과)은 묶음. (1) 실패면 '재현 FAIL'(판정 안 함).
head 맞춤 · 결정 함수는 v20-H20 judge_h20.py의 fit_head · decide · paired를 그대로 부름.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/eval')); sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
from ntl_eval import LABELS, wba  # noqa: E402
import judge_h20 as J  # noqa: E402

GPT4 = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra']
REF_HEAD, REF_TOL, MIN_D = 0.672, 0.02, 0.025
WA = {'q14v5': 3.0, 'q8v5': 2.0, 'll8v5': 1.0}


def a_w(tr):
    L = 0
    for n, w in WA.items():
        d = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True)
        assert [str(x) for x in d['labels']] == LABELS and (d['ids'].astype(str) == tr.id.astype(str).values).all()
        L = L + w * J.lsm(d['logits'].astype(np.float64))
    return J.lsm(L)


def boot_pair(y, a, b, groups, rs, n=2000):
    ug = np.unique(groups); gi = {g: np.flatnonzero(groups == g) for g in ug}; bs = []
    for _ in range(n):
        ix = np.concatenate([gi[g] for g in rs.choice(ug, len(ug))]); bs.append(wba(y[ix], b[ix]) - wba(y[ix], a[ix]))
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def head_oof(X, ok, y, fam, fold, pid):
    """정답 무리 행만: fold j 행을 fold ≠ j 행 head로 예측 → 무리 안 예측 라벨(18-way 번호), 그리고 fold별 head 함수."""
    isf = np.isin(y, fam) & ok; pred = np.full(len(y), -1); heads = {}
    for j in range(5):
        m = isf & (fold != j); hp, C = J.fit_head(X[m], np.array([fam.index(v) for v in y[m]]), pid[m]); heads[j] = (hp, C)
        t = isf & (fold == j)
        if t.any(): pred[t] = np.asarray(fam)[hp(X[t]).argmax(1)]
    return pred, heads


def stage(logA, fam, fold, ok, X, heads):
    predA = logA.argmax(1); pred = predA.copy(); infos = []
    for j in range(5):
        app = (fold == j) & np.isin(predA, fam) & ok
        if not app.any(): continue
        pj, info = J.decide(logA, fam, np.flatnonzero(app), heads[j][0](X[app])); info['C'] = heads[j][1]; infos.append(info)
        sel = np.flatnonzero(app); pred[sel] = pj[sel]
    return pred, infos


def run(Fs, Fo, out, ref=None):
    tr, _, y, fold = J.load_base(); logA = a_w(tr); pid = tr.prompt_id.values
    fam = [LABELS.index(c) for c in GPT4]; rs = np.random.RandomState(0)
    for F in (Fs, Fo): assert (F['ids'].astype(str) == tr.id.astype(str).values).all(), 'train_feats 행 순서'
    Xs, Xo = Fs['feats'].astype(np.float64), Fo['feats'].astype(np.float64); ok = Fs['ok'].astype(bool) & Fo['ok'].astype(bool)
    res = dict(ba_Aw=round(wba(y, logA.argmax(1)), 4), ok_rows=int(ok.sum()), W=J.W, MAXCH=J.MAXCH)
    hs, Hs = head_oof(Xs, ok, y, fam, fold, pid); ho, Ho = head_oof(Xo, ok, y, fam, fold, pid)
    g = np.isin(y, fam) & ok & (hs >= 0) & (ho >= 0)
    ba_s, ba_o = wba(y[g], hs[g]), wba(y[g], ho[g]); fix = int(((ho == y) & (hs != y) & g).sum()); brk = int(((ho != y) & (hs == y) & g).sum())
    n = int(g.sum()); f = (fix + brk) / n; thr = max(MIN_D, 2 * np.sqrt(f / n)); ci = boot_pair(y[g], hs[g], ho[g], pid[g], rs)
    aw4 = np.asarray(fam)[logA[g][:, fam].argmax(1)]
    res['repro'] = dict(head_ba4_sanpier=round(ba_s, 4), ref=REF_HEAD, tol=REF_TOL, ok=bool(abs(ba_s - REF_HEAD) <= REF_TOL), C=[Hs[j][1] for j in range(5)])
    res['head'] = dict(n=n, ba4_sanpier=round(ba_s, 4), ba4_ours=round(ba_o, 4), delta=round(ba_o - ba_s, 4), ci95=ci, fix=fix, brk=brk, f=round(f, 4),
                       thr=round(float(thr), 4), C_ours=[Ho[j][1] for j in range(5)], Aw_within_ba4=round(wba(y[g], aw4), 4))
    ps, infs = stage(logA, fam, fold, ok, Xs, Hs); po, info = stage(logA, fam, fold, ok, Xo, Ho)
    pA = logA.argmax(1)
    st = J.paired(y, ps, po, pid, rs); st['vs_Aw_sanpier'] = round(wba(y, ps) - wba(y, pA), 4); st['vs_Aw_ours'] = round(wba(y, po) - wba(y, pA), 4)
    st['per_fold_sanpier'] = infs; st['per_fold_ours'] = info; res['stage'] = st
    if ref is not None:
        R = json.load(open(ref)); pos = {s: i for i, s in enumerate(tr.id.astype(str))}; ix = [pos[s] for s in R['ids'] if s in pos]
        rf = np.array(R['feats'])[[k for k, s in enumerate(R['ids']) if s in pos]]
        res['ref_drift'] = dict(rows=len(ix), max_abs_feat_diff=round(float(np.nanmax(np.abs(Xs[ix] - rf))), 5) if ix else None)
    h = res['head']; c3 = st['delta'] > 0 and st['fix'] > st['brk']
    if not res['repro']['ok']: v = '재현 FAIL'
    elif h['delta'] >= h['thr'] and h['ci95'][0] > 0 and c3: v = 'PASS'
    elif h['delta'] <= 0: v = 'FAIL'
    else: v = '묶음'
    res['verdict'] = v
    out.mkdir(parents=True, exist_ok=True); (out / 'judge.json').write_text(json.dumps(res, indent=1, default=str))
    line = (f"== 판정 입력 (v21-H12 P0): 재현 sanpier head 4-way {ba_s:.4f} (0.672±0.02 {res['repro']['ok']}) | head Δ {h['delta']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] "
            f"(문턱 {h['thr']:.4f}, f {h['f']:.4f}, 고침 {fix} / 망침 {brk}, 우리 {ba_o:.4f}) | A_w 흉내 18-way Δ {st['delta']:+.4f} [{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] "
            f"고침 {st['fix']} / 망침 {st['brk']} | {v} ==")
    print(json.dumps(res, indent=1, default=str)); print(line); (out / 'verdict_line.txt').write_text(line + '\n')
    return res


if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        out = Path(sys.argv[2]); tr, _, y, fold = J.load_base(); n = len(y); rs = np.random.RandomState(1)
        print('A_w BA', round(wba(y, a_w(tr).argmax(1)), 4))
        base = dict(ids=tr.id.astype(str).values, ok=np.ones(n, bool), feats=rs.randn(n, 54))
        r1 = run(base, base, out / 'same')
        assert r1['head']['delta'] == 0 and r1['stage']['delta'] == 0 and r1['verdict'] in ('FAIL', '재현 FAIL'), '같은 특징인데 Δ ≠ 0'
        fam = [LABELS.index(c) for c in GPT4]; Xl = base['feats'].copy()
        for i in range(n):
            if y[i] in fam: Xl[i, fam.index(y[i])] += 1.5
        r2 = run(base, dict(base, feats=Xl), out / 'leak')
        assert r2['head']['delta'] > 0.05 and r2['stage']['delta'] > 0, '누설 특징인데 Δ ≤ 0'
        print(f"SELFTEST PASS: 같은 특징 Δ 0 ({r1['verdict']}), 누설 head Δ {r2['head']['delta']:+.4f} 단계 Δ {r2['stage']['delta']:+.4f} ({r2['verdict']})")
    else:
        a = sys.argv[1:]; ref = None
        if '--ref' in a: i = a.index('--ref'); ref = a[i + 1]; a = a[:i] + a[i + 2:]
        run(dict(np.load(a[0], allow_pickle=False)), dict(np.load(a[1], allow_pickle=False)), Path(a[2]), ref)
