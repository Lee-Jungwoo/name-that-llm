"""v21-H50 R2c-01 묶음 구조 재현기 + R75 바뀐 행 수 (design.md 6153145, 결과 전 고정).

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H50_noinj/repro_h50.py analysis_v21/H50_noinj/out

대역 머리: gauss.py(셀 13 원문)를 B0 OOF 로짓(q14v5 · q8v5 각 18차원)에 맞춤. 쌓기 S = L_A + 0.078 G14 + 0.073 G8.
틀: F0(H9 e2_real 그대로, m=3, capped_agglo) · F1(F0 + prompt 50 % 짝 합침) · F1b(m=2, 모두 짝) · F1c(m=3, 모두 짝).
판: base(n_exact 5 · inj · repel) · E2(겹치는 묶음만 Hungarian) · V1 inj 끔 · V2 inj+repel 끔 · V3 n_exact 0.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H11_s10pre/src')); sys.path.insert(0, str(ROOT / 'analysis_v21/H9_ideas2'))
import gauss as ga  # noqa: E402  (Av734tp 셀 13 그대로)
from measure_h9 import load_base, paired  # noqa: E402
from e2_real import capped_agglo  # noqa: E402
from ntl_eval import LABELS  # noqa: E402

CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)  # 셀 24 _gcfg
W = dict(q14v5=0.70 / 3.0 / 3, q8v5=0.44 / 2.0 / 3)
VARS = dict(base={}, V1_noinj=dict(inj=False), V2_noinj_norepel=dict(inj=False, repel=False), V3_nexact0=dict(n_exact=0))
FRAMES = dict(F0=dict(m=3, q=0.0), F1=dict(m=3, q=0.5), F1b=dict(m=2, q=1.0), F1c=dict(m=3, q=1.0),
              A_full=dict(kind='full'), Q0=dict(kind='q', q=0.0), Q02=dict(kind='q', q=0.2), Q04=dict(kind='q', q=0.4))   # 뒤 넷: design 5장(R1c-01)


def sample(fr, rs, pid, fold, y, texts, acc):
    """반환 (ix, G 묶음 번호 0..; bootstrap 묶음 id)."""
    kind = fr.get('kind', 'F')
    if kind == 'q':   # 진짜 묶음, 크기 1 ~ 4, 다음 행은 확률 q로 이미 든 모델을 같은 fold 다른 prompt에서
        used = set(); ix, G = [], []
        for gi, p in enumerate(rs.permutation(np.unique(pid))):
            rows_p = [i for i in rs.permutation(np.flatnonzero(pid == p)) if i not in used]
            s_ = rs.randint(1, 5); mem = [rows_p.pop()]
            for _ in range(s_ - 1):
                if rs.rand() < fr['q']:
                    c = y[mem[rs.randint(len(mem))]]
                    cand = [i for i in np.flatnonzero((y == c) & (fold == fold[mem[0]]) & (pid != p)) if i not in used and i not in mem]
                    if cand: mem.append(cand[rs.randint(len(cand))]); acc['merged_rows'] += 1; continue
                if rows_p: mem.append(rows_p.pop())
            used.update(mem); ix += mem; G += [gi] * len(mem)
        ix = np.array(ix); G = np.array(G); return ix, G, G.copy()
    ix = np.arange(len(pid)) if kind == 'full' else np.concatenate([rs.choice(np.flatnonzero(pid == p), fr['m'], replace=False) for p in np.unique(pid)])
    v = TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2, max_df=0.05)
    Xc = v.fit_transform(texts[ix]); G = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.15)
    if fr.get('q', 0) > 0:   # 짝 prompt의 행이 든 묶음을 하나로 합침(cap 18)
        P = rs.permutation(np.unique(pid)); npair = int(len(P) * fr['q']) // 2
        for a in range(npair):
            p1, p2 = P[2 * a], P[2 * a + 1]
            g1 = np.unique(G[pid[ix] == p1]); g2 = np.unique(G[pid[ix] == p2]); gs = np.unique(np.r_[g1, g2])
            rows = np.isin(G, gs)
            if rows.sum() <= 18: G[rows] = gs[0]; acc['merged_rows'] += int(rows.sum())
    return ix, np.unique(G, return_inverse=True)[1], pid[ix]
SEEDS = range(200, 205)


def lsm(x):
    x = x - x.max(1, keepdims=True); return x - np.log(np.exp(x).sum(1, keepdims=True))


def e2_assign(S, G):
    """H14 e2_assign 꼴: 크기 2 ~ 18 묶음 중 argmax가 겹치는 묶음만 Hungarian(최대 합)."""
    pred = S.argmax(1).copy(); nch = 0
    for g in np.unique(G):
        r = np.flatnonzero(G == g)
        if len(r) < 2 or len(r) > 18 or len(np.unique(pred[r])) == len(r): continue
        ri, ci = linear_sum_assignment(-S[r]); new = pred.copy(); new[r[ri]] = ci; nch += int((new != pred).sum()); pred = new
    return pred


def main(out):
    t0 = time.time(); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    tr, LA, y, fold = load_base(); pid = np.unique(tr.prompt_id.astype(str).values, return_inverse=True)[1]; texts = tr.text.fillna('').astype(str).values
    Lr = {}
    for n in ('q14v5', 'q8v5'):
        d = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True)
        assert [str(x) for x in d['labels']] == LABELS and (d['ids'].astype(str) == tr.id.astype(str).values).all()
        Lr[n] = lsm(d['logits'].astype(np.float64))
    prm = {}
    for k in range(5):
        I = np.flatnonzero(fold != k)
        for n in Lr:
            p = ga.fit(Lr[n][I], y[I], pid[I], CFG); p['T1'] = p['Tg'] = 3.0; prm[(n, k)] = p
    info = {f'{n}_f{k}': prm[(n, k)]['info'] for (n, k) in prm}
    print('fit done', round(time.time() - t0, 1), 's', json.dumps(info['q8v5_f0']), flush=True)
    res = dict(weights=W, cfg=CFG, fit_info=info, frames={})
    for fname, fr in FRAMES.items():
        acc = dict(y=[], g=[], la=[], E2=[], dup_groups=0, groups=0, merged_rows=0, **{v: [] for v in VARS}, **{f'{v}_gonly': [] for v in VARS})
        size_hist = {}
        for r in (SEEDS if fr.get('kind') != 'full' else [200]):
            rs = np.random.RandomState(r)
            ix, G, bg = sample(fr, rs, pid, fold, y, texts, acc)
            sz = np.bincount(G)
            for s_ in sz: size_hist[int(s_)] = size_hist.get(int(s_), 0) + 1
            yy = y[ix]; acc['groups'] += int((sz >= 2).sum())
            acc['dup_groups'] += int(sum(len(np.unique(yy[G == g])) < sz[g] for g in np.flatnonzero(sz >= 2)))
            fk = fold[ix]; rows_g = (sz[G] >= 2) & (sz[G] <= 18)
            S = {}; Gs = {}; Wg = {}
            for vname, vc in VARS.items():
                Sv = LA[ix].copy(); Gonly = np.zeros((len(ix), 18)); Gw = np.zeros((len(ix), 18))
                for n in Lr:
                    Gn = np.zeros((len(ix), 18))
                    for g in np.unique(G[rows_g]):
                        rr = np.flatnonzero(G == g); kk = np.bincount(fk[rr]).argmax()
                        Gn[rr] = ga.group_logpost(ga.transform(Lr[n][ix[rr]], prm[(n, kk)]), prm[(n, kk)], cfg=vc)
                    Sv += W[n] * Gn; Gonly += Gn; Gw += W[n] * Gn
                S[vname] = Sv; Gs[vname] = Gonly; Wg[vname] = Gw
            acc['y'].append(yy); acc['g'].append(bg * 10 + (r - 200)); acc['la'].append(LA[ix].argmax(1))
            acc['E2'].append(e2_assign(S['base'], G))
            for vname in VARS:
                for sc in (0.5, 2.0): acc.setdefault(f'{vname}_x{sc}', []).append((LA[ix] + sc * Wg[vname]).argmax(1))
                acc[vname].append(S[vname].argmax(1)); acc[f'{vname}_gonly'].append(np.where(rows_g, Gs[vname].argmax(1), -1))
        C = {k: np.concatenate(v) for k, v in acc.items() if isinstance(v, list)}
        fr_res = dict(m=fr.get('m'), q=fr.get('q'), kind=fr.get('kind', 'F'), rows=int(len(C['y'])), groups=acc['groups'], dup_label_groups=acc['dup_groups'],
                      merged_rows=acc['merged_rows'], size_hist=dict(sorted(size_hist.items())),
                      base_vs_LA=paired(C['y'], C['la'], C['base'], C['g']), E2_vs_base=paired(C['y'], C['base'], C['E2'], C['g']))
        for vname in list(VARS)[1:]:
            fr_res[f'{vname}_vs_base'] = paired(C['y'], C['base'], C[vname], C['g'])
            fr_res[f'{vname}_changed_rows'] = int((C[vname] != C['base']).sum())
            for sc in (0.5, 2.0): fr_res[f'{vname}_vs_base_wx{sc}'] = paired(C['y'], C[f'base_x{sc}'], C[f'{vname}_x{sc}'], C['g'])
            fr_res[f'{vname}_gauss_only_changed_rows'] = int(((C[f'{vname}_gonly'] != C['base_gonly']) & (C['base_gonly'] >= 0)).sum())
        res['frames'][fname] = fr_res
        print('==', fname, json.dumps(fr_res), round(time.time() - t0, 1), 's', flush=True)
    F0, F1 = res['frames']['F0'], res['frames']['F1']
    gate = dict(F1_E2_le_minus_2sd=bool(F1['E2_vs_base']['delta'] <= -F1['E2_vs_base']['two_sd']), F0_E2_gt_0=bool(F0['E2_vs_base']['delta'] > 0))
    gate['pass'] = gate['F1_E2_le_minus_2sd'] and gate['F0_E2_gt_0']
    r75 = {v: dict(F0=F0[f'{v}_changed_rows'], F1=F1[f'{v}_changed_rows']) for v in list(VARS)[1:]}
    r75_pass = max(r75['V1_noinj'].values()) >= 20
    cand = {}
    for v in list(VARS)[1:]:
        a, b = F1[f'{v}_vs_base'], F0[f'{v}_vs_base']
        cand[v] = 'SUPPORT' if (a['delta'] >= a['two_sd'] and a['delta'] > 0 and b['delta'] >= -b['sd']) else ('NO_SUPPORT' if a['delta'] <= 0 else 'NEUTRAL')
    Fr = res['frames']; q4, q0, af = Fr['Q04']['V2_noinj_norepel_vs_base'], Fr['Q0']['V2_noinj_norepel_vs_base'], Fr['A_full']['V2_noinj_norepel_vs_base']
    r1c01 = dict(Q04_ge_2sd=bool(q4['delta'] >= q4['two_sd'] and q4['delta'] > 0), Q0_ge_m0005=bool(q0['delta'] >= -0.005),
                 A_full_V2=af['delta'], A_full_le_m0010=bool(af['delta'] <= -0.010),
                 trend_V2=[Fr[f]['V2_noinj_norepel_vs_base']['delta'] for f in ('Q0', 'Q02', 'Q04')])
    r1c01['pass'] = r1c01['Q04_ge_2sd'] and r1c01['Q0_ge_m0005']
    r75['V2_noinj_norepel']['pass'] = max(F0['V2_noinj_norepel_changed_rows'], F1['V2_noinj_norepel_changed_rows']) >= 20
    res.update(r1c01=r1c01, gate=gate, r75=r75, r75_pass=r75_pass, candidate=cand if gate['pass'] else 'GATE_FAIL (재현기 안 씀)', seconds=round(time.time() - t0, 1))
    (out / 'repro_h50.json').write_text(json.dumps(res, indent=1, default=float))
    print('판정 입력:', json.dumps(dict(r1c01=r1c01, F1_V2=F1['V2_noinj_norepel_vs_base']['delta'], F0_V2=F0['V2_noinj_norepel_vs_base']['delta'], gate=gate, r75=r75, r75_pass=r75_pass, candidate=res['candidate'],
                                       F1_V1=F1['V1_noinj_vs_base']['delta'], F0_V1=F0['V1_noinj_vs_base']['delta'],
                                       F1_E2=F1['E2_vs_base']['delta'], F0_E2=F0['E2_vs_base']['delta'])), flush=True)
    print('== H50 REPRO DONE', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
