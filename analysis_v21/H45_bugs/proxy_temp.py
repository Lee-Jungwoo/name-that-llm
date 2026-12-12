"""v21-H45 (i) 단독 행(m = 1) 온도 대리 (design 5797755 1.1). Av734p20 infer.py의 blend · decide_scores를 원문 그대로 읽어 씀.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H45_bugs/proxy_temp.py > analysis_v21/H45_bugs/logs/temp.log
"""
import ast, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'analysis_v21/H25_all')); sys.path.insert(0, str(ROOT / 'tools/eval'))
from judge_h20 import load_base, lsm, READERS  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402
INFER = ROOT / 'out/v20/H19/kernel_out_Av734p20/infer.py'
OUT = ROOT / 'out/v21/H45'; OUT.mkdir(parents=True, exist_ok=True)
REPS, M, SEED0, NBOOT = 20, 3, 500, 2000
W_READ = {'q14v5': 3.0, 'q8v5': 2.0, 'll8v5': 1.0}
W_REST = 12.0 + 0.25 + 0.10 + 2.5 + 1.0 + 1.0          # svc4 · tfidf · distort · n14b · q25 · deb plain
TWIN, W_TWIN_REST, W_GAUSS = 0.35, 2.5 + 1.0, 0.70 + 0.44
W_PLAIN = sum(W_READ.values()) + W_REST                # 22.85
W_ALL = W_PLAIN + TWIN * (sum(W_READ.values()) + W_TWIN_REST) + W_GAUSS   # 27.315
N_TERMS, N_PLAIN = 16, 9
T0 = time.time()


def log(*x):
    print(f'[{time.time() - T0:6.1f}s]', *x, flush=True)


def load_funcs(y):
    """infer.py에서 blend · decide_scores 정의만 떼어 a · COMP_P · y를 넣고 실행."""
    src = INFER.read_text(); tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('blend', 'decide_scores')]
    assert len(body) == 2
    ns = dict(np=np, a=SimpleNamespace(sk_div=1, sinkhorn=0.30, sinkhorn_target_mix=0.35, comp_w=0.0), COMP_P=None, y=y)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(INFER), 'exec'), ns)
    return ns['blend'], ns['decide_scores']


def fake_check(blend):
    """행 4개: 0..2 = 한 묶음(m = 3), 3 = 단독. 항 16개, A 무게."""
    rs = np.random.RandomState(0); n = 4; terms = {}
    def lp():
        return lsm(rs.randn(n, 18) * 2)
    for k, w in [('svc4', 12.0), ('tfidf', .25), ('distort', .10), ('q14v5', 3.0), ('q8v5', 2.0), ('ll8v5', 1.0), ('n14b', 2.5), ('q25', 1.0), ('deb', 1.0)]:
        terms[k] = lp() * w
    grp = np.array([1, 1, 1, 0], bool)
    for k, w in [('q14v5', 3.0), ('q8v5', 2.0), ('ll8v5', 1.0), ('n14b', 2.5), ('q25', 1.0)]:
        terms[k + '_twin'] = np.where(grp[:, None], lp(), 0.0) * w * TWIN
    for k, w in [('q14v5', .70), ('q8v5', .44)]:
        terms[k + '_gauss'] = np.where(grp[:, None], lp(), 0.0) * w
    P = blend(terms); plain = sum(v for k, v in terms.items() if not k.endswith(('_twin', '_gauss')))
    active = sum(abs(v).max() > 0 for v in terms.values())
    P_exp = np.exp(plain[3] / 16 - (plain[3] / 16).max()); P_exp /= P_exp.sum()
    ok = bool(np.allclose(P[3], P_exp)) and bool(active == 16)
    # 행별 무게 정규화 판: m = 1 행 = plain / 22.85, 묶음 행 = 합 / 27.315 → 둘을 같은 전체 배율(27.315 / 16)로 놓으면 m = 1 행만 × 1.1954
    ratio_w = W_ALL / W_PLAIN; ratio_n = N_TERMS / N_PLAIN
    return dict(active=int(active), single_row_equals_plain_over_16=ok, m1_flatter_by_weight=round(W_PLAIN / W_ALL, 4),
                fix_F1_scale=round(ratio_w, 4), fix_F2_scale=round(ratio_n, 4),
                single_row_top_prob_now=round(float(P[3].max()), 4),
                single_row_top_prob_F1=round(float(np.exp(lsm((plain[3] / 16 * ratio_w)[None]))[0].max()), 4))


def paired2(y, old, new, groups, seed=0):   # H25 proxy_all.paired2와 같은 식
    rs = np.random.RandomState(seed)
    d = wba(y, new) - wba(y, old); fix = int(((new == y) & (old != y)).sum()); brk = int(((new != y) & (old == y)).sum())
    ug = np.unique(groups); gi = {g: np.flatnonzero(groups == g) for g in ug}; bs = []
    for _ in range(NBOOT):
        ix = np.concatenate([gi[g] for g in rs.choice(ug, len(ug))]); bs.append(wba(y[ix], new[ix]) - wba(y[ix], old[ix]))
    n = len(y); f = (fix + brk) / n; sd = float(np.sqrt(f / n)); bsd = float(np.std(bs))
    return dict(n=n, ba_old=round(wba(y, old), 4), ba_new=round(wba(y, new), 4), delta=round(d, 4),
                ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], fix=fix, brk=brk,
                two_sd=round(max(2 * sd, 2 * bsd), 4))


def nll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1)).mean())


def ece(P, y, nb=15):
    c = P.max(1); a = (P.argmax(1) == y).astype(float); e = 0.0
    for lo in np.linspace(0, 1, nb + 1)[:-1]:
        m = (c > lo) & (c <= lo + 1 / nb)
        if m.any(): e += m.mean() * abs(a[m].mean() - c[m].mean())
    return float(e)


def best_T(lpn, y):
    r = minimize_scalar(lambda t: nll(np.exp(lsm(lpn * t)), y), bounds=(0.2, 5.0), method='bounded'); return float(r.x)


def run(share, blend, decide_scores, base):
    tr, LA, y, fold, LR, gz = base
    pid = np.asarray(tr.prompt_id.astype(str).tolist()); up = np.unique(pid)
    V = {k: [] for k in ('y', 'pid', 'single', 'F0', 'F1', 'F2', 'argmax')}
    LP = {k: [] for k in ('F0', 'F1', 'F2')}
    for r in range(REPS):
        rs = np.random.RandomState(SEED0 + r)
        ix = np.concatenate([rs.choice(np.flatnonzero(pid == p), M, replace=False) for p in up])
        assert (gz[f'ix_{r}'] == ix).all()
        sp = set(np.random.RandomState(900 + r).choice(up, int(round(share * len(up))), replace=False))
        single = np.array([p in sp for p in pid[ix]]); grp = ~single
        g = np.unique(pid[ix], return_inverse=True)[1]
        def centre(Lx):
            C = Lx.copy()
            for gg in np.unique(g[grp]):
                m = grp & (g == gg); C[m] -= C[m].mean(0)
            return lsm(C)
        terms = {n: W_READ[n] * LR[n][ix] for n in READERS}
        terms['rest'] = W_REST * LA[ix]
        for n in READERS:
            terms[n + '_twin'] = np.where(grp[:, None], centre(LR[n][ix]), 0.0) * W_READ[n] * TWIN
        terms['rest_twin'] = np.where(grp[:, None], centre(LA[ix]), 0.0) * W_TWIN_REST * TWIN
        terms['gauss'] = np.where(grp[:, None], gz[f'sb_{r}'], 0.0) * W_GAUSS
        # 대리 항은 11개 → A의 항 수 16으로 나누게 맞춤(blend 원문 앞에 0 아닌 더미 없이: 합 / 16을 직접)
        total = sum(terms.values()); lpn0 = total / N_TERMS
        assert np.allclose(np.log(blend({'t': total * (1.0)}) + 1e-300).argmax(1), lpn0.argmax(1))   # blend 원문 경로 확인(항 1개면 active 1)
        scale = {'F0': np.ones(len(ix)), 'F1': np.where(single, W_ALL / W_PLAIN, 1.0), 'F2': np.where(single, N_TERMS / N_PLAIN, 1.0)}
        for k, s in scale.items():
            lpn = lpn0 * s[:, None]
            P = np.exp(lsm(lpn))
            V[k].append(decide_scores(P).argmax(1)); LP[k].append(lpn)
        V['y'].append(y[ix]); V['pid'].append(pid[ix]); V['single'].append(single); V['argmax'].append(lpn0.argmax(1))
    Vc = {k: np.concatenate(v) for k, v in V.items()}; LPc = {k: np.concatenate(v) for k, v in LP.items()}
    yy, cl, s1 = Vc['y'], Vc['pid'], Vc['single']
    res = dict(share=share, rows=int(len(yy)), single_rows=int(s1.sum()),
               ba_argmax_noSinkhorn=round(wba(yy, Vc['argmax']), 4),
               ba=dict({k: round(wba(yy, Vc[k]), 4) for k in ('F0', 'F1', 'F2')}),
               ba_single=dict({k: round(wba(yy[s1], Vc[k][s1]), 4) for k in ('F0', 'F1', 'F2')}),
               ba_group=dict({k: round(wba(yy[~s1], Vc[k][~s1]), 4) for k in ('F0', 'F1', 'F2')}),
               cmp=dict(F1=paired2(yy, Vc['F0'], Vc['F1'], cl), F2=paired2(yy, Vc['F0'], Vc['F2'], cl)),
               changed=dict(F1=int((Vc['F1'] != Vc['F0']).sum()), F2=int((Vc['F2'] != Vc['F0']).sum())))
    cal = {}
    for k in ('F0', 'F1', 'F2'):
        P1 = np.exp(lsm(LPc[k][s1])); Pg = np.exp(lsm(LPc[k][~s1]))
        cal[k] = dict(nll_single=round(nll(P1, yy[s1]), 4), ece_single=round(ece(P1, yy[s1]), 4),
                      nll_group=round(nll(Pg, yy[~s1]), 4), ece_group=round(ece(Pg, yy[~s1]), 4))
    res['calib'] = cal
    res['nll_delta_single_F1'] = round(cal['F1']['nll_single'] - cal['F0']['nll_single'], 4)
    res['best_T_F0'] = dict(single=round(best_T(LPc['F0'][s1], yy[s1]), 3), group=round(best_T(LPc['F0'][~s1], yy[~s1]), 3))
    return res


def main():
    tr, LA, y, fold = load_base(); LR = {}
    for n in READERS:
        d = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True); LR[n] = lsm(d['logits'].astype(np.float64))
    gz = np.load(ROOT / 'out/v21/H25/gauss_scores.npz')
    blend, decide_scores = load_funcs(y)
    fc = fake_check(blend); log('fake', json.dumps(fc))
    out = dict(design='5797755', fake=fc, runs={})
    for share in (0.4, 0.2, 0.6):
        r = run(share, blend, decide_scores, (tr, LA, y, fold, LR, gz)); out['runs'][str(share)] = r
        log(f'share {share}', json.dumps(r, ensure_ascii=False))
    m = out['runs']['0.4']; c = m['cmp']['F1']
    reproduced = fc['single_row_equals_plain_over_16'] and abs(fc['fix_F1_scale'] - 1) > 1e-6
    verdict = '고침 카드' if (reproduced and c['delta'] >= 0) else ('고치지 않음' if reproduced else '재현 안 됨')
    strong = (m['nll_delta_single_F1'] <= -0.02) and (c['delta'] >= max(0.0025, c['two_sd'])) and (m['ba_group']['F0'] - m['ba_group']['F1'] <= 0.0005)
    noise = (c['fix'] + c['brk']) > 0 and abs(c['fix'] - c['brk']) <= np.sqrt(c['fix'] + c['brk'])
    out['judge'] = dict(reproduced=bool(reproduced), F1_delta=c['delta'], ci95=c['ci95'], two_sd=c['two_sd'], fix=c['fix'], brk=c['brk'],
                        verdict=verdict, strong_agy=bool(strong), within_sqrt_noise=bool(noise))
    log('== H45 TEMP JUDGE', json.dumps(out['judge'], ensure_ascii=False))
    (OUT / 'temp.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
