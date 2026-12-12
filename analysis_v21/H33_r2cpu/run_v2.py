"""v21-H33 R2-01 판정(design 62f5dce 3장 + 2c677e4): gauss v2를 두 틀에서 잼.
F1 = H16 gauss_oof 틀(B0 fold k, fold 안 m 3 × 5번, RandomState(200 + r)), F2 = H25 gauss_frame 틀(반복 20 × 프롬프트 150 × 3행, RandomState(500 + r)).
기준 = A 배포 in-sample LW fit(gauss.py), 후보 = v2 OOF fit, 참고 = OOF LW fit(H18). 쌓기 = L_A + W·S.
usage: python run_v2.py FEATDIR OUTDIR   (FEATDIR: Z_q8v5_f{a}.npy, heads_q8v5_f{a}.npz [, Z_q14v5_f{a}.npy → 공동 판])"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in (HERE, ROOT / 'analysis_v21/H11_s10pre/src', ROOT / 'analysis_v21/H9_ideas2', ROOT / 'tools/eval'):
    sys.path.insert(0, str(p))
import gauss as ga  # noqa: E402
import gauss_v2 as g2  # noqa: E402
from measure_h9 import load_base, paired, wba  # noqa: E402
from ntl_eval import LABELS  # noqa: E402
A_LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash',
            'gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)   # 셀 24
W8, W14 = 0.073, 0.70 / 2.0 / 3   # A 비례(H16 W_G 식 그대로)
T0 = time.time()


def log(*a): print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def paired2(y, old, new, groups, seed=0, nboot=2000):   # proxy_all.paired2 그대로(H25 틀)
    rs = np.random.RandomState(seed)
    d = wba(y, new) - wba(y, old); fix = int(((new == y) & (old != y)).sum()); brk = int(((new != y) & (old == y)).sum())
    ug = np.unique(groups); gi = {g: np.flatnonzero(groups == g) for g in ug}; bs = []
    for _ in range(nboot):
        ix = np.concatenate([gi[g] for g in rs.choice(ug, len(ug))]); bs.append(wba(y[ix], new[ix]) - wba(y[ix], old[ix]))
    n = len(y); f = (fix + brk) / n; sd = float(np.sqrt(f / n)); bsd = float(np.std(bs))
    return dict(n=n, ba_old=round(wba(y, old), 4), ba_new=round(wba(y, new), 4), delta=round(d, 4),
                ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], fix=fix, brk=brk, f=round(f, 4),
                two_sd_paired=round(2 * sd, 4), two_sd_boot=round(2 * bsd, 4), two_sd=round(max(2 * sd, 2 * bsd), 4))


def ok(s):
    return s['delta'] >= max(0.004, s['two_sd']) and s['ci95'][0] > 0 and s['fix'] > 1.5 * s['brk']


def main(fd, out):
    out.mkdir(parents=True, exist_ok=True)
    tr, LA, y, fold = load_base(); pid_s = np.asarray(tr.prompt_id.astype(str).tolist()); pid = np.unique(pid_s, return_inverse=True)[1]
    d = np.load(ROOT / 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz', allow_pickle=True); f2a = d['pair_fold_to_adapter'].astype(int); Lq8 = d['logits']
    Z = {k: np.load(fd / f'Z_q8v5_f{f2a[k]}.npy').astype(np.float32) for k in range(5)}
    joint = all((fd / f'Z_q14v5_f{f2a[k]}.npy').exists() for k in range(5))
    Z14 = {k: np.load(fd / f'Z_q14v5_f{f2a[k]}.npy').astype(np.float32) for k in range(5)} if joint else None
    perm = [A_LABELS.index(l) for l in LABELS]; res = dict(joint=joint)
    agree = []
    for k in range(5):
        h = np.load(fd / f'heads_q8v5_f{f2a[k]}.npz'); H = np.flatnonzero(fold == k)
        agree.append(float((((Z[k][H] @ h['plain.weight'].T + h['plain.bias'])[:, perm]).argmax(1) == Lq8[H].argmax(1)).mean()))
    res['K0'] = dict(agree=[round(a, 4) for a in agree], pass_=bool(min(agree) >= 0.97)); log('K0', res['K0'])
    if not res['K0']['pass_']:
        (out / 'r2_01.json').write_text(json.dumps(res, indent=1)); print('== H33 V2 DONE K0_FAIL', flush=True); return
    oof = lambda ZZ: sum(np.where((fold == k)[:, None], ZZ[k], 0) for k in range(5)).astype(np.float32)
    Zoof = oof(Z); Zoof14 = oof(Z14) if joint else None
    PB, PO, PV, PJ, PB14 = {}, {}, {}, {}, {}
    for k in range(5):
        I = np.flatnonzero(fold != k); gi = pid[I]
        PB[k] = dict(ga.fit(Z[k][I], y[I], gi, CFG), T1=3.0, Tg=3.0)
        PO[k] = dict(ga.fit(Zoof[I], y[I], gi, CFG), T1=3.0, Tg=3.0)
        PV[k] = dict(g2.fit(Zoof[I], y[I], gi, CFG), T1=3.0, Tg=3.0)
        if joint:
            PB14[k] = dict(ga.fit(Z14[k][I], y[I], gi, CFG), T1=3.0, Tg=3.0)
            Xj = np.c_[g2.pre(Zoof[I]), g2.pre(Zoof14[I])]
            PJ[k] = dict(g2.fit(Xj, y[I], gi, dict(CFG, d=256), beta=None), T1=3.0, Tg=3.0)
        log(f'fit fold {k}: base {PB[k]["info"]}, v2 {PV[k]["info"]}')

    def score_set(k, ix, gl):
        o = dict(b=ga.scores(Z[k][ix], gl, PB[k]), o=ga.scores(Z[k][ix], gl, PO[k]), v=g2.scores(Z[k][ix], gl, PV[k]))
        if joint:
            o['b14'] = ga.scores(Z14[k][ix], gl, PB14[k])
            o['j'] = g2.scores(None, gl, PJ[k], U=g2.transform(np.c_[g2.pre(Z[k][ix]), g2.pre(Z14[k][ix])], PJ[k]))
        return o

    def stack(acc):
        C = {kk: np.concatenate(v) for kk, v in acc.items()}; o = dict(y=C['y'], g=C['g'])
        o['base'] = (C['la'] + W8 * C['b']).argmax(1); o['v2'] = (C['la'] + W8 * C['v']).argmax(1); o['oofLW'] = (C['la'] + W8 * C['o']).argmax(1)
        if joint:
            o['base_j'] = (C['la'] + W8 * C['b'] + W14 * C['b14']).argmax(1); o['joint'] = (C['la'] + (W8 + W14) * C['j']).argmax(1)
        return o

    for name in ('F1', 'F2'):
        acc = {kk: [] for kk in ('y', 'la', 'g', 'b', 'o', 'v') + (('b14', 'j') if joint else ())}
        if name == 'F1':
            for k in range(5):
                H = np.flatnonzero(fold == k)
                for r in range(5):
                    rs = np.random.RandomState(200 + r)
                    ix = np.concatenate([rs.choice(H[pid[H] == p], min(3, int((pid[H] == p).sum())), replace=False) for p in np.unique(pid[H])])
                    gl = np.unique(pid[ix], return_inverse=True)[1]; s = score_set(k, ix, gl)
                    acc['y'].append(y[ix]); acc['la'].append(LA[ix]); acc['g'].append(pid[ix] * 10 + r)
                    for kk in s: acc[kk].append(s[kk])
            cmp_ = lambda a, b, g: paired(a, b[0], b[1], g)
        else:
            up = np.unique(pid_s)
            for r in range(20):
                rs = np.random.RandomState(500 + r)
                ix = np.concatenate([rs.choice(np.flatnonzero(pid_s == p), 3, replace=False) for p in up])
                parts = {kk: np.zeros((len(ix), 18)) for kk in ('b', 'o', 'v') + (('b14', 'j') if joint else ())}
                for k in range(5):
                    s_ = np.flatnonzero(fold[ix] == k); gl = np.unique(pid_s[ix][s_], return_inverse=True)[1]; s = score_set(k, ix[s_], gl)
                    for kk in s: parts[kk][s_] = s[kk]
                acc['y'].append(y[ix]); acc['la'].append(LA[ix]); acc['g'].append(pid[ix])   # 프롬프트 군집(반복 함께)
                for kk in parts: acc[kk].append(parts[kk])
            cmp_ = lambda a, b, g: paired2(a, b[0], b[1], g)
        o = stack(acc); R = {}
        R['v2_vs_base'] = cmp_(o['y'], (o['base'], o['v2']), o['g'])
        R['oofLW_vs_base'] = cmp_(o['y'], (o['base'], o['oofLW']), o['g'])
        R['v2_vs_oofLW'] = cmp_(o['y'], (o['oofLW'], o['v2']), o['g'])
        if joint: R['joint_vs_basej'] = cmp_(o['y'], (o['base_j'], o['joint']), o['g'])
        R['pass'] = ok(R['v2_vs_base']); R['pass_joint'] = ok(R['joint_vs_basej']) if joint else None
        res[name] = R; log(name, json.dumps(R, default=float))
    vb = lambda key: 'PASS' if (res['F1'][key] and res['F2'][key]) else ('FAIL' if all(res[f]['v2_vs_base' if key == 'pass' else 'joint_vs_basej']['delta'] <= 0 for f in ('F1', 'F2')) else '묶음')
    res['verdict'] = vb('pass'); res['verdict_joint'] = vb('pass_joint') if joint else '미결(q14 특징 없음)'
    f = lambda s: f"Δ {s['delta']:+.4f} [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] (고침 {s['fix']} / 망침 {s['brk']}, 2 SD {s['two_sd']:.4f})"
    res['line'] = (f"판정 입력 R2-01 gauss v2(q8v5): {res['verdict']} — F1(H16 틀) {f(res['F1']['v2_vs_base'])} · F2(H25 틀) {f(res['F2']['v2_vs_base'])}; "
                   f"참고 OOF LW F1 {res['F1']['oofLW_vs_base']['delta']:+.4f} · F2 {res['F2']['oofLW_vs_base']['delta']:+.4f}; 공동 {res['verdict_joint']}")
    log(res['line'])
    (out / 'r2_01.json').write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    print('== H33 V2 DONE', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
