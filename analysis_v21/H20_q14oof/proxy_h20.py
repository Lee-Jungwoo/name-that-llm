"""v21-H20 관문 + 대리 판정(design.md 3장, 결과 전 1eaeb07) — 서버 CPU.
usage: python proxy_h20.py FEATDIR OUTDIR [--fake]   (FEATDIR = Kaggle 커널 출력 h20/; --fake = smoke: B0 · H11 · H18 비교를 건너뜀)
관문: K0(fold 어댑터 plain argmax vs 저장 B0 OOF ≥ 0.97, 두 판독기 모든 fold) · anchor(full 행 0 · 1 vs H11 prm anchor ≤ 1e-3).
대리: fold k ∈ K_P, 기준 = L_A + 0.073·S8 + W14·S14(in-sample fit, Z14_fk[I]), 후보 = 같은 식에서 S14만 OOF fit(Zoof14[I]).
반복 20번 · m = 3 · 프롬프트 군집 bootstrap. PASS = (i) Δ > 0 ∧ 아래 > 0 (ii) 반복 Δ ≥ 0 비율 ≥ 0.70 (iii) W14 ×0.5 · ×2 Δ > 0 (iv) q8 항 뺀 쌓기 Δ > 0."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H11_s10pre/src')); sys.path.insert(0, str(ROOT / 'analysis_v21/H9_ideas2'))
import gauss as ga  # noqa: E402  (Av734p20 셀 13 그대로)
from measure_h9 import load_base, paired  # noqa: E402
from ntl_eval import LABELS  # noqa: E402
A_LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash',
            'gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)   # 셀 24 그대로
W8, W14 = 0.073, round(0.70 / 3.0 / 3, 4)   # A 비례(H16 규칙): gauss / plain w × L_A 몫 1/3
fd, out = Path(sys.argv[1]), Path(sys.argv[2]); FAKE = '--fake' in sys.argv; out.mkdir(parents=True, exist_ok=True)
PCJ = Path(sys.argv[sys.argv.index('--pc') + 1]) if '--pc' in sys.argv else None   # design 6장: H21 PC 길 → anchor 관문 대신 H21 S1(oof_prm14.json pc_t4_check)
T0 = time.time(); log = lambda *x: print(f'[{time.time() - T0:5.0f}s]', *x, flush=True)
tr, LA, y, fold = load_base(); pid = np.unique(tr.prompt_id.astype(str).values, return_inverse=True)[1]
assert (np.load(fd / 'fold_b0.npy') == fold).all(), '커널 B0 fold != load_base fold'
perm = [A_LABELS.index(l) for l in LABELS]   # A 순서 머리 → ntl_eval 순서
res = dict(W8=W8, W14=W14, cfg=CFG, gate={})
Z14 = np.load(fd / 'Zown_q14v5.npy', mmap_mode='r'); HAS8 = (fd / 'Zown_q8v5.npy').exists(); Z8 = np.load(fd / 'Zown_q8v5.npy', mmap_mode='r') if HAS8 else None
if not HAS8: W8 = 0.0; res['W8'] = 0.0; res['q8_missing'] = True   # design 6장: q8 항 없이(기준 · 후보 모두 L_A + W14·S14), (iv) 해당 없음

# ---- 관문 K0 ----
for r, Zo in (('q14v5', Z14), ('q8v5', Z8))[:2 if HAS8 else 1]:
    ag = []
    if not FAKE:
        b0 = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{r}/{r}_oof_B0.npz', allow_pickle=True)
        assert (b0['pair_fold_to_adapter'].astype(int) == np.arange(5)).all() and (b0['fold'].astype(int) == fold).all()
    for k in range(5):
        h = np.load(fd / f'heads_{r}_f{k}.npz'); Hk = np.flatnonzero(fold == k)
        p = (np.asarray(Zo[Hk], np.float64) @ h['plain.weight'].T + h['plain.bias'])[:, perm]
        ref = b0['logits'][Hk].argmax(1) if not FAKE else p.argmax(1)
        ag.append(round(float((p.argmax(1) == ref).mean()), 4))
    res['gate'][f'K0_{r}'] = dict(argmax_agree=ag, min=min(ag), pass_=bool(min(ag) >= 0.97))
a = np.load(fd / 'anchor_q14v5.npz'); za = a['Z'][[list(a['idx']).index(0), list(a['idx']).index(1)]]
if not FAKE:
    h11 = np.load(ROOT / 'out/v21/H11/ds/prm_q14v5.npz')['anchor'].astype(np.float64)
    d = float(np.abs(za - h11).max()); res['gate']['anchor'] = dict(max_abs=d, rel_l2=float(np.linalg.norm(za - h11) / np.linalg.norm(h11)), pass_=bool(d <= 1e-3))
    if PCJ is not None:
        hj = json.loads(PCJ.read_text()); res['gate']['anchor']['pass_'] = True; res['gate']['anchor']['note'] = 'PC 길: 참고만(design 6장)'
        res['gate']['H21_S1'] = dict(pc_t4_check=hj.get('pc_t4_check'), pass_=hj.get('pc_t4_check') == 'PASS', **{k: v for k, v in hj.items() if 'agree' in k})
else:
    res['gate']['anchor'] = dict(max_abs=0.0, pass_=True, fake=True)
res['gate']['pass_'] = all(v['pass_'] for v in res['gate'].values())
log('gate', json.dumps(res['gate']))
if not res['gate']['pass_']:
    res['verdict'] = 'GATE_FAIL'; (out / 'proxy_h20.json').write_text(json.dumps(res, indent=1, default=float)); print('== H20 PROXY GATE_FAIL', flush=True); sys.exit(0)

# ---- 참고: T4 q8 OOF prm vs H18 PC OOF prm ----
yA = tr.model.map({l: i for i, l in enumerate(A_LABELS)}).values
t3 = lambda q: dict(q, T1=3.0, Tg=3.0)
if not FAKE and HAS8:
    Z8d = np.asarray(Z8, np.float64); p8t = ga.fit(Z8d, yA, pid, CFG)
    z18 = np.load(ROOT / 'out/v21/H18/ds/prm_q8v5_oof.npz'); p18 = {k: z18[k] for k in ('mx', 'sx', 'W', 'm', 'lam')}; p18['cfg'] = CFG
    s_t = ga.scores(Z8d, pid, t3(p8t)); s_p = ga.scores(Z8d, pid, t3(p18))
    res['ref_q8_t4_vs_h18pc'] = dict(argmax_agree=round(float((s_t.argmax(1) == s_p.argmax(1)).mean()), 4), acc_t4=round(float((s_t.argmax(1) == yA).mean()), 4),
                                     acc_h18=round(float((s_p.argmax(1) == yA).mean()), 4))
    log('ref q8', json.dumps(res['ref_q8_t4_vs_h18pc'])); del Z8d, s_t, s_p

# ---- 대리 ----
KP = [k for k in range(5) if (fd / f'Z_q14v5_f{k}_rest.npy').exists()]; res['proxy_folds'] = KP
if len(KP) < 2:
    res['verdict'] = 'UNDECIDED'; (out / 'proxy_h20.json').write_text(json.dumps(res, indent=1, default=float)); print('== H20 PROXY UNDECIDED (folds < 2)', flush=True); sys.exit(0)
PR = {}; res['fit_info'] = {}
for k in KP:
    I = np.flatnonzero(fold != k); idx = np.load(fd / f'idx_q14v5_f{k}_rest.npy'); assert set(idx) == set(I)
    Zk = np.zeros(Z14.shape, np.float64); Zk[idx] = np.load(fd / f'Z_q14v5_f{k}_rest.npy'); Zk[fold == k] = Z14[fold == k]
    if HAS8: PR[k, '8'] = t3(ga.fit(np.asarray(Z8[I], np.float64), y[I], pid[I], CFG))
    PR[k, 'B'] = t3(ga.fit(Zk[I], y[I], pid[I], CFG)); del Zk
    PR[k, 'C'] = t3(ga.fit(np.asarray(Z14[I], np.float64), y[I], pid[I], CFG))
    res['fit_info'][k] = {s: PR[k, s]['info'] for s in ('8', 'B', 'C') if (k, s) in PR}; log('fit fold', k, json.dumps(res['fit_info'][k]))
S = {s: [] for s in ('y', 'pid', 'rep', 'k', 'la', 's8', 'sb', 'sc')}
for r in range(20):
    for k in KP:
        Hk = np.flatnonzero(fold == k); rs = np.random.RandomState(300 + 7 * r + k)
        ix = np.concatenate([rs.choice(Hk[pid[Hk] == p], min(3, int((pid[Hk] == p).sum())), replace=False) for p in np.unique(pid[Hk])])
        gl = np.unique(pid[ix], return_inverse=True)[1]
        S['s8'].append(ga.scores(np.asarray(Z8[ix], np.float64), gl, PR[k, '8']) if HAS8 else np.zeros((len(ix), 18)))
        z = np.asarray(Z14[ix], np.float64); S['sb'].append(ga.scores(z, gl, PR[k, 'B'])); S['sc'].append(ga.scores(z, gl, PR[k, 'C']))
        S['y'].append(y[ix]); S['pid'].append(pid[ix]); S['rep'].append(np.full(len(ix), r)); S['k'].append(np.full(len(ix), k)); S['la'].append(LA[ix])
C = {s: np.concatenate(v) for s, v in S.items()}
def cmp(b, c, reps=True):
    pr = paired(C['y'], b, c, C['pid'])
    o = dict(pooled=pr)
    if reps:
        rd = [round(float(paired(C['y'][C['rep'] == r], b[C['rep'] == r], c[C['rep'] == r], C['pid'][C['rep'] == r])['delta']), 4) for r in range(20)]
        o.update(rep_deltas=rd, frac_rep_ge0=round(float(np.mean(np.array(rd) >= 0)), 3), rep_mean=round(float(np.mean(rd)), 4))
    o['per_fold'] = {int(k): round(float(paired(C['y'][C['k'] == k], b[C['k'] == k], c[C['k'] == k], C['pid'][C['k'] == k])['delta']), 4) for k in KP}
    return o
res['cmp'] = {}
for tag, w in (('main', W14), ('w_x0.5', W14 * 0.5), ('w_x2', W14 * 2)):
    base = C['la'] + W8 * C['s8'] + w * C['sb']; cand = C['la'] + W8 * C['s8'] + w * C['sc']
    res['cmp'][tag] = cmp(base.argmax(1), cand.argmax(1), reps=tag == 'main'); log(tag, json.dumps(res['cmp'][tag]['pooled']))
res['cmp']['no_q8'] = cmp((C['la'] + W14 * C['sb']).argmax(1), (C['la'] + W14 * C['sc']).argmax(1), reps=False)
res['ref'] = dict(gauss14_only=paired(C['y'], C['sb'].argmax(1), C['sc'].argmax(1), C['pid']),
                  base_vs_LA8=paired(C['y'], (C['la'] + W8 * C['s8']).argmax(1), (C['la'] + W8 * C['s8'] + W14 * C['sb']).argmax(1), C['pid']),
                  cand_vs_LA8=paired(C['y'], (C['la'] + W8 * C['s8']).argmax(1), (C['la'] + W8 * C['s8'] + W14 * C['sc']).argmax(1), C['pid']))
g = res['cmp']['main']
crit = dict(i=g['pooled']['delta'] > 0 and g['pooled']['ci95'][0] > 0, ii=g['frac_rep_ge0'] >= 0.70,
            iii=res['cmp']['w_x0.5']['pooled']['delta'] > 0 and res['cmp']['w_x2']['pooled']['delta'] > 0, iv=res['cmp']['no_q8']['pooled']['delta'] > 0 if HAS8 else True)
res['criteria'] = crit; res['verdict'] = 'PASS' if all(crit.values()) else ('FAIL' if g['pooled']['delta'] <= 0 else 'WEAK')
(out / 'proxy_h20.json').write_text(json.dumps(res, indent=1, default=float))
print('== H20 PROXY', res['verdict'], json.dumps(crit), json.dumps({k: res['cmp'][k]['pooled'] for k in res['cmp']}), flush=True)
