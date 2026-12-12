"""v21-H32 K4 판정(design.md K4-3, 결과 전 커밋). PC icl_scores.npz → fold 0 무리 안 결정 Δ.

    .venv/bin/python analysis_v21/H32_synthid_icl/judge_k4.py <icl_scores.npz> <out_dir>
    .venv/bin/python analysis_v21/H32_synthid_icl/judge_k4.py --selftest <out_dir>   # 가짜 점수: W 0 → Δ ≡ 0, 정답 점수 → Δ > 0, 무작위 → |Δ| 작음
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
from judge_h20 import load_base, paired  # noqa: E402
from ntl_eval import LABELS  # noqa: E402

W, MAXCH, NSHUF = 0.5, 0.25, 20
FAMS = {f: [i for i, l in enumerate(LABELS) if l.startswith(f)] for f in ('gpt', 'gemini', 'claude')}


def score_mats(S, plan, kind_id, rows_sel):
    """→ {row_i: (cols, s vector)} for rows whose all classes are done for this kind."""
    out = {}
    for i in rows_sel:
        r = plan['rows'][i]; m = (S['kind'] == kind_id) & (S['row'] == i)
        if not m.any(): continue
        d = dict(zip(S['cls'][m], zip(S['s_mean'][m], S['done'][m])))
        if all(c in d and d[c][1] for c in r['classes']):
            out[i] = ([LABELS.index(c) for c in r['classes']], np.array([d[c][0] for c in r['classes']], float))
    return out


def decide(logA, plan, mats, w, perm_seed=None):
    pred = logA.argmax(1).copy(); predA = pred.copy(); info = {}
    rs = np.random.RandomState(perm_seed) if perm_seed is not None else None
    for fam, cols in FAMS.items():
        its = [i for i in mats if plan['rows'][i]['fam'] == fam]
        if not its: info[fam] = dict(read=0); continue
        cen = np.concatenate([mats[i][1] - mats[i][1].mean() for i in its]); sig = cen.std() if cen.std() > 0 else 1.0
        n_routed = sum(1 for r in plan['rows'] if r['fam'] == fam)
        new = {}
        for i in its:
            cc, s = mats[i]; z = (s - s.mean()) / sig
            if rs is not None: z = z[rs.permutation(len(z))]
            idx = plan['rows'][i]['idx']; new[idx] = cc[int(np.argmax(logA[idx, cc] + w * z))]
        ch = sum(1 for k, v in new.items() if v != predA[k]); ok = ch / n_routed <= MAXCH
        if ok:
            for k, v in new.items(): pred[k] = v
        info[fam] = dict(read=len(its), changed=ch, routed=n_routed, applied=bool(ok), sigma=round(float(sig), 4))
    return pred, info


def evaluate(S, plan, out, tag=''):
    tr, logA, y, fold = load_base(); f0 = fold == 0; pid = tr.prompt_id.values; predA = logA.argmax(1)
    low = [i for i, r in enumerate(plan['rows']) if r['low']]; allr = list(range(len(plan['rows'])))
    res = dict(W=W, MAXCH=MAXCH, n_low=len(low))

    def judge(mats, w=W):
        p, info = decide(logA, plan, mats, w); rs = np.random.RandomState(0)
        r = paired(y[f0], predA[f0], p[f0], pid[f0], rs); r['info'] = info
        fams = {}
        for fam, cols in FAMS.items():
            m = np.isin(y, cols) & f0
            fams[fam] = dict(fix=int(((p == y) & (predA != y) & m).sum()), brk=int(((p != y) & (predA == y) & m).sum()))
        r['fam'] = fams
        sh = [paired(y[f0], predA[f0], decide(logA, plan, mats, w, perm_seed=s)[0][f0], pid[f0], np.random.RandomState(0))['delta'] for s in range(NSHUF)]
        r['delta_shuf'] = round(float(np.mean(sh)), 4)
        r['scored_rows'] = len(mats)
        return r

    def verdict(r):
        d = r['delta']; ok = d >= r['two_sd'] and r['ci95'][0] > 0 and r['fix'] > 1.3 * r['brk'] and d - r['delta_shuf'] >= r['two_sd']
        return 'PASS' if ok else ('FAIL' if d <= 0 or (d - r['delta_shuf'] < r['two_sd'] and d < r['two_sd']) else '묶음')

    mA = score_mats(S, plan, 0, low)
    if len(mA) < len(low): res['warn'] = f'주 대상 {len(low)}행 중 {len(mA)}행만 끝남'
    prim = judge(mA); prim['verdict'] = verdict(prim)
    z0 = judge(mA, w=0.0); assert z0['delta'] == 0 and z0['fix'] == 0 and z0['brk'] == 0, 'W 0 자기 대조 실패'
    res['primary_low_armA'] = prim
    mAll = score_mats(S, plan, 0, allr); res['all_routed_armA'] = judge(mAll); res['all_routed_armA']['verdict'] = verdict(res['all_routed_armA'])
    res['all_complete'] = len(mAll) == len(allr)
    basis = 'low'
    if prim['fix'] + prim['brk'] < 6:   # K4-3 미결 규칙: 전체 routed가 주 입력(끝난 행만)
        basis = 'all_routed'; res['note'] = '고침 + 망침 < 6 → 전체 routed 행이 주 입력'
    res['basis'] = basis
    main = prim if basis == 'low' else res['all_routed_armA']
    res['ref_W'] = {str(w): judge(mA, w)['delta'] for w in (0.25, 1.0)}
    mB = score_mats(S, plan, 2, low)
    if mB: rb = judge(mB); rb['verdict'] = verdict(rb); res['low_armB'] = rb
    # head 단독 무리 안 정확도 vs A, U 대비 우도 오름
    acc_h, acc_a, lift = [], [], []
    for i, (cc, s) in mA.items():
        idx = plan['rows'][i]['idx']
        if y[idx] in cc:
            acc_h.append(cc[int(np.argmax(s))] == y[idx]); acc_a.append(cc[int(np.argmax(logA[idx, cc]))] == y[idx])
    mU = {}
    for i in low:
        m = (S['kind'] == 1) & (S['row'] == i) & S['done']
        if m.any(): mU[i] = float(S['s_mean'][m][0])
    for i, (cc, s) in mA.items():
        if i in mU: lift.append(float(s.mean() - mU[i]))
    res['head_alone_acc_low'] = round(float(np.mean(acc_h)), 4) if acc_h else None
    res['A_within_acc_low'] = round(float(np.mean(acc_a)), 4) if acc_a else None
    res['icl_lift_nats_per_tok'] = round(float(np.mean(lift)), 4) if lift else None
    res['pc'] = dict(elapsed_s=float(S['elapsed']), tokens=int(S['tokens']), gpu_s=float(S['gpu_s']),
                     tok_per_s=round(float(S['tokens']) / max(float(S['gpu_s']), 1e-9), 1), final=bool(S['final']), cfg_sha=str(S['cfg_sha']))
    out.mkdir(parents=True, exist_ok=True); (out / f'judge{tag}.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    b = res.get('low_armB', {})
    line = (f"판정 입력: K4 P0 {main['verdict']} (주 입력 {basis}) — fold 0 Δ {main['delta']:+.4f} [{main['ci95'][0]:+.4f}, {main['ci95'][1]:+.4f}] "
            f"(2 SD {main['two_sd']:.4f}, f {main['f']:.4f}), 고침 {main['fix']} / 망침 {main['brk']}, 뒤섞음 Δ {main['delta_shuf']:+.4f}, 채점 행 {main['scored_rows']}; "
            f"저마진 팔 A Δ {prim['delta']:+.4f} · 팔 B Δ {b.get('delta', float('nan')):+.4f}; 전체 routed Δ {res['all_routed_armA']['delta']:+.4f} (끝남 {res['all_complete']}); "
            f"head 단독 {res['head_alone_acc_low']} vs A {res['A_within_acc_low']}; ICL 오름 {res['icl_lift_nats_per_tok']} nat/tok; PC {res['pc']['tok_per_s']} tok/s")
    (out / f'verdict_line{tag}.txt').write_text(line + '\n'); print(json.dumps(res, indent=1, ensure_ascii=False, default=str)); print(line)
    return res


def fake_scores(plan, mode, seed=0):
    tr, logA, y, fold = load_base(); rs = np.random.RandomState(seed)
    K, R, C, SM = [], [], [], []
    low = [i for i, r in enumerate(plan['rows']) if r['low']]
    def add(k, i, c, v): K.append(k); R.append(i); C.append(c); SM.append(v)
    for i in low:
        for c in plan['rows'][i]['classes']: add(0, i, c, -2.0 + rs.randn() * 0.05 + (0.3 if mode == 'oracle' and LABELS.index(c) == y[plan['rows'][i]['idx']] else 0))
    for i in low: add(1, i, '', -2.3)
    for i, r in enumerate(plan['rows']):
        if not r['low']:
            for c in r['classes']: add(0, i, c, -2.0 + rs.randn() * 0.05)
    n = len(K)
    return dict(kind=np.array(K), row=np.array(R), cls=np.array(C), s_mean=np.array(SM), done=np.ones(n, bool), elapsed=0.0, tokens=0, gpu_s=1.0, final=True, cfg_sha='fake')


if __name__ == '__main__':
    plan = json.loads((ROOT / 'out/v21/H32/k4/icl_plan.json').read_text())
    if sys.argv[1] == '--selftest':
        out = Path(sys.argv[2])
        r_or = evaluate(fake_scores(plan, 'oracle'), plan, out, '_selftest_oracle')
        r_rn = evaluate(fake_scores(plan, 'random'), plan, out, '_selftest_random')
        ok = r_or['primary_low_armA']['delta'] > 0 and r_or['primary_low_armA']['fix'] > r_or['primary_low_armA']['brk']
        print('== H32 K4 SELFTEST', 'PASS' if ok else 'FAIL', 'oracle Δ', r_or['primary_low_armA']['delta'], 'random Δ', r_rn['primary_low_armA']['delta'])
    else:
        S = dict(np.load(sys.argv[1], allow_pickle=True)); evaluate(S, plan, Path(sys.argv[2]))
