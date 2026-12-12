"""v21-H16 카드 3 P0 판정(design 5장, 결과 전): gauss 머리를 in-sample 특징(A) 대신 정직 OOF 특징으로 맞추면 오르는가 (CPU).
usage: python gauss_oof.py FEATDIR OUTDIR"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H11_s10pre/src')); sys.path.insert(0, str(ROOT / 'analysis_v21/H9_ideas2'))
import gauss as ga  # noqa: E402  (Av734p20 셀 13 그대로)
from measure_h9 import load_base, paired, wba  # noqa: E402
from ntl_eval import LABELS  # noqa: E402
A_LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash',
            'gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)   # 셀 24 그대로
W_G = 0.073   # A 비례: q8v5 gauss 0.44 / plain 2.0 × (L_A에서 q8v5 몫 1/3)
fd, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
tr, LA, y, fold = load_base(); pid = np.unique(tr.prompt_id.astype(str).values, return_inverse=True)[1]
d = np.load(ROOT / 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz', allow_pickle=True); f2a = d['pair_fold_to_adapter'].astype(int); Lq8 = d['logits']
Z = {k: np.load(fd / f'Z_q8v5_f{f2a[k]}.npy').astype(np.float32) for k in range(5)}
perm = [A_LABELS.index(l) for l in LABELS]
res = dict(gate={}, folds={})
# K0 코드 일치 관문: 내 특징 × heads plain → 저장된 q8v5 B0 OOF 로짓과 argmax 일치(행 = 그 fold 행)
agree = []
for k in range(5):
    h = np.load(fd / f'heads_q8v5_f{f2a[k]}.npz'); H = np.flatnonzero(fold == k)
    p = (Z[k][H] @ h['plain.weight'].T + h['plain.bias'])[:, perm]
    agree.append(float((p.argmax(1) == Lq8[H].argmax(1)).mean()))
res['gate'] = dict(argmax_agree=[round(x, 4) for x in agree], min=round(min(agree), 4), pass_=bool(min(agree) >= 0.97))
print('K0 gate', json.dumps(res['gate']), flush=True)
Zoof = np.zeros_like(Z[0])
for k in range(5): Zoof[fold == k] = Z[k][fold == k]
acc = {k: [] for k in ('y', 'base', 'cand', 'gb', 'gc', 'la', 'g')}
for k in range(5):
    I, H = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    pB = ga.fit(Z[k][I], y[I], pid[I], CFG); pC = ga.fit(Zoof[I], y[I], pid[I], CFG)
    for p_ in (pB, pC): p_['T1'] = p_['Tg'] = 3.0
    res['folds'][k] = dict(info_base=pB['info'], info_cand=pC['info'])
    for r in range(5):
        rs = np.random.RandomState(200 + r)
        ix = np.concatenate([rs.choice(H[pid[H] == p], min(3, int((pid[H] == p).sum())), replace=False) for p in np.unique(pid[H])])
        gl = np.unique(pid[ix], return_inverse=True)[1]
        SB = ga.scores(Z[k][ix], gl, pB); SC = ga.scores(Z[k][ix], gl, pC)
        acc['y'].append(y[ix]); acc['la'].append(LA[ix].argmax(1)); acc['g'].append(pid[ix] * 10 + r)
        acc['gb'].append(SB.argmax(1)); acc['gc'].append(SC.argmax(1))
        acc['base'].append((LA[ix] + W_G * SB).argmax(1)); acc['cand'].append((LA[ix] + W_G * SC).argmax(1))
    print('fold', k, json.dumps(res['folds'][k]), flush=True)
C = {k: np.concatenate(v) for k, v in acc.items()}
res['stack_cand_vs_base'] = paired(C['y'], C['base'], C['cand'], C['g'])
res['gauss_only_cand_vs_base'] = paired(C['y'], C['gb'], C['gc'], C['g'])
res['stack_base_vs_LA'] = paired(C['y'], C['la'], C['base'], C['g'])
s = res['stack_cand_vs_base']
res['verdict'] = 'GATE_FAIL' if not res['gate']['pass_'] else ('PASS' if (s['delta'] >= max(s['two_sd'], 0.003) and s['ci95'][0] > 0) else ('FAIL' if s['delta'] <= 0 else 'BUNDLE'))
(out / 'gauss_oof.json').write_text(json.dumps(res, indent=1, default=float))
print('== H16 card3', res['verdict'], json.dumps({k: res[k] for k in ('stack_cand_vs_base', 'gauss_only_cand_vs_base', 'stack_base_vs_LA')}), flush=True)
