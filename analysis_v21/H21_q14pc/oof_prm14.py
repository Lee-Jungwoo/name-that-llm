"""v21-H21 (PC CPU): q14v5 gauss prm을 정직 OOF 특징으로 맞춤 + S1 PC 대 T4 · S2 K0 (design.md 2장, 결과 전 문턱). H18 oof_prm.py 꼴.
usage: python oof_prm14.py FEATDIR T4DS OUTDIR   (FEATDIR = feats_q14 출력, T4DS = H11 trpre-ds 폴더(prm_q14v5.npz · trpre_manifest.json))"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H11_s10pre/src')); sys.path.insert(0, str(ROOT / 'tools/eval'))
import gauss as ga  # noqa: E402  (Av734p20 셀 13 그대로)
from ntl_eval import LABELS  # noqa: E402  (B0 로짓 순서)
R = 'q14v5'
A_LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash',
            'gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)   # 셀 24 그대로
KEYS = ('mx', 'sx', 'W', 'm', 'lam')
fd, t4, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); tr['text'] = tr.text.fillna('')
y = tr.model.map({l: i for i, l in enumerate(A_LABELS)}).values; Gtr = tr.prompt_id.values   # infer.py 68행 그대로
b0 = np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{R}/{R}_oof_B0.npz', allow_pickle=True)
assert (b0['ids'].astype(str) == tr.id.astype(str).values).all(); fold = b0['fold'].astype(int); f2a = b0['pair_fold_to_adapter'].astype(int); Lb0 = b0['logits']
assert list(b0['labels'].astype(str)) == list(LABELS) if 'labels' in b0.files else True
perm = [A_LABELS.index(l) for l in LABELS]
Zfull = np.load(fd / f'Z_{R}.npy').astype(np.float64); Zoof = np.zeros_like(Zfull); k0 = []
for k in range(5):
    Zk = np.load(fd / f'Z_{R}_f{f2a[k]}.npy'); r = fold == k
    assert np.abs(Zk[r]).sum(1).min() > 0, f'fold {k} 행 채움'; Zoof[r] = Zk[r]
    h = np.load(fd / f'heads_{R}_f{f2a[k]}.npz'); p = (Zk[r] @ h['plain.weight'].T + h['plain.bias'])[:, perm]   # S2 K0 (H16 gauss_oof 꼴)
    k0.append(float((p.argmax(1) == Lb0[r].argmax(1)).mean())); del Zk
t3 = lambda q: dict(q, T1=3.0, Tg=3.0)
lab = np.unique(Gtr, return_inverse=True)[1]
z4 = np.load(t4 / f'prm_{R}.npz'); man = json.load(open(t4 / 'trpre_manifest.json'))['readers'][R]
p4 = {k: z4[k] for k in KEYS}; p4.update(T1=1.0, Tg=1.0, cfg=man['cfg'], info=man['info'])
p_ins = ga.fit(Zfull, y, Gtr, CFG); p_oof = ga.fit(Zoof, y, Gtr, CFG)
s4 = ga.scores(Zfull, lab, t3(p4)); sp = ga.scores(Zfull, lab, t3(p_ins)); so = ga.scores(Zfull, lab, t3(p_oof))
anc = z4['anchor'].astype(np.float64)
r = dict(
    k0_argmax_agree=[round(x, 4) for x in k0], k0_min=round(min(k0), 4),
    anchor_max_abs_diff_pcZ_vs_t4Z=float(np.abs(Zfull[[0, 1]] - anc).max()), anchor_rel_l2=float(np.linalg.norm(Zfull[[0, 1]] - anc) / np.linalg.norm(anc)),
    insample_prm_pc_vs_t4_argmax_agree=float((sp.argmax(1) == s4.argmax(1)).mean()), insample_prm_pc_vs_t4_score_max_abs=float(np.abs(sp - s4).max()),
    prm_pc_vs_t4_max_abs={k: float(np.abs(p_ins[k] - p4[k]).max()) for k in ('mx', 'sx', 'lam')},
    oof_vs_t4_argmax_agree_info=float((so.argmax(1) == s4.argmax(1)).mean()),
    gauss_train_acc=dict(t4=float((s4.argmax(1) == y).mean()), pc_ins=float((sp.argmax(1) == y).mean()), oof=float((so.argmax(1) == y).mean())),
    info_oof=p_oof['info'], info_ins=p_ins['info'])
r['S1'] = 'PASS' if r['insample_prm_pc_vs_t4_argmax_agree'] >= 0.995 else 'FAIL'
r['S2'] = 'PASS' if r['k0_min'] >= 0.97 else 'FAIL'
r['pc_t4_check'] = 'PASS' if r['S1'] == r['S2'] == 'PASS' else 'FAIL'
pth = out / f'prm_{R}_oof.npz'
np.savez(pth, anchor=np.asarray(Zoof[[0, 1]], np.float32), **{k: np.asarray(p_oof[k], np.float64) for k in KEYS})   # infer.py _prm_save 꼴 그대로
r['prm_oof_sha256'] = hashlib.sha256(pth.read_bytes()).hexdigest(); r['prm_oof_bytes'] = pth.stat().st_size
z = np.load(pth); assert set(z.files) == {'anchor', *KEYS}
q = ga.scores(z['anchor'], np.zeros(2, dtype=int), t3({**{k: z[k] for k in KEYS}, 'cfg': p_oof['cfg']}))
assert np.allclose(np.exp(q).sum(1), 1)   # infer.py 479행 assert와 같은 점검
np.savez(out / 'gauss_scores_q14v5.npz', t4_ins=s4.astype(np.float32), pc_ins=sp.astype(np.float32), pc_oof=so.astype(np.float32), y=y, fold=fold)   # 참고(작음)
json.dump(r, open(out / 'oof_prm14.json', 'w'), indent=1, default=float)
print('== H21 PRM', r['pc_t4_check'], json.dumps(r, default=float), flush=True)
