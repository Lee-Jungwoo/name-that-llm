"""v21-H18 (PC CPU): q8v5 gauss prm을 정직 OOF 특징으로 맞춤 + PC fp16 대 T4 점검 (design.md 문턱, 결과 전).
usage: python oof_prm.py FEATDIR T4DS OUTDIR   (FEATDIR = feats_q8 --fold_npz 출력, T4DS = H11 trpre-ds 폴더(prm_q8v5.npz · manifest))"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H11_s10pre/src'))
import gauss as ga  # noqa: E402  (Av734p20 셀 13 그대로)
A_LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash',
            'gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)   # 셀 24 그대로
KEYS = ('mx', 'sx', 'W', 'm', 'lam')
fd, t4, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); tr['text'] = tr.text.fillna('')
y = tr.model.map({l: i for i, l in enumerate(A_LABELS)}).values; Gtr = tr.prompt_id.values   # infer.py 68행 그대로
b0 = np.load(ROOT / 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz', allow_pickle=True)
assert (b0['ids'].astype(str) == tr.id.astype(str).values).all(); fold = b0['fold'].astype(int); f2a = b0['pair_fold_to_adapter'].astype(int)
Zfull = np.load(fd / 'Z_q8v5.npy').astype(np.float64); Zoof = np.zeros_like(Zfull)
for k in range(5):
    Zk = np.load(fd / f'Z_q8v5_f{f2a[k]}.npy').astype(np.float64); r = fold == k
    assert np.abs(Zk[r]).sum(1).min() > 0 and np.abs(Zk[~r]).max() == 0, f'fold {k} 행 채움'; Zoof[r] = Zk[r]
t3 = lambda q: dict(q, T1=3.0, Tg=3.0)
lab = np.unique(Gtr, return_inverse=True)[1]
z4 = np.load(t4 / 'prm_q8v5.npz'); man = json.load(open(t4 / 'trpre_manifest.json'))['readers']['q8v5']
p4 = {k: z4[k] for k in KEYS}; p4.update(T1=1.0, Tg=1.0, cfg=man['cfg'], info=man['info'])
p_ins = ga.fit(Zfull, y, Gtr, CFG); p_oof = ga.fit(Zoof, y, Gtr, CFG)
s4 = ga.scores(Zfull, lab, t3(p4)); sp = ga.scores(Zfull, lab, t3(p_ins)); so = ga.scores(Zfull, lab, t3(p_oof))
anc = z4['anchor'].astype(np.float64)
r = dict(
    anchor_max_abs_diff_pcZ_vs_t4Z=float(np.abs(Zfull[[0, 1]] - anc).max()), anchor_rel_l2=float(np.linalg.norm(Zfull[[0, 1]] - anc) / np.linalg.norm(anc)),
    insample_prm_pc_vs_t4_argmax_agree=float((sp.argmax(1) == s4.argmax(1)).mean()), insample_prm_pc_vs_t4_score_max_abs=float(np.abs(sp - s4).max()),
    prm_pc_vs_t4_max_abs={k: float(np.abs(p_ins[k] - p4[k]).max()) for k in ('mx', 'sx', 'lam')},
    oof_vs_t4_argmax_agree_info=float((so.argmax(1) == s4.argmax(1)).mean()),
    gauss_train_acc=dict(t4=float((s4.argmax(1) == y).mean()), pc_ins=float((sp.argmax(1) == y).mean()), oof=float((so.argmax(1) == y).mean())),
    info_oof=p_oof['info'], info_ins=p_ins['info'])
r['pc_t4_check'] = 'PASS' if r['insample_prm_pc_vs_t4_argmax_agree'] >= 0.995 else 'FAIL'
pth = out / 'prm_q8v5_oof.npz'
np.savez(pth, anchor=np.asarray(Zoof[[0, 1]], np.float32), **{k: np.asarray(p_oof[k], np.float64) for k in KEYS})   # infer.py _prm_save 꼴 그대로
r['prm_oof_sha256'] = hashlib.sha256(pth.read_bytes()).hexdigest(); r['prm_oof_bytes'] = pth.stat().st_size
z = np.load(pth); assert set(z.files) == {'anchor', *KEYS}
q = ga.scores(z['anchor'], np.zeros(2, dtype=int), t3({**{k: z[k] for k in KEYS}, 'cfg': p_oof['cfg']}))
assert np.allclose(np.exp(q).sum(1), 1)   # infer.py 479행 assert와 같은 점검
json.dump(r, open(out / 'oof_prm.json', 'w'), indent=1, default=float)
print('== H18 PRM', r['pc_t4_check'], json.dumps(r, default=float), flush=True)
