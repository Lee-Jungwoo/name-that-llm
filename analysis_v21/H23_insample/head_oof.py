"""v21-H23 P0 판정(design.md 3장, 결과 전 고정): q8v5 plain 머리(A 무게 2.0, 어댑터와 함께 train in-sample로 학습됨)를
정직 OOF 특징에 다시 맞추면 A 근사 스택이 오르는가. H16 카드 3(gauss_oof.py)과 같은 대리 꼴.
  대리: B0 fold k = 'test', f_k = 'full'.  기준 = f_k 자기 plain 머리(저장된 q8v5 B0 OOF 로짓, A와 같은 꼴)
        후보 = 다항 LR(L2, λ는 안쪽 프롬프트 묶음 3-fold log-loss로 고름)을 OOF 특징 Zoof[I](fold j 행은 f_j 특징)에 맞춰 f_k(H)에 씀
        대조 = 같은 LR 절차를 in-sample 특징 Z_k[I]에 맞춤(OOF 효과와 '다시 맞춤' 효과를 가름, 참고)
  스택 = L_A(q14v5 · q8v5 · ll8v5 B0 OOF 등가중) 안 q8v5 몫만 바꿈.
  끝에 배포용 머리(Zoof 2,699행 전부, λ는 B0 5-fold로 고름)를 heads.pt 행 순서로 저장.
usage: python head_oof.py FEATDIR OUTDIR [--device cuda:0] [--iters 300]"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
ROOT = Path(os.environ.get('NTL_ROOT') or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(ROOT / 'analysis_v21/H9_ideas2'))
from measure_h9 import load_base, paired, wba, lsm  # noqa: E402
from ntl_eval import LABELS  # noqa: E402
A_LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash',
            'gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
LAMS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]   # mean CE + λ/2·||W||² (표준화 특징). sklearn C = 1/(λN) ≈ 1e-4 ~ 0.7
ap = argparse.ArgumentParser(); ap.add_argument('featdir'); ap.add_argument('outdir')
ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu'); ap.add_argument('--iters', type=int, default=300)
a = ap.parse_args(); fd, out = Path(a.featdir), Path(a.outdir); out.mkdir(parents=True, exist_ok=True); dev = torch.device(a.device)
T0 = time.time()
def log(*x): print(f'[{time.time() - T0:6.0f}s]', *x, flush=True)
torch.manual_seed(0)

def fit_lr(X, yy, lam):
    """X (n, D) torch float32 on dev → (W (18, D), b (18,)) on raw features (표준화를 머리에 접어 넣음)."""
    mu = X.mean(0); sd = X.std(0) + 1e-4; Xs = (X - mu) / sd
    W = torch.zeros(18, X.shape[1], device=dev, requires_grad=True); b = torch.zeros(18, device=dev, requires_grad=True)
    yt = torch.as_tensor(yy, device=dev, dtype=torch.long)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=a.iters, history_size=20, line_search_fn='strong_wolfe', tolerance_grad=1e-6, tolerance_change=1e-10)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(Xs @ W.T + b, yt) + 0.5 * lam * (W * W).sum(); loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        Wf = W / sd; bf = b - Wf @ mu
    return Wf.detach(), bf.detach()

def logits(X, Wb): return (X @ Wb[0].T + Wb[1]).double().cpu().numpy()

def pick_lam(X, yy, groups, nfold):
    """안쪽 묶음 CV mean log-loss로 λ 고름(바깥 test 행은 안 씀)."""
    ug = np.unique(groups); rs = np.random.RandomState(7); rs.shuffle(ug); gf = {g: i % nfold for i, g in enumerate(ug)}
    ff = np.array([gf[g] for g in groups]); ll = {}
    for lam in LAMS:
        s = 0.0
        for j in range(nfold):
            tr_, va = np.flatnonzero(ff != j), np.flatnonzero(ff == j)
            Wb = fit_lr(X[tr_], yy[tr_], lam); p = lsm(logits(X[va], Wb)); s += -p[np.arange(len(va)), yy[va]].sum()
        ll[lam] = s / len(yy)
    return min(ll, key=ll.get), {str(k): round(v, 4) for k, v in ll.items()}

tr, LA, y, fold = load_base(); pid = np.unique(tr.prompt_id.astype(str).values, return_inverse=True)[1]
d = np.load(ROOT / 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz', allow_pickle=True)
f2a = d['pair_fold_to_adapter'].astype(int); Lq8 = lsm(d['logits'].astype(np.float64))
perm = [A_LABELS.index(l) for l in LABELS]
Z = {k: torch.as_tensor(np.load(fd / f'Z_q8v5_f{f2a[k]}.npy').astype(np.float32), device=dev) for k in range(5)}
n, D = Z[0].shape; assert n == len(y), (n, len(y))
log('loaded', n, 'rows D', D, 'device', dev)
res = dict(gate={}, folds={}, lams=LAMS, iters=a.iters, device=str(dev), n=int(n), D=int(D))
# K0 코드 일치 관문(H16 그대로): 내 특징 × f_k heads plain → 저장된 q8v5 B0 OOF argmax 일치(그 fold 행)
agree = []
for k in range(5):
    h = np.load(fd / f'heads_q8v5_f{f2a[k]}.npz'); H = np.flatnonzero(fold == k)
    p = (Z[k][H].double().cpu().numpy() @ h['plain.weight'].T.astype(np.float64) + h['plain.bias'])[:, perm]
    agree.append(float((p.argmax(1) == Lq8[H].argmax(1)).mean()))
res['gate'] = dict(argmax_agree=[round(x, 4) for x in agree], min=round(min(agree), 4), pass_=bool(min(agree) >= 0.97))
log('K0 gate', json.dumps(res['gate']))
Zoof = torch.zeros_like(Z[0])
for k in range(5):
    m_ = torch.as_tensor(fold == k, device=dev); Zoof[m_] = Z[k][m_]
Lc, Lt = np.zeros_like(Lq8), np.zeros_like(Lq8)   # 후보(OOF 맞춤) · 대조(in-sample 맞춤) q8v5 로짓
for k in range(5):
    I, H = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    lc, llc = pick_lam(Zoof[I], y[I], pid[I], 3); Wc = fit_lr(Zoof[I], y[I], lc); Lc[H] = lsm(logits(Z[k][H], Wc))
    lt, llt = pick_lam(Z[k][I], y[I], pid[I], 3); Wt = fit_lr(Z[k][I], y[I], lt); Lt[H] = lsm(logits(Z[k][H], Wt))
    res['folds'][k] = dict(lam_cand=lc, lam_ctrl=lt, inner_ll_cand=llc, inner_ll_ctrl=llt,
                           ba_base=round(wba(y[H], Lq8[H].argmax(1)), 4), ba_cand=round(wba(y[H], Lc[H].argmax(1)), 4), ba_ctrl=round(wba(y[H], Lt[H].argmax(1)), 4),
                           train_acc_cand_insample=round(float((logits(Zoof[I], Wc).argmax(1) == y[I]).mean()), 4))
    log('fold', k, json.dumps(res['folds'][k]))
SB, SC, ST = LA, LA + (Lc - Lq8) / 3, LA + (Lt - Lq8) / 3   # L_A 안 q8v5 몫만 바꿈(등가중 1/3 = A 3/2/1에서 q8v5 2/6)
res['stack_cand_vs_base'] = paired(y, SB.argmax(1), SC.argmax(1), pid)
res['head_cand_vs_base'] = paired(y, Lq8.argmax(1), Lc.argmax(1), pid)
res['stack_cand_vs_ctrl'] = paired(y, ST.argmax(1), SC.argmax(1), pid)
res['stack_ctrl_vs_base'] = paired(y, SB.argmax(1), ST.argmax(1), pid)
sm = lambda L_: np.exp(lsm(L_)).max(1)
res['conf_guard'] = dict(stack_maxp_mean_base=round(float(sm(SB).mean()), 4), stack_maxp_mean_cand=round(float(sm(SC).mean()), 4),
                         head_maxp_mean_base=round(float(sm(Lq8).mean()), 4), head_maxp_mean_cand=round(float(sm(Lc).mean()), 4),
                         head_nll_base=round(float(-Lq8[np.arange(n), y].mean()), 4), head_nll_cand=round(float(-Lc[np.arange(n), y].mean()), 4))
s = res['stack_cand_vs_base']
res['verdict'] = 'GATE_FAIL' if not res['gate']['pass_'] else ('PASS' if (s['delta'] >= max(s['two_sd'], 0.003) and s['ci95'][0] > 0) else ('FAIL' if s['delta'] <= 0 else 'BUNDLE'))
np.savez(out / 'q8v5_oofplain_B0.npz', ids=d['ids'], labels=np.array(LABELS), logits=Lc, y=y, fold=fold)   # ntl_eval 꼴(후보 OOF 로짓)
# 배포용 머리: Zoof 2,699행 전부, λ는 B0 5-fold 안쪽 log-loss
lf, llf = pick_lam(Zoof, y, pid, 5); Wd = fit_lr(Zoof, y, lf)
Wn, bn = Wd[0].double().cpu().numpy(), Wd[1].double().cpu().numpy(); Wh, bh = np.zeros_like(Wn), np.zeros_like(bn)
for i, l in enumerate(LABELS): Wh[A_LABELS.index(l)] = Wn[i]; bh[A_LABELS.index(l)] = bn[i]   # heads.pt 행 순서(A_LABELS)
np.savez(out / 'plain_head_oof_q8v5.npz', weight=Wh.astype(np.float32), bias=bh.astype(np.float32), lam=lf, order=np.array(A_LABELS))
res['deploy'] = dict(lam=lf, inner_ll=llf, file='plain_head_oof_q8v5.npz', shape=list(Wh.shape))
(out / 'head_oof.json').write_text(json.dumps(res, indent=1, default=float))
log('== H23 P0', res['verdict'], json.dumps({k: res[k] for k in ('stack_cand_vs_base', 'head_cand_vs_base', 'stack_cand_vs_ctrl', 'conf_guard')}))
