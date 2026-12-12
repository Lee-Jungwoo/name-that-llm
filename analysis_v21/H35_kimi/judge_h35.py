"""v21-H35 P0 판정 (design.md 4장, 결과 전 커밋). 커널 출력(out.tsv · pooled.npz · summary.json) → 판정 입력 줄.

    .venv/bin/python analysis_v21/H35_kimi/judge_h35.py <kernel_out_dir/h35> <out_dir>
    .venv/bin/python analysis_v21/H35_kimi/judge_h35.py --selftest <out_dir>

A_w = log-softmax(3·q14v5 + 2·q8v5 + 1·ll8v5)(v20-H7 B0 정직 OOF, 18-way BA 0.6428). 후보 = A_w top-3에 kimi-k3(547행).
특징(행마다, ll_member_k3.stat_vals 식): Kimi INT3 user-prefix 우도 k_mean · k_tail(t ≥ 16) [+ 모멘트], GLM-5.3 int4 기준
g_mean = pb_train_int4_d9 glm53:lp_mean, g_tail = 같은 표의 n_tok · lp_mean · lp_head32로 낸 32토큰 뒤 평균(공개 표에 t ≥ 16 열이 없음).
주 팔 F1 = [k_mean, k_tail, g_mean, g_tail](siddhant d9i 융합과 같은 4열).
 (1) kimi AUC = 후보 행에서 F1 표준화 → 로지스틱(C 1.0, kimi 대 나머지)을 B0 fold 교차 맞춤한 점수의 AUC.
 (2) nested 18-way Δ = fold j 후보 행에 A_w + (X·w) e_kimi, w는 fold ≠ j 후보 행에서 평균 CE + lam‖w‖²(lam 0.003, L-BFGS) 최소화.
     2,699행 BA(ntl_eval wba) − A_w BA, J.paired로 95% 구간 · 고침 · 망침 · f · 2SD.
PASS = AUC ≥ 0.90 ∧ Δ ≥ +0.005. FAIL = Δ ≤ 0 ∨ AUC < 0.80. 그 사이 = 묶음.
장부 관문(따로): 실측 kimi_stage 시간 ≤ 2,400 s ∧ 읽은 행 ≥ 95 %. 신호 PASS여도 장부 FAIL이면 빌드 설계 안 함.
참고 팔(판정 밖): F2 = F1 + 모멘트 5열, K = Kimi만 2열, PH = F1 + 정직 L69 probe 점수(fold 안 PCA 32 + LR),
PP = 공개 kprobe(w 0.1, 후보 행; 공개 probe는 train 전체로 맞춘 것이라 in-sample 낙관).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H12_gptclm'))
import judge_h12 as H  # noqa: E402
from judge_h12 import J, LABELS, wba  # noqa: E402

KIM = LABELS.index('kimi-k3')
LAM, TAIL_FROM, C_AUC = 0.003, 16, 1.0
AUC_PASS, D_PASS, AUC_FAIL = 0.90, 0.005, 0.80
T_PASS_S, ROWS_PASS = 2400.0, 0.95
SIDD = ROOT / 'out/v21/H35/ext/sidd_code'
PROBE = ROOT / 'out/v21/H35/ext/sidd_w/kprobe_d9_69_c01.npz'
SID_LABELS = sorted(LABELS)   # siddhant: alphabetical everywhere (README)


def stat_vals(lp, el, var, k0=TAIL_FROM):
    """ll_member_k3.stat_vals 그대로(lp = log p, el = 모델 아래 기대 log p, var = log p 분산)."""
    x = np.asarray(lp, float) if len(lp) else np.zeros(1)
    tail = lambda v: v[k0:].mean() if len(v) > k0 else v.mean()
    d = {'mean': x.mean(), 'tail_mean': tail(x), 'p10': np.percentile(x, 10)}
    if len(el) == len(lp) > 0:
        m, v = np.asarray(el, float), np.asarray(var, float); z = x - m
        d.update(dz_mean=z.mean(), dz_tail_mean=tail(z), dz_p10=np.percentile(z, 10), fdg=z.sum() / np.sqrt(max(v.sum(), 1e-9)), ent_mean=m.mean())
    return d


def read_kernel(kd, ids):
    feats = {}
    for line in open(kd / 'out.tsv'):
        try:
            i, a, b, c = line.rstrip('\n').split('\t')
            lp, el, var = ([float(z) for z in s.split()] for s in (a, b, c))
            assert len(lp) == len(el) == len(var) > 0
        except Exception:
            continue
        feats[i] = stat_vals(lp, el, var)
    Z = np.load(kd / 'pooled.npz'); prow = [str(r) for r in Z['rows']]; P69 = Z['pool_69'].astype(np.float64)
    pos = {r: j for j, r in enumerate(prow)}
    n = len(ids); K = np.full((n, 8), np.nan); Pz = np.full((n, P69.shape[1]), np.nan)
    keys = ['mean', 'tail_mean', 'p10', 'dz_mean', 'dz_tail_mean', 'dz_p10', 'fdg', 'ent_mean']
    for j, i in enumerate(ids):
        if i in feats: K[j] = [feats[i][k] for k in keys]
        if i in pos: Pz[j] = P69[pos[i]]
    return K, Pz


def glm_ref(tr):
    P = pd.read_parquet(SIDD / 'pb_train_int4_d9.parquet').set_index('id').loc[tr.id.values]
    n, m, h = (P[c].to_numpy(float) for c in ('glm53:n_tok', 'glm53:lp_mean', 'glm53:lp_head32'))
    tail = np.where(n > 32, (n * m - np.minimum(n, 32) * h) / np.maximum(n - 32, 1), m)
    return np.c_[m, tail, P['glm53:z_mean'].to_numpy(float), P['glm53:ent_mean'].to_numpy(float)]


def fit_offset(A, X, y, lam=LAM):
    """min_w mean CE(softmax(A + (X w) e_kimi), y) + lam ‖w‖² (siddhant 융합 꼴, 절편 없음)."""
    Yk = (y == KIM).astype(float)

    def f(w):
        s = X @ w; L = A.copy(); L[:, KIM] += s
        mx = L.max(1, keepdims=True); lse = mx[:, 0] + np.log(np.exp(L - mx).sum(1))
        p_k = np.exp(L[:, KIM] - lse)
        ce = (lse - L[np.arange(len(y)), y]).mean() + lam * (w @ w)
        g = X.T @ (p_k - Yk) / len(y) + 2 * lam * w
        return ce, g
    r = minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B')
    return r.x


def nested(A, X, y, fold, cand, extra=None):
    """fold j 후보 행: 다른 fold 후보 행으로 맞춘 w(표준화도 그 행으로). extra(n,) 열은 fold 안에서 이미 정직하게 만든 점수."""
    pred = A.argmax(1).copy(); s_all = np.full(len(y), np.nan); ws = []
    for j in range(5):
        fit = cand & (fold != j); app = cand & (fold == j)
        Xf = X if extra is None else np.c_[X, extra[j]]
        sc = StandardScaler().fit(Xf[fit]); w = fit_offset(A[fit], sc.transform(Xf[fit]), y[fit]); ws.append(np.round(w, 4).tolist())
        if app.any():
            s = sc.transform(Xf[app]) @ w; L = A[app].copy(); L[:, KIM] += s
            pred[app] = L.argmax(1); s_all[app] = s
    return pred, s_all, ws


def auc_cf(X, y, fold, rows, C=C_AUC):
    sc = np.full(len(y), np.nan)
    for j in range(5):
        fit = rows & (fold != j); app = rows & (fold == j)
        if not app.any(): continue
        m = StandardScaler().fit(X[fit]); lr = LogisticRegression(C=C, max_iter=2000).fit(m.transform(X[fit]), (y[fit] == KIM).astype(int))
        sc[app] = lr.decision_function(m.transform(X[app]))
    r = rows & np.isfinite(sc)
    return float(roc_auc_score((y[r] == KIM).astype(int), sc[r])), sc


def honest_probe(Pz, y, fold, cand):
    """fold j용 점수: fold ≠ j 후보 행에서 표준화 → PCA 32 → LR(C 0.1, kimi 대 나머지), fold j를 포함한 모든 행에 적용."""
    out = {}
    for j in range(5):
        fit = cand & (fold != j) & np.isfinite(Pz).all(1)
        m = StandardScaler().fit(Pz[fit]); pc = PCA(32, random_state=0).fit(m.transform(Pz[fit]))
        lr = LogisticRegression(C=0.1, max_iter=3000).fit(pc.transform(m.transform(Pz[fit])), (y[fit] == KIM).astype(int))
        s = np.zeros(len(y)); ok = np.isfinite(Pz).all(1)
        s[ok] = lr.decision_function(pc.transform(m.transform(Pz[ok]))); out[j] = s
    return out


def public_probe(A, Pz, cand, w=0.1):
    P = np.load(PROBE); ok = cand & np.isfinite(Pz).all(1)
    X = ((Pz[ok] - P['mu']) / P['sd'] - P['pmean']) @ P['comps'].T
    lg = X @ P['coef'].T + P['icpt']; lp = lg - lg.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    perm = [SID_LABELS.index(l) for l in LABELS]      # siddhant 알파벳 순 → 우리 LABELS 순(메모 label-order-a-vs-ntl-eval)
    L = A.copy(); L[ok] = L[ok] + w * lp[:, perm]
    return L.argmax(1)


def run(kd, out, K=None, Pz=None, summ=None):
    tr, _, y, fold = J.load_base(); A = H.a_w(tr); pid = tr.prompt_id.values; rs = np.random.RandomState(0)
    ids = json.load(open(Path(__file__).resolve().parent / 'ids.json'))['ids']
    pos = {str(i): j for j, i in enumerate(tr.id.astype(str))}
    if K is None:
        K0, P0 = read_kernel(kd, ids); summ = json.load(open(kd / 'summary.json'))
    else:
        K0, P0 = K, Pz
    n = len(y); Kf = np.full((n, 8), np.nan); Pf = np.full((n, P0.shape[1]), np.nan)
    for j, i in enumerate(ids):
        Kf[pos[i]] = K0[j]; Pf[pos[i]] = P0[j]
    G = glm_ref(tr)
    cand_all = (np.argsort(-A, 1)[:, :3] == KIM).any(1)
    read = np.isfinite(Kf).all(1)
    cand = cand_all & read                         # 못 읽은 후보 행은 A_w 그대로(덮개 손실로 셈)
    pA = A.argmax(1)
    F1 = np.c_[Kf[:, 0], Kf[:, 1], G[:, 0], G[:, 1]]
    F2 = np.c_[F1, Kf[:, 3], Kf[:, 6], Kf[:, 7], G[:, 2], G[:, 3]]
    Kon = Kf[:, :2]
    res = dict(ba_Aw=round(wba(y, pA), 4), n_cand=int(cand_all.sum()), n_cand_read=int(cand.sum()), n_read=int(read.sum()),
               kimi_recall_Aw=round(float(((pA == KIM) & (y == KIM)).sum() / (y == KIM).sum()), 4))
    arms = {}
    for name, X in (('F1', F1), ('F2', F2), ('K', Kon)):
        auc, _ = auc_cf(X, y, fold, cand)
        pred, s, ws = nested(A, X, y, fold, cand)
        st = J.paired(y, pA, pred, pid, rs)
        st.update(auc_cand=round(auc, 4), auc_offset=round(float(roc_auc_score((y[cand] == KIM).astype(int), s[cand])), 4),
                  kimi_recall=round(float(((pred == KIM) & (y == KIM)).sum() / (y == KIM).sum()), 4), changed=int((pred != pA).sum()), w=ws)
        arms[name] = st
    try:
        hp = honest_probe(Pf, y, fold, cand)
        pred, s, ws = nested(A, F1, y, fold, cand, extra=hp)
        st = J.paired(y, pA, pred, pid, rs); st.update(changed=int((pred != pA).sum()), w=ws); arms['PH'] = st
        hp_auc = np.full(n, np.nan)
        for j in range(5): hp_auc[cand & (fold == j)] = hp[j][cand & (fold == j)]
        arms['PH']['auc_probe_only'] = round(float(roc_auc_score((y[cand] == KIM).astype(int), hp_auc[cand])), 4)
        pred = public_probe(A, Pf, cand); st = J.paired(y, pA, pred, pid, rs); st.update(changed=int((pred != pA).sum()), note='in-sample 낙관'); arms['PP'] = st
    except Exception as e:
        arms['probe_error'] = repr(e)[:300]
    res['arms'] = arms
    m = arms['F1']
    sig = 'PASS' if (m['auc_cand'] >= AUC_PASS and m['delta'] >= D_PASS) else ('FAIL' if (m['delta'] <= 0 or m['auc_cand'] < AUC_FAIL) else '묶음')
    t_s = None
    if summ:
        t_s = summ.get('stage_s'); res['kernel'] = summ
    rows_ok = res['n_read'] >= ROWS_PASS * len(ids)
    led = 'PASS' if (t_s is not None and t_s <= T_PASS_S and rows_ok) else 'FAIL'
    res.update(signal=sig, ledger_gate=led, stage_s=t_s)
    out.mkdir(parents=True, exist_ok=True); (out / 'judge.json').write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    line = (f"== 판정 입력 (v21-H35 P0 Kimi INT3 + GLM int4 기준 offset 융합, A_w 위): F1 kimi AUC {m['auc_cand']:.4f} (문턱 0.90), "
            f"nested 18-way Δ {m['delta']:+.4f} [{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}] (2 SD {m['two_sd']:.4f}, f {m['f']:.4f}), 고침 {m['fix']} / 망침 {m['brk']}, "
            f"kimi 재현율 {res['kimi_recall_Aw']:.3f} → {m['kimi_recall']:.3f} | 신호 {sig} | 장부 관문 {led} (kimi_stage {t_s} s, 읽은 행 {res['n_read']}/{len(ids)}) ==")
    print(json.dumps(res, indent=1, default=str, ensure_ascii=False)); print(line); (out / 'verdict_line.txt').write_text(line + '\n')
    return res


if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        out = Path(sys.argv[2]); tr, _, y, fold = J.load_base(); rs = np.random.RandomState(1)
        ids = json.load(open(Path(__file__).resolve().parent / 'ids.json'))['ids']
        pos = {str(i): j for j, i in enumerate(tr.id.astype(str))}; yi = y[[pos[i] for i in ids]]
        G = glm_ref(tr)[[pos[i] for i in ids]]
        base = rs.randn(len(ids), 8) * 0.4 - 2.0; Pz = rs.randn(len(ids), 64)
        summ = dict(stage_s=1900.0)
        r1 = run(None, out / 'random', base, Pz, summ)
        assert abs(r1['arms']['F1']['delta']) < 0.01, '무작위인데 |Δ| ≥ 0.01'
        leak = base.copy(); leak[:, 0] = np.where(yi == KIM, G[:, 0] + 0.6, G[:, 0] - 0.1) + 0.05 * rs.randn(len(ids)); leak[:, 1] = leak[:, 0]
        r2 = run(None, out / 'leak', leak, Pz, summ)
        assert r2['arms']['F1']['delta'] > 0.005 and r2['arms']['F1']['auc_cand'] > 0.9, '누설 특징인데 PASS 안 됨'
        miss = base.copy(); miss[100:] = np.nan
        r3 = run(None, out / 'missing', miss, Pz, dict(stage_s=1900.0))
        assert r3['ledger_gate'] == 'FAIL', '행이 빠졌는데 장부 관문 PASS'
        print(f"SELFTEST PASS: 무작위 Δ {r1['arms']['F1']['delta']:+.4f} AUC {r1['arms']['F1']['auc_cand']:.3f} ({r1['signal']}), "
              f"누설 Δ {r2['arms']['F1']['delta']:+.4f} AUC {r2['arms']['F1']['auc_cand']:.3f} ({r2['signal']}), 빠진 행 → 장부 {r3['ledger_gate']}")
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]))
