"""v22-H5 P0-2 판정 (design.md 4장, 0670f03 결과 전 문턱).
 ⑤ 한 패스: summary stage_rc 0 · 읽은 행 ≥ 95 % · T_k = stage_s ≤ 2,400 s (FAIL > 3,200 s)
 ⑥ L69 조기 종료: kimi_stage 층 로그 t64 · t72 보간 t69 = t64 + 5/8 (t72 − t64), 단계 밖 시간(KIMI_STAGE_DONE − pass done)을 더함; ≤ 1,800 s (FAIL > 2,400)
 ⑦ 신호(참고): H35 + H58 + 이 판 행(모두 pooled L69), B0 fold
    (a) 정직 L69 probe(fold 안 표준화 → PCA 32 → LR C 0.1, judge_h35.honest_probe) kimi 대 나머지 AUC ≥ 0.90 → 신호 PASS (< 0.80 FAIL)
    (b) F1 4열 교차 맞춤 AUC 대 F1 + (a) 점수 AUC, 행 bootstrap 2,000회 95 % 아래 끝 > 0 → 'L69가 우도 위에 더함'
    공개 kprobe AUC는 적기만(in-sample).

    .venv/bin/python analysis_v22/H5_engine/judge_h5k.py <h5k kernel out dir> [--json out.json]
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H35_kimi'))
import judge_h35 as J35  # noqa: E402
from judge_h35 import J, LABELS, KIM  # noqa: E402

DIRS_OLD = [ROOT / 'out/v21/H35/kernel_out_p0/h35', ROOT / 'out/v21/H58/kernel_out_kimi2/h58']
T5_PASS, T5_FAIL, T6_PASS, T6_FAIL, A_PASS, A_FAIL = 2400.0, 3200.0, 1800.0, 2400.0, 0.90, 0.80
POS_PER_TEST_ROW = 184_000 / 1350


def layer_times(log):
    t = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r'layer\s+(\d+) \w+ .*?\s{2}t (\d+)s', log)}
    pd_ = re.search(r'pass 0 \(full\) done in (\d+) s', log); dn = re.search(r'KIMI_STAGE_DONE \d+/\d+ rows in (\d+) s', log)
    return t, (float(pd_.group(1)) if pd_ else None), (float(dn.group(1)) if dn else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('kd'); ap.add_argument('--json', default=''); a = ap.parse_args()
    kd = Path(a.kd); S = json.loads((kd / 'summary.json').read_text()); log = (kd / 'kimi_stage.log').read_text()
    res = dict(summary={k: v for k, v in S.items() if k != 'pooled'})
    # ⑤
    T_k = S.get('stage_s'); rows_ok = S.get('n_out', 0) >= 0.95 * S.get('n_keep', 1)
    c5 = 'PASS' if (S.get('stage_rc') == 0 and rows_ok and T_k <= T5_PASS) else ('FAIL' if (S.get('stage_rc') != 0 or not rows_ok or T_k > T5_FAIL) else 'mid')
    eq = S['tokens'] / POS_PER_TEST_ROW
    res.update(c5=c5, T_k=T_k, rows=S.get('n_out'), tokens=S.get('tokens'), test_row_equiv=round(eq), s_per_test_row=round(T_k / eq, 3))
    print(f"⑤ one pass rc {S.get('stage_rc')} rows {S.get('n_out')}/{S.get('n_keep')} tokens {S['tokens']} (≈ {eq:.0f} test rows) "
          f"T_k {T_k} s ({T_k / eq:.2f} s/test row) -> {c5}")
    # ⑥
    t, t_pass, t_done = layer_times(log)
    t69 = t[64] + 5 / 8 * (t[72] - t[64]); outside = (t_done - t_pass) if (t_done and t_pass) else 0.0
    T69 = t69 + outside
    c6 = 'PASS' if T69 <= T6_PASS else ('FAIL' if T69 > T6_FAIL else 'mid')
    res.update(c6=c6, t64=t[64], t72=t[72], t69_loop=round(t69, 1), outside_pass_s=outside, T69=round(T69, 1),
               layer_t={k: t[k] for k in sorted(t)}, pass_s=t_pass, stage_done_s=t_done)
    print(f'⑥ layer loop t64 {t[64]} t72 {t[72]} -> t69 {t69:.0f} s + outside pass {outside:.0f} s = {T69:.0f} s (±30) -> {c6}')
    # ⑦
    tr, _, y, fold = J.load_base(); ids = tr.id.astype(str).tolist()
    K = np.full((len(ids), 8), np.nan); Pz = None
    for d in DIRS_OLD + [kd]:
        k_, p_ = J35.read_kernel(d, ids); m = np.isfinite(k_).all(1)
        K[m] = k_[m]
        if Pz is None:
            Pz = np.full((len(ids), p_.shape[1]), np.nan)
        mp = np.isfinite(p_).all(1); Pz[mp] = p_[mp]
    rows = np.isfinite(K).all(1) & np.isfinite(Pz).all(1)
    G = J35.glm_ref(tr); F1 = np.c_[K[:, 0], K[:, 1], G[:, 0], G[:, 1]]
    hp = J35.honest_probe(Pz, y, fold, rows)
    s_probe = np.array([hp[fold[i]][i] for i in range(len(y))])
    yk = (y == KIM).astype(int)
    auc_p = roc_auc_score(yk[rows], s_probe[rows])
    auc_f1, s_f1 = J35.auc_cf(F1, y, fold, rows)
    s_c = np.full(len(y), np.nan)
    for j in range(5):
        fit = rows & (fold != j); app = rows & (fold == j); X = np.c_[F1, hp[j]]
        sc = StandardScaler().fit(X[fit]); lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[fit]), yk[fit])
        s_c[app] = lr.decision_function(sc.transform(X[app]))
    auc_c = roc_auc_score(yk[rows], s_c[rows])
    rs = np.random.RandomState(0); idx = np.flatnonzero(rows); d = []
    for _ in range(2000):
        b = rs.choice(idx, len(idx))
        if yk[b].min() == yk[b].max():
            continue
        d.append(roc_auc_score(yk[b], s_c[b]) - roc_auc_score(yk[b], s_f1[b]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    P = np.load(J35.PROBE); X = ((Pz[rows] - P['mu']) / P['sd'] - P['pmean']) @ P['comps'].T
    lg = X @ P['coef'].T + P['icpt']; lsm = lg - lg.max(1, keepdims=True); lsm = lsm - np.log(np.exp(lsm).sum(1, keepdims=True))
    kpub = lsm[:, J35.SID_LABELS.index('kimi-k3')] - np.log(np.exp(np.delete(lsm, J35.SID_LABELS.index('kimi-k3'), 1)).sum(1))
    auc_pub = roc_auc_score(yk[rows], kpub)
    c7a = 'PASS' if auc_p >= A_PASS else ('FAIL' if auc_p < A_FAIL else 'mid')
    res.update(c7a=c7a, n_rows_signal=int(rows.sum()), n_kimi=int(yk[rows].sum()), auc_probe_honest=round(auc_p, 4), auc_F1=round(auc_f1, 4),
               auc_F1_probe=round(auc_c, 4), dauc=round(auc_c - auc_f1, 4), dauc_ci95=[round(lo, 4), round(hi, 4)],
               c7b=bool(lo > 0), auc_public_kprobe_insample=round(auc_pub, 4))
    print(f'⑦ rows {rows.sum()} (kimi {yk[rows].sum()}): (a) honest L69 probe AUC {auc_p:.4f} -> {c7a} | (b) F1 {auc_f1:.4f} -> F1+probe {auc_c:.4f} '
          f'ΔAUC {auc_c - auc_f1:+.4f} [{lo:+.4f}, {hi:+.4f}] -> {"adds" if lo > 0 else "no clear add"} | public kprobe (in-sample) {auc_pub:.4f}')
    res['verdict'] = 'PASS' if (c5 == 'PASS' and c6 == 'PASS') else ('FAIL' if 'FAIL' in (c5, c6) else 'mid')
    line = (f"판정 입력(P0-2): ⑤ T_k {T_k} s · {S.get('n_out')}행 · {S['tokens']} 토큰(≈ {eq:.0f} test 행, {T_k / eq:.2f} s/행) {c5} | "
            f"⑥ L69 조기 종료 {T69:.0f} s(±30) {c6} | ⑦ {rows.sum()}행 정직 L69 AUC {auc_p:.4f} {c7a} · F1 {auc_f1:.4f} → +L69 {auc_c:.4f} "
            f"Δ {auc_c - auc_f1:+.4f} [{lo:+.4f}, {hi:+.4f}] · 공개 kprobe(in-sample) {auc_pub:.4f} | P0-2 {res['verdict']}")
    res['line'] = line; print(line)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    main()
