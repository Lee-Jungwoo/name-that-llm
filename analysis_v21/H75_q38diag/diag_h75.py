"""v21-H75 (design 0cc27d8): H37 Av734q38 LB 0.734 — 1) 셀 29 시간 가드 장부, 2) B0 대리(q38r 덮개 f × V1 덮개) · Bn→Cq 참고,
3) 고친 판 후보 순(q38r 몫 + V1 덮개 손실). 판정 규칙은 design 2.2.
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H75_q38diag/diag_h75.py > analysis_v21/H75_q38diag/logs/diag_h75.log
"""
import json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H36_glmint4'))
import p0_int4 as H36  # noqa: E402
from p0_int4 import load_base, LABELS, wba  # noqa: E402
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import cq_base  # noqa: E402

# 셀 29 상수(kernel_Av734q38, sha d0724c3e7d34)
SHARE, W_A, CPROXY = 0.25, 1.2, 0.4119
CMAX = max(1.5 * CPROXY, CPROXY + 0.05)
S_ROW_BUILD, LOAD_BUILD = 0.9274, 300.0
V1_END, W20 = 8.8, 1.825
STOP = V1_END - W20                      # 6.975 h
S10_NOM, TRPRE_SAVE = 6.7, 0.167         # v1_stage 설명 글 nominal · H11 K2 실측
K_LB = 0.980                              # H73 B0 눈금
OUT = {}


def v1_plan_cover(start_h):
    """H49 식: V1 계획 덮개 = 0.20 + (W − 1.825)·0.047/0.275, W = 8.8 − V1 시작."""
    return 0.20 + (V1_END - start_h - W20) * 0.047 / 0.275


def ledger():
    print('== 1. 셀 29 시간 가드 장부 (추정)', flush=True)
    res = dict(stop_h=STOP, rows={})
    for N in (3900, 4053, 4200):
        n_sel = math.ceil(SHARE * N); est = 1.1 * (LOAD_BUILD + n_sel * S_ROW_BUILD) / 3600
        res['rows'][N] = dict(n_sel=n_sel, est_h=round(est, 4), max_elapsed_h=round(STOP - est, 4))
        print(f'N {N}: n_sel {n_sel}, est {est:.4f} h -> runs iff S10 end <= {STOP - est:.4f} h', flush=True)
    thr = STOP - res['rows'][4053]['est_h']
    print(f'\nS10 end vs guard (N 4,053, threshold {thr:.4f} h): s = S10 speed factor vs nominal 6.7 h', flush=True)
    tab = []
    for s in (0.97, 0.98, 0.99, 1.00, 1.005, 1.01, 1.02, 1.04, 1.06, 1.08, 1.10):
        e_tp = S10_NOM * s - TRPRE_SAVE * s; e_no = S10_NOM * s
        tab.append(dict(s=s, end_trpre=round(e_tp, 3), runs_trpre=e_tp <= thr, end_live=round(e_no, 3), runs_live=e_no <= thr))
        print(f's {s:5.3f}: TRPRE end {e_tp:.3f} h -> {"RUNS" if e_tp <= thr else "SKIP"} | live gauss end {e_no:.3f} h -> {"RUNS" if e_no <= thr else "SKIP"}', flush=True)
    s_star = thr / (S10_NOM - TRPRE_SAVE)
    print(f'guard passes only if S10 (with TRPRE) <= {s_star:.4f} x nominal (slack {(s_star - 1) * 100:.2f} %, {(thr - (S10_NOM - TRPRE_SAVE)) * 60:.1f} min)', flush=True)
    res.update(table=tab, s_star=round(s_star, 4), slack_min=round((thr - (S10_NOM - TRPRE_SAVE)) * 60, 1))
    print('\nif it ran (N 4,053, n_sel 1,014; V1 start = S10 end + load + rows x s/row, capped at the reader deadline 6.975 h - 120 s):', flush=True)
    ran = []
    for e in (6.45, 6.533, 6.596):
        for name, srow, load in (('build 0.9274/300', 0.9274, 300), ('t44 T4 0.8712/300', 0.8712, 300), ('t44 0.8712/600', 0.8712, 600)):
            dead = STOP - 120 / 3600
            t_end = min(e + (load + 1014 * srow) / 3600, dead); rows = int(max(0, min(1014, ((t_end - e) * 3600 - load) / srow)))
            cov = v1_plan_cover(t_end); cov_no = v1_plan_cover(e)
            ran.append(dict(s10_end=e, case=name, v1_start=round(t_end, 3), q38r_rows=rows, v1_plan_cover=round(cov, 4), v1_plan_cover_noq=round(cov_no, 4)))
            print(f'S10 end {e:.3f} | {name:18s}: V1 start {t_end:.3f} h, q38r rows {rows}/1014, V1 plan cover {cov:.4f} (no q38r {cov_no:.4f})', flush=True)
    res['if_ran'] = ran
    OUT['ledger'] = res


def scen_q38r(base, Q, sel_order, f, w=W_A):
    """셀 29 그대로: sel_order = 짧은 글 먼저 정렬된 고른 행. 앞 f 몫만 scored. R54 한 번."""
    n_use = int(round(f * len(sel_order))); use = sel_order[:n_use]
    if n_use == 0:
        return base.copy(), dict(w=w, c=0.0, rows=0)
    old = base.argmax(1)

    def mix(ww):
        z = base.copy(); z[use] = z[use] + ww * Q[use]; return z
    z = mix(w); c = float((z[use].argmax(1) != old[use]).mean())
    if c > CMAX:
        w = w / 2; z = mix(w); c = float((z[use].argmax(1) != old[use]).mean())
    return z, dict(w=w, c=round(c, 4), rows=n_use)


def p_same_bin(d, ci):
    """design 2.2: E[max(0, 1 − |kΔ|/0.001)], Δ ~ N(d, sd), sd = 구간 폭/3.92."""
    sd = max((ci[1] - ci[0]) / 3.92, 1e-6); x = np.random.RandomState(7).normal(d, sd, 200000) * K_LB
    return float(np.clip(1 - np.abs(x) / 0.001, 0, 1).mean())


def proxy():
    print('\n== 2. B0 대리 (A 근사 OOF + A V1 갱신, H73 꼴)', flush=True)
    tr, logA, y, fold = load_base(); ids = tr.id.astype(str).values; n = len(y)
    L = np.load(ROOT / 'out/v21/H36/p0_ll18.npz', allow_pickle=True)
    assert [str(x) for x in L['labels']] == list(LABELS) and (L['ids'].astype(str) == ids).all()
    z = np.load(ROOT / 'out/v21/H34/dl/code/oof__q38r4__oof.npz', allow_pickle=False); lab = [str(x) for x in z['labels']]
    pos = {s: i for i, s in enumerate(z['ids'].astype(str))}; ix = np.array([pos[s] for s in ids])
    cq = cq_base.load(); J = cq['J']
    Q = J.lsm(z['lp'][ix][:, [lab.index(l) for l in LABELS]].astype(np.float64))
    pid = tr.prompt_id.values; rs = np.random.RandomState(0)
    ln = tr.text.fillna('').str.len().values
    g53, gf = LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')

    def v1(base, cover):
        order = np.argsort(-np.exp(base[:, [g53, gf]]).sum(1), kind='stable')   # V1 고르기 = S10(q38r 뒤) GLM 질량 순
        return H36.v1_update(base, L['iq3_A'], order, cover)[0]

    srt = np.sort(logA, 1); mg = srt[:, -1] - srt[:, -2]
    sel = np.argsort(mg, kind='stable')[:int(math.ceil(SHARE * n))]
    sel_order = sel[np.argsort(ln[sel], kind='stable')]                        # 판독기: 짧은 글 먼저
    XA = v1(logA, 0.243); baA = wba(y, XA.argmax(1)); ba0 = wba(y, logA.argmax(1))
    print(f'B0 {ba0:.4f} -> X_A(V1 0.243) {baA:.4f}; sel {len(sel)} rows; LB = 0.734 + {K_LB}·(BA − X_A)', flush=True)
    rows = []
    for vc in (0.27, 0.243, 0.20, 0.17):
        for f in (0.0, 0.25, 0.5, 0.75, 1.0):
            for w in ((W_A, 0.6) if f == 1.0 and vc == 0.243 else (W_A,)):
                Zq, info = scen_q38r(logA, Q, sel_order, f, w)
                Z = v1(Zq, vc); ba = wba(y, Z.argmax(1)); d = J.paired(y, XA.argmax(1), Z.argmax(1), pid, rs)
                lb = 0.734 + K_LB * (ba - baA); ch = int((Z.argmax(1) != XA.argmax(1)).sum())
                same = 1.0 if (f == 0 and vc == 0.243) else p_same_bin(d['delta'], d['ci95'])
                r = dict(v1_cover=vc, q38r_f=f, w=info['w'], r54_c=info['c'], q38r_rows=info['rows'], changed_vs_XA=ch, ba=round(ba, 4),
                         d=d['delta'], ci95=d['ci95'], fix=d['fix'], brk=d['brk'], pred_lb=round(lb, 4), p_same_bin=round(same, 3))
                rows.append(r)
                print(f'V1 {vc:.3f} | q38r f {f:.2f} (rows {info["rows"]:3d}, w {info["w"]}, c {info["c"]:.3f}) | changed {ch:4d} | BA {ba:.4f} '
                      f'Δ {d["delta"]:+.4f} [{d["ci95"][0]:+.4f}, {d["ci95"][1]:+.4f}] fix {d["fix"]} brk {d["brk"]} | pred LB {lb:.4f} | P(0.734) {same:.3f}', flush=True)
    OUT['b0'] = dict(ba_base=round(ba0, 4), ba_XA=round(baA, 4), n_sel=len(sel), rows=rows)
    ran = [r for r in rows if r['q38r_f'] > 0]
    best = max(ran, key=lambda r: r['p_same_bin'])
    ratio = 1.0 / max(best['p_same_bin'], 1e-9)
    verdict = ('(a) cover 0' if ratio >= 5 else ('(b) may have run' if best['p_same_bin'] >= 0.2 else 'cover 0 (weak)'))
    print(f'\nrule (design 2.2): max P(0.734 | ran) = {best["p_same_bin"]:.3f} at V1 {best["v1_cover"]} f {best["q38r_f"]} w {best["w"]}; '
          f'ratio Z0/ran = {ratio:.1f} -> {verdict}', flush=True)
    OUT['verdict'] = dict(max_p_ran=best['p_same_bin'], at=dict(v1=best['v1_cover'], f=best['q38r_f'], w=best['w']), ratio=round(ratio, 1), verdict=verdict)

    print('\n-- 참고: Bn -> Cq 꼴(V1 없음, H54 cq_base, 같은 셀 규칙 · 짧은 글 먼저)', flush=True)
    Bn, y2, G = cq['Bn'], cq['y'], cq['G']; Qc = cq['Q']
    s2 = np.sort(Bn, 1); m2 = s2[:, -1] - s2[:, -2]; sel2 = np.argsort(m2, kind='stable')[:int(math.ceil(SHARE * len(y2)))]
    ln2 = ln if (cq['ids'] == ids).all() else None
    so2 = sel2[np.argsort(ln2[sel2], kind='stable')]
    ref = []
    for f in (0.25, 0.5, 0.75, 1.0):
        Z, info = scen_q38r(Bn, Qc, so2, f); d = J.paired(y2, Bn.argmax(1), Z.argmax(1), G, rs)
        ref.append(dict(f=f, w=info['w'], c=info['c'], d=d['delta'], ci95=d['ci95'], fix=d['fix'], brk=d['brk']))
        print(f'Bn + q38r f {f:.2f} (w {info["w"]}, c {info["c"]:.3f}): Δ {d["delta"]:+.4f} [{d["ci95"][0]:+.4f}, {d["ci95"][1]:+.4f}] fix {d["fix"]} brk {d["brk"]}', flush=True)
    OUT['bn_ref'] = ref

    print('\n== 3. 고친 판 후보 순 (B0 대리; 기준 = q38r 없음 · V1 같은 S10 끝의 계획 덮개, 실효 = 계획 × 0.243/0.247)', flush=True)
    eff = 0.243 / 0.247
    cand = []
    for e in (6.45, 6.533, 6.596, 6.65, 6.70, 6.75):
        base_cov = v1_plan_cover(e) * eff; Zb = v1(logA, base_cov); bab = wba(y, Zb.argmax(1))
        for name, srow, load in (('t44 0.8712/300', 0.8712, 300.0), ('t44 0.8712/600', 0.8712, 600.0)):
            # ① anytime: 200행 이상 들어가면 돎, 판독기 deadline 6.975 h − 120 s, 짧은 글 먼저
            dead = STOP - 120 / 3600; avail = (dead - e) * 3600 - load
            rows = int(max(0, min(len(sel), avail / srow * len(sel) / 1014)))     # 1,014 test 행 ↔ 675 train 행 비율로 환산
            go = avail / srow >= 200
            f = rows / len(sel) if go else 0.0
            t_end = min(e + (load + f * 1014 * srow) / 3600, dead) if go else e
            Zq, info = scen_q38r(logA, Q, sel_order, f); Z = v1(Zq, v1_plan_cover(t_end) * eff)
            d = J.paired(y, Zb.argmax(1), Z.argmax(1), pid, rs)
            # ② 지금 가드(est 0.9274/300, all-or-nothing)
            runs_now = e + 1.1 * (LOAD_BUILD + 1014 * S_ROW_BUILD) / 3600 <= STOP
            cand.append(dict(s10_end=e, case=name, anytime_go=go, anytime_f=round(f, 3), v1_cover_eff=round(v1_plan_cover(t_end) * eff, 4),
                             base_cover_eff=round(base_cov, 4), d_net=d['delta'], ci95=d['ci95'], fix=d['fix'], brk=d['brk'], guard_now_runs=runs_now))
            print(f'S10 end {e:.3f} | {name}: anytime {"GO" if go else "skip"} f {f:.3f} V1 eff {v1_plan_cover(t_end) * eff:.4f} (no q38r {base_cov:.4f}) '
                  f'-> net Δ {d["delta"]:+.4f} [{d["ci95"][0]:+.4f}, {d["ci95"][1]:+.4f}] fix {d["fix"]} brk {d["brk"]} | current guard {"runs" if runs_now else "SKIPS"}', flush=True)
    OUT['fix_candidates'] = cand
    (HERE / 'logs/diag_h75.json').write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    ledger(); proxy()
