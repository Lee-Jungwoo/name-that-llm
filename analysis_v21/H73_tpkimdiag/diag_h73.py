"""v21-H73 대리 시나리오 (design 0d4cbaa, 결과 전): H56 tpkim LB 0.684가 어떤 채점 길에서 나오는가.
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H73_tpkimdiag/diag_h73.py → logs/diag_h73.log · diag_h73.json
H56 proxy_h56.py 틀 그대로(cq_base Bn · Cq, p0_int4.v1_update, p0_ll18.npz iq3_A · int4, kimi_plan.decision_scores · candidates).
LB 눈금 k = 0.045 / (BA(X_A) − BA(바탕)); 예측 LB = 0.734 + k · (BA(시나리오) − BA(X_A)). 맞음 [0.674, 0.694].
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
for p in ('analysis_v21/H54_cqerr', 'analysis_v21/H36_glmint4', 'analysis_v21/H41_kirilltym/nbfiles'):
    sys.path.insert(0, str(ROOT / p))
import cq_base  # noqa: E402
import p0_int4 as H36  # noqa: E402
import kimi_plan as KP  # noqa: E402

COVER_A, LB_A, V1_OFF_LB_GAIN = 0.243, 0.734, 0.045
N_TE = 4053
# A prefix_variant_stage 장부 식(ll_model.json: tok_per_char 0.19384, max_text_tokens 160, prefix_rows 30; V1_COST)
TPC, MAXT, PROWS = 0.19383936500423704, 160, 30
FF, RF, FG, RG = 638.4, 0.01172, 1325.7, 0.019489
END_H, RESERVE_S, MIN_TEXTS = 8.8, 180.0, 50
# H56 paired_reader 상수
GPT_RES, FIT_RES, KIMI_RES, INT4_TIMEOUT = 960.0, 145.0, 1860.0, 2200.0


def iq3_cover(char_len_ord, left_s):
    """A main(): fits = 1.1·(FF + FG + (RF + RG)·cum) ≤ left, n_sel = min(fits, 0.40·N); n_sel < 50 → fallback_s10."""
    s = N_TE / len(char_len_ord)
    rows = (np.minimum(char_len_ord * TPC * 1.05, MAXT) + PROWS) * s
    cum = np.cumsum(rows)
    n = int(min(np.count_nonzero(1.1 * (FF + FG + (RF + RG) * cum) <= left_s), int(0.40 * len(char_len_ord))))
    n_test = n * s
    return (0.0 if n_test < MIN_TEXTS else n / len(char_len_ord)), int(round(n_test))


def main():
    b = cq_base.load(); y, labels, tr, J = b['y'], b['LABELS'], b['tr'], b['J']
    wba = lambda p: float(b['wba'](y, p))
    L = np.load(ROOT / 'out/v21/H36/p0_ll18.npz', allow_pickle=True)
    assert [str(x) for x in L['labels']] == labels and (L['ids'].astype(str) == b['ids']).all()
    g53, gf = labels.index('glm-5.3'), labels.index('glm-5.3-flash')
    pid = tr.prompt_id.values; rs = np.random.RandomState(0)
    res = dict(design='0d4cbaa')
    # (c) 실패 시각별 IQ3 대체 덮개 (B nominal V1 시작 6.533h, 느린 6.70h)
    chars = tr.text.fillna('').astype(str).str.len().to_numpy(float)
    led = {}
    for v1s in (6.533, 6.70):
        ord_bn = np.argsort(-np.exp(b['Bn'][:, [g53, gf]]).sum(1), kind='stable')
        cl = chars[ord_bn]
        dead = END_H * 3600
        cases = {
            'A_now(no streamed)': v1s * 3600,
            'F1 early fail(+60s)': v1s * 3600 + 60,
            'F2 INT4 timeout(+120+2200s)': v1s * 3600 + 120 + INT4_TIMEOUT,
            'F3 Flash fail at end, Kimi reserve on': dead - RESERVE_S - GPT_RES - KIMI_RES - FIT_RES,
            'F3 Flash fail at end, reserve off': dead - RESERVE_S - GPT_RES - FIT_RES,
            'F4 fit/predict fail after Flash, reserve on': dead - RESERVE_S - GPT_RES - KIMI_RES,
        }
        led[str(v1s)] = {k: dict(zip(('cover', 'n_test'), iq3_cover(cl, dead - t - RESERVE_S))) | dict(left_s=round(dead - t - RESERVE_S))
                         for k, t in cases.items()}
    res['iq3_fallback_cover'] = led
    for k, v in led.items():
        for c, r in v.items():
            print(f'ledger v1_start {k}h | {c:45s} left {r["left_s"]:5d} s -> IQ3 cover {r["cover"]:.4f} ({r["n_test"]} test texts)', flush=True)
    for bname in ('Bn', 'Cq'):
        X = b[bname]; order = np.argsort(-np.exp(X[:, [g53, gf]]).sum(1), kind='stable')
        XA, _ = H36.v1_update(X, L['iq3_A'], order, COVER_A)
        ba0, baA = wba(X.argmax(1)), wba(XA.argmax(1)); k = V1_OFF_LB_GAIN / (baA - ba0)
        r = dict(ba_base=round(ba0, 4), ba_XA=round(baA, 4), k=round(k, 3), sc={})
        pred_lb = lambda ba: round(LB_A + k * (ba - baA), 4)

        def put(name, z, extra=None):
            ba = wba(z.argmax(1)); d = J.paired(y, XA.argmax(1), z.argmax(1), pid, rs)
            r['sc'][name] = dict(ba=round(ba, 4), d_vs_XA=d['delta'], ci95=d['ci95'], fix=d['fix'], brk=d['brk'], pred_lb=pred_lb(ba),
                                 match=bool(0.674 <= pred_lb(ba) <= 0.694), excluded=bool(pred_lb(ba) > 0.700 or pred_lb(ba) < 0.668), **(extra or {}))
            print(f'{bname} {name:40s} BA {ba:.4f}  Δ vs X_A {d["delta"]:+.4f} [{d["ci95"][0]:+.4f}, {d["ci95"][1]:+.4f}]  pred LB {pred_lb(ba):.4f}'
                  f'  {"MATCH" if r["sc"][name]["match"] else "excluded" if r["sc"][name]["excluded"] else "-"}', flush=True)

        put('S0 no V1 (fallback_s10)', X)
        for c in sorted({v['cover'] for v in led['6.533'].values()} | {0.034, 0.08, 0.146}):
            if 0 < c < COVER_A + 1e-9:
                put(f'S1 IQ3 fallback cover {c:.4f}', H36.v1_update(X, L['iq3_A'], order, c)[0])
        for c in (0.2946, 0.3272):
            put(f'S2 INT4 ok cover {c}', H36.v1_update(X, L['int4'], order, c)[0])
        perm = np.random.RandomState(1).permutation(len(y))
        put('S3 INT4 garbage (rows shuffled) 0.2946', H36.v1_update(X, L['int4'][perm], order, 0.2946)[0])
        put('S3b IQ3 garbage (rows shuffled) 0.243', H36.v1_update(X, L['iq3_A'][perm], order, COVER_A)[0])
        sw = L['int4'].copy(); sw[:, [g53, gf]] = sw[:, [gf, g53]]
        put('S4 INT4 glm-5.3<->flash swapped 0.2946', H36.v1_update(X, sw, order, 0.2946)[0])
        # S5 Kimi 최악: INT4 0.2946 위 Kimi 큐 앞쪽 행을 모두 2위로(가드 상한 25 % of 읽은 행 ≈ 175/4053 · 8 % n)
        XI = H36.v1_update(X, L['int4'], order, 0.2946)[0]
        s, locked = KP.decision_scores(X, X, labels, XI); cur = s.argmax(1)
        q, _ = KP.candidates(s, labels, cur, locked, np.full((len(y), 2), np.nan))
        m = int(round(175 / N_TE * len(y))); second = np.argsort(-s, 1)[:, 1]
        z = np.full_like(XI, -50.0); pk = cur.copy(); pk[q[:m]] = second[q[:m]]; z[np.arange(len(y)), pk] = 0.0
        put(f'S5 Kimi worst ({m} queue rows -> 2nd)', z, dict(queue=int(len(q))))
        res[bname] = r
    (HERE / 'logs/diag_h73.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
