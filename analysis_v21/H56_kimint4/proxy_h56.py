"""v21-H56 R78 대리 (design 2장 · 덧붙임 1, 결과 전 92944f7 · 78de36f): A 눈금 바탕(Bn · Cq)에서 INT4 V1 + Kimi 합친 판 Δ.
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H56_kimint4/proxy_h56.py [--fusion-json]
- V1: v21-H36 p0_int4.v1_update(A V1 식 그대로) · p0_ll18.npz(iq3_A · int4). X_A = iq3_A@0.243, X_I = int4@c_kim(ledger_h56.json).
- Kimi: kirilltym V27 kimi_plan(decision_scores · candidates · update) 그대로, 읽은 행 = H35 P0 584행 ∩ 큐, 큐는 104k position(시험 → train 비율)로 자름.
  KN(정직): fold 밖 contrast 행으로 W(judge_h35.fit_offset), probe 0. KB(빌드 꼴, in-sample): W 전체 맞춤 + 공개 probe 0.10.
- --fusion-json: KB의 W · mean · scale을 빌드용 kint3_fusion_h56.json(공개 형식)으로 씀(바탕 Bn, B안 빌드값).
"""
import json, sys, argparse
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
for p in ('analysis_v21/H54_cqerr', 'analysis_v21/H36_glmint4', 'analysis_v21/H35_kimi', 'analysis_v21/H41_kirilltym/nbfiles'):
    sys.path.insert(0, str(ROOT / p))
import cq_base  # noqa: E402
import p0_int4 as H36  # noqa: E402
import judge_h35 as H35  # noqa: E402
import kimi_plan as KP  # noqa: E402

COVER_A = 0.243
N_TE = 4053
SIDD_W = ROOT / 'out/v21/H35/ext/sidd_w'
KDIR = ROOT / 'out/v21/H35/kernel_out_p0/h35'
PUB = json.load(open(ROOT / 'out/v21/H29/ext/sidd/kint3_fusion_d9i_top3_kp69.json'))


def decide(X, post, labels):
    """커널의 APEX 직후 결정 꼴: kimi_plan.decision_scores(refined = 바탕, base = 바탕, posterior = V1 뒤)."""
    s, locked = KP.decision_scores(X, X, labels, post)
    return s, locked, s.argmax(1)


def kimi_arm(y, fold, tr, labels, scores, locked, cur, F1, Pz, read, ntok, honest=True, probe_w=0.0, W_fixed=None):
    k = labels.index('kimi-k3'); n = len(y)
    ref = np.where(read[:, None], F1[:, 2:4], np.nan)               # GLM 기준(읽은 행만 있다고 봄)
    q, contrast_all = KP.candidates(scores, labels, cur, locked, ref)
    q = q[read[q]]                                                   # 못 읽은 큐 행은 그대로
    cap = 104_000 * n / N_TE; used = np.cumsum(ntok[q] + 1); q = q[used <= cap]
    contrast = contrast_all[q]
    shift = np.zeros((len(q), 18)); probe = np.zeros((len(q), 18)); ws = []
    cr = np.zeros(n, bool); cr[q[contrast]] = True
    if honest:
        for j in range(5):
            fit = cr & (fold != j); app = contrast & (fold[q] == j)
            if fit.sum() < 10 or not app.any(): continue
            sc = StandardScaler().fit(F1[fit]); w = H35.fit_offset(scores[fit], sc.transform(F1[fit]), y[fit]); ws.append(np.round(w, 4).tolist())
            shift[app, k] = sc.transform(F1[q[app]]) @ w
    else:
        mu, sd, w = W_fixed
        shift[contrast, k] = ((F1[q[contrast]] - mu) / sd) @ w
    if probe_w:
        cols = [PUB['labels'].index(l) for l in labels]
        probe = KP.probe_logits(Pz[q].astype(np.float64), SIDD_W)[:, cols]
    old = KP.PROBE_WEIGHT; KP.PROBE_WEIGHT = probe_w
    try:
        pred = KP.update(tr, labels, scores, cur, locked, q, probe, shift, contrast); guard = 'ok'
    except ValueError as e:
        pred, guard = cur.copy(), repr(e)[:80]
    finally:
        KP.PROBE_WEIGHT = old
    return pred, dict(queue_read=int(len(q)), contrast=int(contrast.sum()), changed=int((pred != cur).sum()), guard=guard, w=ws)


def fixed_fit(y, scores, F1, cr):
    sc = StandardScaler().fit(F1[cr]); w = H35.fit_offset(scores[cr], sc.transform(F1[cr]), y[cr])
    return sc.mean_, sc.scale_, w


def main(fusion_json=False):
    b = cq_base.load(); J, y, fold, tr, labels = b['J'], b['y'], b['fold'], b['tr'], b['LABELS']
    pid = tr.prompt_id.values; n = len(y); rs = np.random.RandomState(0)
    led = json.load(open(HERE / 'ledger_h56.json')); c_kim = led['c_kim']
    L = np.load(ROOT / 'out/v21/H36/p0_ll18.npz', allow_pickle=True)   # ids 열이 object(우리 H36 파일)
    assert [str(x) for x in L['labels']] == labels and (L['ids'].astype(str) == b['ids']).all() and (L['fold'] == fold).all()
    ids584 = json.load(open(ROOT / 'analysis_v21/H35_kimi/ids.json'))['ids']
    K0, P0 = H35.read_kernel(KDIR, ids584)
    pos = {s: i for i, s in enumerate(b['ids'])}
    Kf = np.full((n, 8), np.nan); Pz = np.full((n, P0.shape[1]), np.nan)
    for j, i in enumerate(ids584): Kf[pos[i]] = K0[j]; Pz[pos[i]] = P0[j]
    G = H35.glm_ref(tr); F1 = np.c_[Kf[:, 0], Kf[:, 1], G[:, 0], G[:, 1]]; read = np.isfinite(F1).all(1) & np.isfinite(Pz).all(1)
    import pandas as pd
    ntok = pd.read_parquet(ROOT / 'out/v21/H29/ext/sidd/pb_train_int4_d9.parquet').set_index('id').loc[b['ids'], 'glm53:n_tok'].to_numpy(int)
    g = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]
    res = dict(design='92944f7 + 78de36f', c_kim=c_kim, n_read=int(read.sum()))
    for bname in ('Bn', 'Cq'):
        X = b[bname]; order = np.argsort(-np.exp(X[:, g]).sum(1), kind='stable')
        XA, _ = H36.v1_update(X, L['iq3_A'], order, COVER_A)
        XI, _ = H36.v1_update(X, L['int4'], order, c_kim)
        XF, _ = H36.v1_update(X, L['int4'], order, 0.3272)
        sA, lA, pA = decide(X, XA, labels); sI, lI, pI = decide(X, XI, labels); _, _, pF = decide(X, XF, labels)
        r = dict(ba_base=round(b['wba'](y, X.argmax(1)), 4), ba_XA=round(b['wba'](y, pA), 4), ba_XI=round(b['wba'](y, pI), 4))
        r['int4_only'] = J.paired(y, pA, pI, pid, rs)
        r['int4_full_0.3272'] = J.paired(y, pA, pF, pid, rs)
        kA, iA = kimi_arm(y, fold, tr, labels, sA, lA, pA, F1, Pz, read, ntok)
        r['kimi_only_on_XA'] = J.paired(y, pA, kA, pid, rs); r['kimi_only_info'] = iA
        kC, iC = kimi_arm(y, fold, tr, labels, sI, lI, pI, F1, Pz, read, ntok)
        r['COMBINED_KN'] = J.paired(y, pA, kC, pid, rs); r['combined_info'] = iC
        r['kimi_on_XI'] = J.paired(y, pI, kC, pid, rs)
        # KB: 빌드 꼴(W 전체 맞춤 + 공개 probe 0.10), in-sample 낙관
        q, ctr = KP.candidates(sI, labels, pI, lI, np.where(read[:, None], F1[:, 2:4], np.nan))
        cr = np.zeros(n, bool); cr[q[ctr[q] & read[q]]] = True
        Wf = fixed_fit(y, sI, F1, cr)
        kB, iB = kimi_arm(y, fold, tr, labels, sI, lI, pI, F1, Pz, read, ntok, honest=False, probe_w=0.10, W_fixed=Wf)
        r['COMBINED_KB_insample'] = J.paired(y, pA, kB, pid, rs); r['kb_info'] = iB
        r['kb_W'] = dict(mean=np.round(Wf[0], 5).tolist(), scale=np.round(Wf[1], 5).tolist(), w=np.round(Wf[2], 5).tolist())
        m = r['COMBINED_KN']
        r['verdict'] = ('PASS' if (m['delta'] >= m['two_sd'] and m['ci95'][0] > 0) else 'FAIL' if m['delta'] <= 0 else '묶음')
        r['r81'] = bool(m['delta'] >= 0.010)
        r['r74_ref'] = bool(m['delta'] >= max(r['int4_only']['delta'], r['kimi_only_on_XA']['delta']) + m['two_sd'])
        res[bname] = r
        print(bname, json.dumps({k: v for k, v in r.items() if k != 'kb_W'}, ensure_ascii=False, default=str), flush=True)
        if fusion_json and bname == 'Bn':
            spec = {k: PUB[k] for k in ('labels', 'sets', 'view', 'features', 'stats', 'tail_from', 'target', 'topk', 'cols', 'lam', 'max_tokens')}
            W = np.zeros((4, 18)); W[:, PUB['labels'].index('kimi-k3')] = Wf[2]
            spec.update(mean=Wf[0].tolist(), scale=Wf[1].tolist(), W=W.tolist(), base='v21-H56 R78 Bn + INT4 V1 @ c_kim (A scale)',
                        note='ours: F1 = Kimi INT3 mean, tail(t>=16) + GLM-5.3 INT4 mean, tail(t>=32 approx, public table) on kimi_plan.candidates contrast rows; fit_offset lam 0.003; H35 P0 584 rows',
                        n_fit=int(cr.sum()))
            (HERE / 'kint3_fusion_h56.json').write_text(json.dumps(spec, indent=1))
            print('wrote kint3_fusion_h56.json n_fit', int(cr.sum()), flush=True)
    (HERE / 'logs/proxy_h56.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    for bname in ('Bn', 'Cq'):
        r = res[bname]; m = r['COMBINED_KN']
        print(f"판정 입력: v21-H56 R78 대리({bname}) 합친(INT4@{c_kim}+Kimi KN) − A V1(IQ3@0.243) Δ {m['delta']:+.4f} [{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}] "
              f"(2SD {m['two_sd']}, 고침 {m['fix']} 망침 {m['brk']}, f {m['f']}) | INT4만 {r['int4_only']['delta']:+.4f} | Kimi만 {r['kimi_only_on_XA']['delta']:+.4f} "
              f"| KB(빌드 꼴, in-sample) {r['COMBINED_KB_insample']['delta']:+.4f} | {r['verdict']}{' · R81' if r['r81'] else ''} | design 92944f7", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--fusion-json', action='store_true'); a = ap.parse_args(); main(a.fusion_json)
