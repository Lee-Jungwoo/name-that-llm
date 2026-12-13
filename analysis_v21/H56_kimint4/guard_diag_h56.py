"""v21-H56 결과 뒤 진단(판정 밖): KB(빌드 꼴) 가드 여유 — 가드 뺀 바뀐 수 · 104k 상한 큐 전체 길이(읽기 제한 전).
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H56_kimint4/guard_diag_h56.py → logs/guard_diag_h56.log
"""
import inspect, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import proxy_h56 as P  # noqa: E402
KP = P.KP
src = inspect.getsource(KP.update).replace('raise ValueError("Too many changes from one optional reader")', 'pass')
ns = dict(KP.__dict__); exec(src, ns); KP_update_nog = ns['update']


def main():
    b = P.cq_base.load(); y, fold, tr, labels = b['y'], b['fold'], b['tr'], b['LABELS']; n = len(y)
    c_kim = json.load(open(HERE / 'ledger_h56.json'))['c_kim']
    L = np.load(P.ROOT / 'out/v21/H36/p0_ll18.npz', allow_pickle=True)
    ids584 = json.load(open(P.ROOT / 'analysis_v21/H35_kimi/ids.json'))['ids']
    K0, P0 = P.H35.read_kernel(P.KDIR, ids584); pos = {s: i for i, s in enumerate(b['ids'])}
    Kf = np.full((n, 8), np.nan); Pz = np.full((n, P0.shape[1]), np.nan)
    for j, i in enumerate(ids584): Kf[pos[i]] = K0[j]; Pz[pos[i]] = P0[j]
    G = P.H35.glm_ref(tr); F1 = np.c_[Kf[:, 0], Kf[:, 1], G[:, 0], G[:, 1]]; read = np.isfinite(F1).all(1) & np.isfinite(Pz).all(1)
    import pandas as pd
    ntok = pd.read_parquet(P.ROOT / 'out/v21/H29/ext/sidd/pb_train_int4_d9.parquet').set_index('id').loc[b['ids'], 'glm53:n_tok'].to_numpy(int)
    g = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]
    cap = 104_000 * n / P.N_TE; k = labels.index('kimi-k3'); cols = [P.PUB['labels'].index(l) for l in labels]
    for bname in ('Bn', 'Cq'):
        X = b[bname]; order = np.argsort(-np.exp(X[:, g]).sum(1), kind='stable')
        XI, _ = P.H36.v1_update(X, L['int4'], order, c_kim); sI, lI, pI = P.decide(X, XI, labels)
        refall = np.where(read[:, None], F1[:, 2:4], 0.0)          # 큐 길이용: 모든 행에 기준 있다고 봄
        qa, _ = KP.candidates(sI, labels, pI, lI, refall); qa_cap = qa[np.cumsum(ntok[qa] + 1) <= cap]
        q, ctr = KP.candidates(sI, labels, pI, lI, np.where(read[:, None], F1[:, 2:4], np.nan))
        cr = np.zeros(n, bool); cr[q[ctr[q] & read[q]]] = True; mu, sd, w = P.fixed_fit(y, sI, F1, cr)
        q = q[read[q]]; q = q[np.cumsum(ntok[q] + 1) <= cap]; c = ctr[q]
        shift = np.zeros((len(q), 18)); shift[c, k] = ((F1[q[c]] - mu) / sd) @ w
        probe = KP.probe_logits(Pz[q].astype(np.float64), P.SIDD_W)[:, cols]
        out = {}
        for pw in (0.0, 0.10):
            KP_update_nog.__globals__['PROBE_WEIGHT'] = pw
            pred = KP_update_nog(tr, labels, sI, pI, lI, q, probe, shift, c)
            ch = int((pred != pI).sum()); out[pw] = dict(changed=ch, cap25=round(0.25 * len(q), 1), ratio=round(ch / len(q), 3),
                                                       delta=b['J'].paired(y, pI, pred, tr.prompt_id.values, np.random.RandomState(0))['delta'])
        print(bname, json.dumps(dict(queue_read=len(q), queue_all_cap104k=int(len(qa_cap)), queue_all=int(len(qa)),
                                     read_in_queue_cap=int(read[qa_cap].sum()), KB=out), default=str), flush=True)


if __name__ == '__main__':
    main()
