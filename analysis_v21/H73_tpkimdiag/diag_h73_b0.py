"""v21-H73 결과 뒤 참고(판정 밖, design 0d4cbaa에 없음): Bn · Cq는 PB-115 머리를 이미 담아 V1 갱신이 BA를 내림(k < 0) →
LB 눈금을 못 잼. 그래서 V1을 담지 않은 v21-H36 바탕 B0(A 근사 OOF, judge_h20.load_base)에서 같은 시나리오를 다시 잼.
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H73_tpkimdiag/diag_h73_b0.py → logs/diag_h73_b0.log · .json
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H36_glmint4'))
import p0_int4 as H36  # noqa: E402
from p0_int4 import load_base, LABELS, wba  # noqa: E402
sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr'))
import cq_base  # noqa: E402

def main():
    tr, logA, y, fold = load_base(); ids = tr.id.astype(str).values
    L = np.load(ROOT / 'out/v21/H36/p0_ll18.npz', allow_pickle=True)
    assert [str(x) for x in L['labels']] == list(LABELS) and (L['ids'].astype(str) == ids).all()
    J = cq_base.load()['J']; pid = tr.prompt_id.values; rs = np.random.RandomState(0)
    g53, gf = LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')
    order = np.argsort(-np.exp(logA[:, [g53, gf]]).sum(1), kind='stable')
    XA = H36.v1_update(logA, L['iq3_A'], order, 0.243)[0]
    ba0, baA = wba(y, logA.argmax(1)), wba(y, XA.argmax(1)); k = 0.045 / (baA - ba0)
    out = dict(note='post-hoc reference, not in design', ba_base=round(ba0, 4), ba_XA=round(baA, 4), k=round(k, 3), sc={})
    print(f'B0 base BA {ba0:.4f} -> X_A(IQ3@0.243) {baA:.4f}  (V1 gain {baA - ba0:+.4f}; LB scale k {k:.3f})', flush=True)
    perm = np.random.RandomState(1).permutation(len(y))
    sw = L['int4'].copy(); sw[:, [g53, gf]] = sw[:, [gf, g53]]
    sc = {'S0 no V1': logA}
    for c in (0.0263, 0.033, 0.08, 0.1356, 0.1664):
        sc[f'S1 IQ3 fallback {c}'] = H36.v1_update(logA, L['iq3_A'], order, c)[0]
    sc['S2 INT4 ok 0.2946'] = H36.v1_update(logA, L['int4'], order, 0.2946)[0]
    sc['S3 INT4 garbage rows 0.2946'] = H36.v1_update(logA, L['int4'][perm], order, 0.2946)[0]
    sc['S4 INT4 glm swap 0.2946'] = H36.v1_update(logA, sw, order, 0.2946)[0]
    for name, z in sc.items():
        ba = wba(y, z.argmax(1)); d = J.paired(y, XA.argmax(1), z.argmax(1), pid, rs); lb = 0.734 + k * (ba - baA)
        out['sc'][name] = dict(ba=round(ba, 4), d_vs_XA=d['delta'], ci95=d['ci95'], pred_lb=round(lb, 4), match=bool(0.674 <= lb <= 0.694))
        print(f'B0 {name:30s} BA {ba:.4f}  Δ vs X_A {d["delta"]:+.4f} [{d["ci95"][0]:+.4f}, {d["ci95"][1]:+.4f}]  pred LB {lb:.4f}  {"MATCH" if 0.674 <= lb <= 0.694 else "-"}', flush=True)
    (HERE / 'logs/diag_h73_b0.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))

if __name__ == '__main__':
    main()
