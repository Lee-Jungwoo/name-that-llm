"""v21-H63 결과 뒤 참고(R55, 판정 규칙 안 바꿈): R1D-01 navigator63 Run6A fold0 540행은 B0 fold 0과 같은 행이라
H62 nested(바깥 B0 fold, 몫은 나머지 fold에서 고름)에서 몫이 구조상 0이 됨(나머지 fold에 후보 값 없음). 그래서 540행 안에서만 잼:
프롬프트 30개를 GroupKFold(5)로 나눠 안쪽 nested 몫(격자 0 ~ 3 / 0.05) → 540행 BA, 프롬프트 묶음 paired bootstrap(2SD = 2√(f/540)).
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H63_honestoof2/supp_nv_h63.py > analysis_v21/H63_honestoof2/logs/supp_nv_h63.log
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v21/H54_cqerr')); sys.path.insert(0, str(ROOT / 'analysis_v21/H44_mounted'))
import cq_base, cands_h63 as CC, cands_h44 as C44  # noqa: E402
b = cq_base.load(); y, fold, G, J, LABELS, wba, Bn, Cq, Q = (b[k] for k in ('y', 'fold', 'G', 'J', 'LABELS', 'wba', 'Bn', 'Cq', 'Q'))
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); ids = tr.id.astype(str).values; N = len(y)
p = pd.read_parquet(ROOT / 'out/v21/H63/dl/nv/qwen38_fold0_logits.parquet'); r = CC.by_id(p.id.astype(str), ids)
R = np.sort(r); assert set(fold[R]) == {0}
X = np.zeros((N, 18)); X[r] = p[LABELS].values; LP = CC.lsm(X)[R]
L24 = C44.stackfile((ROOT / 'out/v21/H63/dl/lv') / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
yy, gg = y[R], G[R]
srt = np.sort(Bn, 1); mg = srt[:, -1] - srt[:, -2]; low25 = (mg <= np.quantile(mg, 0.25))[R]
GRID = np.round(np.arange(0, 3.0001, 0.05), 2)
inner = list(GroupKFold(5).split(R, groups=gg))


def nest(base, add, sel):
    out = base.copy(); ws = []; A = add * sel[:, None]
    for a, bm in inner:
        w = max(GRID, key=lambda w: (wba(yy[a], (base[a] + w * A[a]).argmax(1)), -w)); ws.append(float(w)); out[bm] = base[bm] + w * A[bm]
    return out, ws


def judge(base, new):
    return J.paired(yy, base.argmax(1), new.argmax(1), gg, np.random.RandomState(62))


CqR, BnR = Cq[R], Bn[R]
CqlR, wl = nest(CqR, L24[R], np.ones(len(R), bool))
res = dict(rows=len(R), prompts=int(len(np.unique(gg))), ba540_Bn=round(wba(yy, BnR.argmax(1)), 4), ba540_Cq=round(wba(yy, CqR.argmax(1)), 4),
           ba540_q38r4=round(wba(yy, Q[R].argmax(1)), 4), ba540_run6a=round(wba(yy, LP.argmax(1)), 4), ba540_Cql=round(wba(yy, CqlR.argmax(1)), 4),
           run6a_q38r4_argmax_agree=round(float((LP.argmax(1) == Q[R].argmax(1)).mean()), 4))
for tag, base, add, sel, ref in (('add_all_over_Cq', CqR, LP, np.ones(len(R), bool), CqR), ('add_low25_over_Cq', CqR, LP, low25, CqR),
                                 ('add_all_over_Cql', CqlR, LP, np.ones(len(R), bool), CqlR),
                                 ('replace_q38r4_low25', BnR, LP, low25, CqR), ('q38r4_self_over_Cq', CqR, Q[R], np.ones(len(R), bool), CqR)):
    new, w = nest(base, add, sel); res[tag] = dict(w=w, **judge(ref, new))
    print(tag, json.dumps(res[tag]), flush=True)
print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}))
json.dump(res, open(HERE / 'supp_nv_h63.json', 'w'), indent=1)
