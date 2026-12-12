"""v21-H32 K4 계획 만들기(서버 CPU, 몇 초): fold 0 무리 행 · 예시 id → out/v21/H32/k4/icl_plan.json (글 없음, id만).

    .venv/bin/python analysis_v21/H32_synthid_icl/build_plan_k4.py
design.md K4-2: 대상 = B0 fold 0, A 근사 argmax가 GPT · Claude · Gemini 무리인 행. 주 대상 = 무리 안 top-2 logA 차 < log 2.
예시(팔 A) = fold ≠ 0 그 class 행 중 TF-IDF cosine 상위 4(덜 비슷한 것부터). 팔 B = class 무게중심에 가장 가까운 4(고정).
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
from judge_h20 import load_base  # noqa: E402
from ntl_eval import LABELS  # noqa: E402

FAMS = {f: [i for i, l in enumerate(LABELS) if l.startswith(p)] for f, p in [('gpt', 'gpt'), ('gemini', 'gemini'), ('claude', 'claude')]}
NEX = 4


def main():
    tr, logA, y, fold = load_base(); pred = logA.argmax(1)
    V = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(tr.text)
    X = V.transform(tr.text)
    pool = {c: np.flatnonzero((fold != 0) & (y == c)) for cols in FAMS.values() for c in cols}
    exB = {}
    for c, ix in pool.items():
        cen = np.asarray(X[ix].mean(0)); s = (X[ix] @ cen.T).ravel(); top = ix[np.argsort(s)[-NEX:]]   # 오름차순: 가장 가까운 것이 마지막
        exB[LABELS[c]] = [str(tr.id.iloc[i]) for i in top]
    rows = []; rs = np.random.RandomState(0)
    for fam, cols in FAMS.items():
        idx = np.flatnonzero((fold == 0) & np.isin(pred, cols)); rs.shuffle(idx)
        for i in idx:
            s = np.sort(logA[i, cols]); low = bool(s[-1] - s[-2] < np.log(2))
            exA = {}
            for c in cols:
                ix = pool[c]; sim = (X[ix] @ X[i].T).toarray().ravel(); top = ix[np.argsort(sim)[-NEX:]]
                exA[LABELS[c]] = [str(tr.id.iloc[j]) for j in top]
            rows.append(dict(id=str(tr.id.iloc[i]), idx=int(i), fam=fam, classes=[LABELS[c] for c in cols], low=low, exA=exA))
    out = ROOT / 'out/v21/H32/k4'; out.mkdir(parents=True, exist_ok=True)
    meta = dict(n_rows=len(rows), n_low=sum(r['low'] for r in rows), per_fam={f: [sum(1 for r in rows if r['fam'] == f), sum(1 for r in rows if r['fam'] == f and r['low'])] for f in FAMS},
                nex=NEX, fam_order=list(FAMS))
    (out / 'icl_plan.json').write_text(json.dumps(dict(meta=meta, rows=rows, exB=exB), ensure_ascii=False))
    print(json.dumps(meta)); print('== H32 K4 PLAN DONE', out / 'icl_plan.json')


if __name__ == '__main__':
    main()
