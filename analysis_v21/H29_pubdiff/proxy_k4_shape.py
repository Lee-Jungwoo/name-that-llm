"""v21-H29 K4 대리: mzishran V7 word-shape GPT 동점 깨기를 A 근사 OOF GPT 행에. design 덧붙임(결과 전)."""
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
from judge_h20 import load_base, paired, LABELS  # noqa
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
G4 = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra']


def word_shape(text):
    text = re.sub(r'[^\W\d_]', lambda m: 'A' if m[0].isupper() else 'a', text)
    return re.sub(r'\d', '0', text)


def style_reader():
    return make_pipeline(TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=2, max_features=22000, sublinear_tf=True, lowercase=False, preprocessor=word_shape),
                         LogisticRegression(C=3, class_weight='balanced', max_iter=350))


def run(tr, logA, y, fold, ylab):
    gi = [LABELS.index(c) for c in G4]; pred = logA.argmax(1).copy(); base = pred.copy()
    txt = tr.text.values; isg = np.isin(ylab, gi)
    for k in range(5):
        fit = isg & (fold != k); rows = np.flatnonzero((fold == k) & np.isin(base, gi))
        if not len(rows): continue
        m = style_reader().fit(txt[fit], np.array(LABELS)[ylab[fit]])
        cls = list(m.classes_); assert sorted(cls) == sorted(G4)
        sp = m.predict_proba(txt[rows])[:, [cls.index(c) for c in G4]]
        sc = logA[rows][:, gi]; order = np.argsort(-sc, 1, kind='stable'); r = np.arange(len(rows))
        w, ru = order[:, 0], order[:, 1]
        ok = (sc[r, w] - sc[r, ru] <= 0.20) & (sp.argmax(1) == ru) & (sp[r, ru] >= 0.55)
        pred[rows] = np.array(gi)[np.where(ok, ru, w)]
    return base, pred


tr, logA, y, fold = load_base()
base, pred = run(tr, logA, y, fold, y)
rs = np.random.RandomState(0); res = {'main': paired(y, base, pred, tr.prompt_id.values, rs)}
ysh = y.copy(); gi = [LABELS.index(c) for c in G4]; m = np.isin(y, gi); ysh[m] = np.random.RandomState(1).permutation(y[m])
_, pshuf = run(tr, logA, y, fold, ysh)
res['shuffled'] = paired(y, base, pshuf, tr.prompt_id.values, rs)
mm = res['main']; res['pass'] = bool(mm['delta'] >= mm['two_sd'] and mm['ci95'][0] > 0 and mm['fix'] > 1.3 * mm['brk'] and res['shuffled']['delta'] <= 0)
json.dump(res, open(ROOT / 'analysis_v21/H29_pubdiff/logs/proxy_k4_shape.json', 'w'), indent=1); print(json.dumps(res, indent=1))
