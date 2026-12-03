# v14-H42 형제 잔차 단계 (design.md 7장). v11 노트북 회사 게이트 셀(26) 바로 뒤, G2 중심화 셀(30) 앞에 넣습니다.
# 입력: eval_lp(OOF 게이트 뒤), test_lp(test 게이트 뒤), test(text), train(text, model), LABELS, CFG.
# CFG["sibres42"] = "off" 또는 dict(s=RES 세기, rc=[RES 회사], k=SO 세기, sc=[SO 회사])  (회사: "gpt", "gemini", "claude", "glm").
# 커널 안에서 train.csv 전체로 M_full(공개 Residual.fit)을 적합하고 eval_lp·test_lp에 단계를 적용합니다(OOF 쪽은 학습 행 그대로라 참고값).
# 계산은 analysis_v14/H42_sibres/h42lib.py stage(RES = 공개 refine, SO 부드러운 판 = 회사 질량 보존)와 같은 식입니다.
# 아래 문자열은 공개 pngy_residual.py(lightningv08 0-730 노트북 셀 9, md5 942063f7)의 본문 그대로입니다. 노트북 이름과 겹치지 않게
# 따로 이름공간에서 실행합니다.
_H42_PNGY_SRC = r'''"""Mass-preserving sibling log-ratio refinement; operates on post-blend logits."""
import re
import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MARKERS = (",", ".", ";", ":", "!", "?", "—", "–", "’", "“", "”",
           "'", '"', "(", ")", "[", "]", "*", "", "**", " - ", "  ")
FUNCTIONS = ("the", "and", "but", "which", "however", "therefore", "moreover", "because", "perhaps",
             "might", "would", "could", "should", "also", "although", "overall", "finally", "we", "you", "i")
WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")

def features(texts):
    rows = []
    for value in texts:
        if not isinstance(value, str):
            value = str(value)
        counts = np.array([value.count(m) for m in MARKERS], dtype=np.float64)
        tokens = WORDS.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        shape = [np.log1p(len(tokens)), np.log1p(len(value)), chars/n,
                 len(set(lower))/n, lengths.mean(), lengths.std(),
                 sum(c.isupper() for c in value)/chars, sum(c.isdigit() for c in value)/chars,
                 sum(ord(c) > 127 for c in value)/chars, sum(c.isspace() for c in value)/chars]
        rows.append(np.r_[shape, counts/n, [lower.count(w)/n for w in FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)

def family_columns(labels):
    return [np.array([i for i, label in enumerate(labels) if label.startswith(f + "-")])
            for f in ("claude", "gpt", "gemini", "glm")]

def refine(log_probability, evidence, families, strength=0.10):
    z, style = np.asarray(log_probability, dtype=float), np.asarray(evidence, dtype=float)
    result = z.copy()
    for columns in families:
        if len(columns) < 2:
            continue
        p = softmax(z[:, columns], axis=1)
        q = np.maximum(style[:, columns], 1e-15)
        q /= q.sum(1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0, 1) * strength
        mixed = (1 - gate[:, None]) * p + gate[:, None] * q
        result[:, columns] = logsumexp(z[:, columns], axis=1, keepdims=True) + np.log(mixed)
    return result

class Residual:
    def __init__(self, labels):
        self.labels = list(labels)
        self.families = family_columns(labels)

    def fit(self, texts, target):
        x = features(texts)
        target = np.asarray(target)
        self.models = []
        for columns in self.families:
            if len(columns) < 2:
                continue
            selected = np.isin(target, np.asarray(self.labels)[columns])
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=0.03, max_iter=500, class_weight="balanced", random_state=166))
            model.fit(x[selected], target[selected])
            self.models.append((columns, model))
        return self

    def predict_log_probability(self, base, texts):
        x = features(texts)
        evidence = np.ones((len(x), len(self.labels)), dtype=float)
        for columns, model in self.models:
            p = model.predict_proba(x)
            for j, label in enumerate(model.classes_):
                evidence[:, self.labels.index(label)] = p[:, j]
        return refine(base, evidence, self.families)

'''
import numpy as _h42np
from scipy.special import logsumexp as _h42lse
from scipy.special import softmax as _h42sm

_h42_ns = {"__name__": "pngy_residual"}
exec(compile(_H42_PNGY_SRC, "pngy_residual.py", "exec"), _h42_ns)
_H42_LABELS = list(LABELS)
_H42_FAM = {c: _h42np.array([i for i, l in enumerate(_H42_LABELS) if l.startswith(c + "-")]) for c in ("gpt", "gemini", "claude", "glm")}
_H42_FAMNAME = _h42np.asarray([l.split("-")[0] for l in _H42_LABELS])


def _h42_q(res, texts):
    """회사 안 확률 q (n, 18), 회사 밖 열 1 (공개 predict_log_probability의 evidence와 같은 식)."""
    ev = _h42np.ones((len(texts), len(_H42_LABELS)), dtype=float)
    if len(texts) == 0:
        return ev
    x = _h42_ns["features"](texts)
    for columns, model in res.models:
        p = model.predict_proba(x)
        for j, label in enumerate(model.classes_):
            ev[:, _H42_LABELS.index(label)] = p[:, j]
    return ev


def _h42_stage(z, q, spec):
    """반환: z′, g > 0 행(bool). RES = 공개 refine(켠 회사 열만), 그 뒤 SO 부드러운 판(δ = log q)."""
    z = _h42np.asarray(z, dtype=float)
    out = z.copy()
    gpos = _h42np.zeros(len(z), bool)
    if len(z) == 0:
        return out, gpos
    if spec["s"] > 0 and spec["rc"]:
        for c in spec["rc"]:
            p = _h42sm(z[:, _H42_FAM[c]], axis=1)
            top = _h42np.partition(p, -2, axis=1)[:, -2:]
            gpos |= _h42np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0, 1) * spec["s"] > 0
        out = _h42_ns["refine"](z, q, [_H42_FAM[c] for c in spec["rc"]], strength=spec["s"])
    if spec["k"] > 0 and spec["sc"]:
        z1 = out
        delta = _h42np.log(q)
        adj = z1.copy()
        for c in spec["sc"]:
            cols = _H42_FAM[c]
            w = delta[:, cols]
            adj[:, cols] += spec["k"] * _h42np.clip(w - w.mean(axis=1, keepdims=True), -3.0, 3.0)
        win, oth = z1.argmax(1), adj.argmax(1)
        top = _h42np.sort(z1, axis=1)
        keep = (_H42_FAMNAME[win] == _H42_FAMNAME[oth]) & ((top[:, -1] - top[:, -2]) < 0.8) & (oth != win)
        out = z1.copy()
        for c in spec["sc"]:
            cols = _H42_FAM[c]
            m = _h42np.where(keep & _h42np.isin(oth, cols))[0]
            if len(m):
                a, b = adj[_h42np.ix_(m, cols)], z1[_h42np.ix_(m, cols)]
                out[_h42np.ix_(m, cols)] = a - _h42lse(a, axis=1, keepdims=True) + _h42lse(b, axis=1, keepdims=True)
    return out, gpos


_H42_SPEC = CFG.get("sibres42", "off")
if _H42_SPEC == "off":
    print("H42 형제 잔차 단계: off (게이트 뒤 점수 그대로)")
else:
    _h42_res = _h42_ns["Residual"](_H42_LABELS).fit(train.text.fillna("").astype(str).tolist(), train.model.values)
    for _h42_name, _h42_texts in (("OOF(학습 행 그대로, 참고)", train.text.fillna("").astype(str).tolist()),
                                  ("test", test.text.fillna("").astype(str).tolist())):
        _h42_lp = eval_lp if _h42_name.startswith("OOF") else test_lp
        if len(_h42_lp) != len(_h42_texts):
            print(f"H42 {_h42_name}: 점수 {len(_h42_lp)}행과 지문 {len(_h42_texts)}행이 달라 건너뜀")
            continue
        _h42_before = _h42np.asarray(_h42_lp).argmax(1) if len(_h42_lp) else _h42np.zeros(0, int)
        _h42_new, _h42_g = _h42_stage(_h42_lp, _h42_q(_h42_res, _h42_texts), _H42_SPEC)
        _h42_chg = int((_h42_new.argmax(1) != _h42_before).sum()) if len(_h42_new) else 0
        print(f"H42 형제 잔차 단계 {_H42_SPEC} [{_h42_name}]: 행 {len(_h42_texts)}, g > 0 행 {int(_h42_g.sum())}, argmax가 바뀐 행 {_h42_chg}")
        if _h42_name.startswith("OOF"):
            eval_lp = _h42_new
        else:
            test_lp = _h42_new
