# v14-H40 타이포그래피 단계 (design.md 6장). v11 노트북 Sinkhorn 셀(32) 뒤, 제출 셀(34) 앞에 넣습니다.
# 입력: final_lp (test 행 × 18, Sinkhorn 뒤 log 점수), test (text), train (text, model), LABELS, CFG.
# CFG["typo40"] = "off" 또는 dict(kind="INV", M="M_R1"|"M_G5"|"M_ALL", e_min=5|0, eps=0.01|0.0)
#                                | dict(kind="BAY_WA", lam=λ) | dict(kind="BAY_L", lam=λ) | dict(kind="ZERO").
# 표 T_full은 커널 안에서 train.csv 전체(2,699행)로 셉니다(공개 노트북과 같음). 점수 계산은 analysis_v14/H40_typo/h40lib.py와 같은 식입니다.
import re as _t40re

import numpy as _t40np
from scipy.special import logsumexp as _t40lse
from scipy.special import softmax as _t40sm

_T40_MARKS = [' — ', '—', '–', '’', '‘', '“', '”', '«', '»', '"', ';', ':', '(', ')', '[', ']', '**', '`', '…', '•', '\n', '\n\n',
              'e.g.', 'i.e.', 'However,', 'Overall,', 'In conclusion', 'Therefore,', 'Moreover,', '\t', ' - ', ' = ', '\n- ', '\n1.',
              '###', '```', '> ']
_T40_NAMES = [repr(m) for m in _T40_MARKS] + ["curly(’‘“”)", "'(straight)", "붙인 —(\\S—|—\\S)"]
_T40_EMATT = _t40re.compile(r"\S—|—\S")
_T40_SETS = {"M_R1": [0, 37, 1], "M_G5": [0, 3, 9, 5, 2], "M_ALL": list(range(40))}


def _t40_markers(texts):
    out = _t40np.zeros((len(texts), 40), dtype=bool)
    for i, t in enumerate(texts):
        t = str(t)
        for j, m in enumerate(_T40_MARKS):
            out[i, j] = m in t
        out[i, 37] = any(c in t for c in ('’', '‘', '“', '”'))
        out[i, 38] = "'" in t
        out[i, 39] = _T40_EMATT.search(t) is not None
    return out


def _t40_stage(lp, test_texts, train_texts, train_y, spec, n_labels):
    """반환: lp′, 걸린 행(bool), 표지 행렬. h40lib.apply_one과 같은 계산."""
    Xte = _t40_markers(test_texts)
    hit = _t40np.zeros(len(lp), bool)
    if spec == "off" or spec.get("kind") == "ZERO" or len(lp) == 0:
        return lp.copy(), hit, Xte
    Xtr = _t40_markers(train_texts)
    ty = _t40np.asarray(train_y)
    oh = _t40np.zeros((len(ty), n_labels), dtype=_t40np.int64)
    oh[_t40np.arange(len(ty)), ty] = 1
    c = Xtr.astype(_t40np.int64).T @ oh              # (40, 18)
    n = oh.sum(0)
    N = len(ty)
    kind = spec["kind"]
    if kind == "INV":
        r = c.sum(1) / N
        forb = (c == 0) & (r[:, None] > 0) & (r[:, None] * n[None, :] >= spec["e_min"])
        idx = _T40_SETS[spec["M"]]
        F = (Xte[:, idx].astype(_t40np.int64) @ forb[idx].astype(_t40np.int64)) > 0
        F[F.all(1)] = False
        hit = F.any(1)
        if not hit.any():
            return lp.copy(), hit, Xte
        add = _t40np.where(F, -1e9 if spec["eps"] == 0 else _t40np.log(spec["eps"]), 0.0)
        new = lp + add
        return new - (_t40lse(new, axis=1) - _t40lse(lp, axis=1))[:, None], hit, Xte
    if kind == "BAY_WA":   # 'Who am I?' infer.py V31 블록과 같은 식 (dtype 포함), λ 배만 추가
        X37 = Xte[:, :37].astype(_t40np.float32)
        _freq = n.astype(_t40np.float64)
        _hits = c[:37].T.astype(_t40np.float32).astype(_t40np.float64)
        _global_rate = (c[:37].sum(1).astype(_t40np.float32) + 2.0) / (N + 4.0)
        _rate = (_hits + 24.0 * _global_rate[None, :]) / (_freq[:, None] + 24.0)
        _rate = _t40np.clip(_rate, 0.01, 0.99)
        _global_rate = _t40np.clip(_global_rate, 0.01, 0.99)
        _signal = _t40np.sqrt(_t40np.mean((_rate - _global_rate[None, :]) ** 2, axis=0))
        _fw = _signal / max(float(_t40np.median(_signal[_signal > 0])) if _t40np.any(_signal > 0) else 1.0, 1e-6)
        _fw = _t40np.clip(_fw, 0.25, 2.0)
        ev = (X37 * _fw[None, :]) @ _t40np.log(_rate).T + ((1.0 - X37) * _fw[None, :]) @ _t40np.log1p(-_rate).T
        ev -= (((X37 * _fw[None, :]) @ _t40np.log(_global_rate)) + (((1.0 - X37) * _fw[None, :]) @ _t40np.log1p(-_global_rate)))[:, None]
        ev -= ev.mean(axis=1, keepdims=True)
        ev = _t40np.clip(1.5 * ev / max(float(_fw.sum()), 1e-6), -0.30, 0.30)
        _sorted = _t40np.sort(_t40sm(lp, axis=1), axis=1)
        conf = _t40np.clip((0.60 - (_sorted[:, -1] - _sorted[:, -2])) / 0.60, 0.0, 1.0)
        wc = _t40np.array([len(_t40re.findall(r'\b\w+\b', str(t))) for t in test_texts], dtype=_t40np.float32)
        lg = _t40np.clip(_t40np.sqrt(_t40np.maximum(wc, 1.0) / 80.0), 0.40, 1.0)
        cg = _t40np.clip(_t40np.sqrt((X37.sum(axis=1) + 1.0) / 4.0), 0.45, 1.0)
        add = spec["lam"] * (conf * lg * cg)[:, None] * ev
    elif kind == "BAY_L":
        p = (c + 1.0) / (n[None, :] + 2.0)
        Xf = Xte.astype(_t40np.float64)
        ev = Xf @ _t40np.log(p) + (1.0 - Xf) @ _t40np.log1p(-p)
        add = spec["lam"] * (ev - ev.mean(axis=1, keepdims=True))
    else:
        raise ValueError(f"typo40 kind {kind}")
    hit = _t40np.abs(add).max(1) > 0
    return lp + add, hit, Xte


_T40_SPEC = CFG.get("typo40", "off")
_t40_before = final_lp.argmax(1) if len(final_lp) else _t40np.zeros(0, int)
_t40_l2i = {l: i for i, l in enumerate(LABELS)}
final_lp, _t40_hit, _t40_X = _t40_stage(final_lp, test.text.fillna("").astype(str).tolist(), train.text.fillna("").astype(str).tolist(),
                                       train.model.map(_t40_l2i).values, _T40_SPEC, len(LABELS))
_t40_chg = int((final_lp.argmax(1) != _t40_before).sum()) if len(final_lp) else 0
print(f"H40 타이포그래피 단계 {_T40_SPEC}: test 행 {len(test)}, 걸린 행 {int(_t40_hit.sum())}, argmax가 바뀐 행 {_t40_chg}")
print("H40 표지별 test 출현 수: " + ", ".join(f"{nm} {int(v)}" for nm, v in zip(_T40_NAMES, _t40_X.sum(0))))
