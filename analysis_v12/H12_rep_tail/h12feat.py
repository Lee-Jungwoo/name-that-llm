"""실험 12-H12 반복·위치·맺음 피처 21개 (design.md 3.2·3.3). 표준 라이브러리(re, zlib, math) + numpy만 씁니다.

노트북 셀에 그대로 복사할 수 있게 외부 파일·다른 모듈을 쓰지 않습니다.
WORD_RE, SENT_RE, FUNC는 analysis_intra_org/features.py의 것을 문자열 상수로 복사했습니다.

rt_feats(texts) -> (X n × 21 float64, names, logwc, lognc)
- logwc = log(max(1, 단어 수)), lognc = log(문자 수). 피처에는 넣지 않고 길이 점검·LEN 군·RTR 잔차에만 씁니다.
"""
import math
import re
import zlib

import numpy as np

WORD_RE = re.compile(r"[A-Za-z’']+")
SENT_RE = re.compile(r"(?<=[.!?])\s+")
FUNC = set("""a an the and or but if while although because as so than that which who whom whose this these those
it its they them their he him his she her we us our you your i me my of in on at by for with from to into over
under about between through during not no nor is are was were be been being have has had do does did will would
can could should may might must""".split())

RT_NAMES = ["rep2", "rep3", "rep4", "rep_cw", "start_rep", "zlib",
            "ttr_diff", "novel_back", "novel_diff", "echo2_back", "sl_corr", "wl_diff",
            "last_ratio", "end_q", "end_excl", "end_open", "end_quote", "last_echo", "bookend", "last_conn", "last_you"]
GROUPS = {"REP": list(range(0, 6)), "POS": list(range(6, 12)), "END": list(range(12, 21))}
CLOSERS = "”\"’')]"
CLOSE_QUOTES = "”\"’'"
END_PUNCT = ".?!…"
CONN = {"and", "but", "yet", "so", "still", "perhaps", "ultimately", "thus", "therefore", "finally", "maybe", "instead"}
YOU_WE = {"you", "your", "we", "us", "our"}


def _div(a, b):
    return a / b if b else 0.0


def _grams(seq, k):
    return [tuple(seq[i:i + k]) for i in range(len(seq) - k + 1)]


def _rep(seq, k):
    g = _grams(seq, k)
    return 1.0 - len(set(g)) / len(g) if g else 0.0


def _ttr(seq):
    return _div(len(set(seq)), len(seq))


def _content(ws):
    return [w for w in ws if w not in FUNC and len(w) >= 3]


def _pearson(x, y):
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def rt_one(text):
    """지문 하나의 21개 (RT_NAMES 순서) 목록."""
    lw = [w.lower() for w in WORD_RE.findall(text)]
    n = len(lw)
    sents = [[w.lower() for w in WORD_RE.findall(s)] for s in SENT_RE.split(text.strip())]
    sents = [s for s in sents if s]
    S = len(sents)
    cw = _content(lw)
    b = text.encode("utf-8")

    # REP
    rep2, rep3, rep4 = _rep(lw, 2), _rep(lw, 3), _rep(lw, 4)
    rep_cw = 1.0 - len(set(cw)) / len(cw) if cw else 0.0
    if S >= 2:
        firsts = [s[0] for s in sents]
        start_rep = sum(1 for i in range(1, S) if firsts[i] in set(firsts[:i])) / (S - 1)
    else:
        start_rep = 0.0
    zl = _div(len(zlib.compress(b, 9)), len(b))

    # POS
    a = n // 3
    if n >= 3:
        front, mid, back, head = lw[:a], lw[a:n - a], lw[n - a:], lw[:n - a]
        ttr_diff = _ttr(back) - _ttr(front)
        hs = set(head)
        novel_back = _div(sum(1 for w in back if w not in hs), len(back))
        fs = set(front)
        novel_mid = _div(sum(1 for w in mid if w not in fs), len(mid))
        novel_diff = novel_back - novel_mid
        hg = set(_grams(head, 2))
        bg = _grams(back, 2)
        echo2_back = _div(sum(1 for g in bg if g in hg), len(bg))
        wl_diff = _div(sum(len(w) for w in back), len(back)) - _div(sum(len(w) for w in front), len(front))
    else:
        ttr_diff = novel_back = novel_diff = echo2_back = wl_diff = 0.0
    sl_corr = _pearson(list(range(1, S + 1)), [len(s) for s in sents]) if S >= 3 else 0.0

    # END
    t = text.rstrip()
    e_str = t.rstrip(CLOSERS)
    e = e_str[-1] if e_str else ""
    end_q = 1.0 if e == "?" else 0.0
    end_excl = 1.0 if e == "!" else 0.0
    end_open = 0.0 if (e and e in END_PUNCT) else 1.0
    end_quote = 1.0 if (t and t[-1] in CLOSE_QUOTES) else 0.0
    if S >= 1:
        last = sents[-1]
        nsw = sum(len(s) for s in sents)
        last_ratio = _div(len(last), nsw / S)
        last_conn = 1.0 if last[0] in CONN else 0.0
        last_you = _div(sum(1 for w in last if w in YOU_WE), len(last)) - _div(sum(1 for w in lw if w in YOU_WE), n)
    else:
        last, last_ratio, last_conn, last_you = [], 0.0, 0.0, 0.0
    if S >= 2:
        prev = set(w for s in sents[:-1] for w in s)
        lc = _content(last)
        last_echo = _div(sum(1 for w in lc if w in prev), len(lc))
        c1, cS = set(_content(sents[0])), set(lc)
        bookend = _div(len(c1 & cS), len(c1 | cS))
    else:
        last_echo = bookend = 0.0

    return [rep2, rep3, rep4, rep_cw, start_rep, zl,
            ttr_diff, novel_back, novel_diff, echo2_back, sl_corr, wl_diff,
            last_ratio, end_q, end_excl, end_open, end_quote, last_echo, bookend, last_conn, last_you]


def rt_feats(texts):
    """design 3.3: 반환 (X n × 21 float64, names, logwc, lognc)."""
    X = np.array([rt_one(t) for t in texts], dtype=np.float64).reshape(len(texts), len(RT_NAMES))
    logwc = np.array([math.log(max(1, len(WORD_RE.findall(t)))) for t in texts], dtype=np.float64)
    lognc = np.array([math.log(max(1, len(t))) for t in texts], dtype=np.float64)
    return X, list(RT_NAMES), logwc, lognc
