"""실험 12-H12 재현 점검 R3 (design.md 5.3): rt_feats 21개를 따로 짠 계산과 비교 (≤ 1e-12), 손으로 셈한 기대값 확인.

따로 짠 계산(ref_feats)은 h12feat.rt_one을 부르지 않고, 단어·문장을 문자 하나씩 읽어 직접 자르고(정규식 없음),
집합 대신 목록 안 찾기(이중 반복문)로 셉니다. 같은 정의(design 3.2·3.3)를 다른 길로 계산하는 것이 목적입니다.
사용: .venv/bin/python -I analysis_v12/H12_rep_tail/unit_feat.py   (로그 logs/unit_feat.log에 같은 내용을 씀)
"""
import math
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h12feat as HF  # noqa: E402

LOG = HERE / "logs/unit_feat.log"
OUT = []

FUNC_WORDS = """a an the and or but if while although because as so than that which who whom whose this these those
it its they them their he him his she her we us our you your i me my of in on at by for with from to into over
under about between through during not no nor is are was were be been being have has had do does did will would
can could should may might must""".split()
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz’'"
SPACES = " \t\n\r\x0b\x0c"


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


# ---------------------------------------------------------------- 따로 짠 계산 (정규식·집합 없이)
def words_of(s):
    out, cur = [], ""
    for ch in s:
        if ch in LETTERS:
            cur += ch
        else:
            if cur:
                out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return [w.lower() for w in out]


def split_sents(t):
    """(?<=[.!?])\\s+ 로 자르기: . ? ! 바로 뒤의 공백 덩어리에서 자름."""
    pieces, start, i = [], 0, 0
    while i < len(t):
        if t[i] in SPACES and i > 0 and t[i - 1] in ".!?":
            j = i
            while j < len(t) and t[j] in SPACES:
                j += 1
            pieces.append(t[start:i])
            start, i = j, j
        else:
            i += 1
    pieces.append(t[start:])
    return pieces


def strip_all(t):
    a, b = 0, len(t)
    while a < b and t[a] in SPACES:
        a += 1
    while b > a and t[b - 1] in SPACES:
        b -= 1
    return t[a:b]


def contains(lst, x):
    for v in lst:
        if v == x:
            return True
    return False


def n_distinct(lst):
    seen = []
    for v in lst:
        if not contains(seen, v):
            seen.append(v)
    return len(seen)


def is_content(w):
    return (not contains(FUNC_WORDS, w)) and len(w) >= 3


def kgrams(seq, k):
    out = []
    for i in range(0, len(seq) - k + 1):
        out.append(tuple(seq[i + j] for j in range(k)))
    return out


def rep_ref(seq, k):
    g = kgrams(seq, k)
    if len(g) == 0:
        return 0.0
    return 1.0 - n_distinct(g) / len(g)


def frac(num, den):
    return 0.0 if den == 0 else num / den


def mean_len(ws):
    tot = 0
    for w in ws:
        tot += len(w)
    return frac(tot, len(ws))


def ref_feats(text):
    lw = words_of(text)
    n = len(lw)
    sents = []
    for p in split_sents(strip_all(text)):
        ws = words_of(p)
        if len(ws) > 0:
            sents.append(ws)
    S = len(sents)
    cw = [w for w in lw if is_content(w)]
    f = {}
    f["rep2"], f["rep3"], f["rep4"] = rep_ref(lw, 2), rep_ref(lw, 3), rep_ref(lw, 4)
    f["rep_cw"] = 0.0 if len(cw) == 0 else 1.0 - n_distinct(cw) / len(cw)
    if S >= 2:
        cnt = 0
        for i in range(1, S):
            hit = False
            for j in range(0, i):
                if sents[j][0] == sents[i][0]:
                    hit = True
            cnt += 1 if hit else 0
        f["start_rep"] = cnt / (S - 1)
    else:
        f["start_rep"] = 0.0
    raw = text.encode("utf-8")
    f["zlib"] = frac(len(zlib.compress(raw, 9)), len(raw))

    a = n // 3
    if n >= 3:
        front = [lw[i] for i in range(0, a)]
        mid = [lw[i] for i in range(a, n - a)]
        back = [lw[i] for i in range(n - a, n)]
        head = [lw[i] for i in range(0, n - a)]
        f["ttr_diff"] = frac(n_distinct(back), len(back)) - frac(n_distinct(front), len(front))
        nb = frac(sum(0 if contains(head, w) else 1 for w in back), len(back))
        nm = frac(sum(0 if contains(front, w) else 1 for w in mid), len(mid))
        f["novel_back"], f["novel_diff"] = nb, nb - nm
        hg, bg = kgrams(head, 2), kgrams(back, 2)
        f["echo2_back"] = frac(sum(1 if contains(hg, g) else 0 for g in bg), len(bg))
        f["wl_diff"] = mean_len(back) - mean_len(front)
    else:
        f["ttr_diff"] = f["novel_back"] = f["novel_diff"] = f["echo2_back"] = f["wl_diff"] = 0.0
    if S >= 3:
        xs = [float(i + 1) for i in range(S)]
        ys = [float(len(s)) for s in sents]
        mx, my = sum(xs) / S, sum(ys) / S
        cov = vx = vy = 0.0
        for i in range(S):
            cov += (xs[i] - mx) * (ys[i] - my)
            vx += (xs[i] - mx) ** 2
            vy += (ys[i] - my) ** 2
        f["sl_corr"] = 0.0 if (vx <= 0 or vy <= 0) else cov / (math.sqrt(vx) * math.sqrt(vy))
    else:
        f["sl_corr"] = 0.0

    t = text
    while t and t[-1] in SPACES:
        t = t[:-1]
    e_str = t
    while e_str and e_str[-1] in "”\"’')]":
        e_str = e_str[:-1]
    e = e_str[-1] if e_str else ""
    f["end_q"] = 1.0 if e == "?" else 0.0
    f["end_excl"] = 1.0 if e == "!" else 0.0
    f["end_open"] = 0.0 if e in (".", "?", "!", "…") else 1.0
    f["end_quote"] = 1.0 if (t and t[-1] in ("”", '"', "’", "'")) else 0.0
    if S >= 1:
        last = sents[S - 1]
        tot = 0
        for s in sents:
            tot += len(s)
        f["last_ratio"] = frac(len(last), tot / S)
        f["last_conn"] = 1.0 if contains("and but yet so still perhaps ultimately thus therefore finally maybe instead".split(), last[0]) else 0.0
        yw = "you your we us our".split()
        f["last_you"] = frac(sum(1 for w in last if contains(yw, w)), len(last)) - frac(sum(1 for w in lw if contains(yw, w)), n)
    else:
        last = []
        f["last_ratio"] = f["last_conn"] = f["last_you"] = 0.0
    if S >= 2:
        prev = []
        for s in sents[:S - 1]:
            prev += s
        lc = [w for w in last if is_content(w)]
        f["last_echo"] = frac(sum(1 for w in lc if contains(prev, w)), len(lc))
        c1 = []
        for w in sents[0]:
            if is_content(w) and not contains(c1, w):
                c1.append(w)
        cS = []
        for w in lc:
            if not contains(cS, w):
                cS.append(w)
        inter = sum(1 for w in c1 if contains(cS, w))
        f["bookend"] = frac(inter, len(c1) + len(cS) - inter)
    else:
        f["last_echo"] = f["bookend"] = 0.0
    return [f[k] for k in HF.RT_NAMES]


TEXTS = {
    "T1 반복 구절·?·so·don’t": "The cat sat. The cat ran. So the cat sat?",
    "T2 반복 구절·축약형·” 끝": ("We don’t know the answer, and we don’t know the question. You can ask again and again. "
                              "The answer, they said, “is not here.” Ultimately the question is the answer, as the people said “we don’t know.”"),
    "T3 문장 부호 없이 끝남": ("Machine learning models often repeat the same phrase. Machine learning models often repeat themselves! "
                         "Perhaps that is because training rewards safe phrasing and the model keeps returning to familiar ground and"),
    "T4 문장 1개짜리": "A single long sentence that never stops talking about rivers and mountains and rivers again (quietly)",
}
HAND = {   # T1 손 계산 (design 3.3 정의대로)
    "rep2": 1 / 3,          # 2-gram 9개 중 서로 다른 것 6개
    "rep3": 1 / 8,          # 3-gram 8개 중 7개
    "rep4": 0.0,            # 4-gram 7개 모두 다름
    "rep_cw": 0.5,          # 내용어 cat sat cat ran cat sat: 6개 중 3개
    "start_rep": 0.5,       # 문장 2(The)는 앞과 같음, 문장 3(So)은 다름
    "ttr_diff": 0.0,        # back = front = the cat sat
    "novel_back": 0.0,
    "novel_diff": -0.5,     # mid the cat ran so 중 front에 없는 것 ran, so
    "echo2_back": 1.0,
    "sl_corr": math.sqrt(3) / 2,   # (1,3) (2,3) (3,4)
    "wl_diff": 0.0,
    "last_ratio": 1.2,      # 4 / (10 / 3)
    "end_q": 1.0, "end_excl": 0.0, "end_open": 0.0, "end_quote": 0.0,
    "last_echo": 1.0, "bookend": 1.0, "last_conn": 1.0, "last_you": 0.0,
}


def main():
    ok = True
    log("== R3 rt_feats vs 따로 짠 계산 (21개, 기준 ≤ 1e-12)")
    X, names, logwc, lognc = HF.rt_feats(list(TEXTS.values()))
    assert names == HF.RT_NAMES and X.shape == (len(TEXTS), 21) and X.dtype.name == "float64"
    for i, (k, t) in enumerate(TEXTS.items()):
        r = ref_feats(t)
        d = max(abs(X[i, j] - r[j]) for j in range(21))
        ok &= d <= 1e-12
        log(f"  {k}: 단어 {len(words_of(t))}, logwc {logwc[i]:.6f}, lognc {lognc[i]:.6f}, 최대 절대 차이 {d:.3g} -> "
            f"{'맞음' if d <= 1e-12 else '틀림'}")
        log("    " + ", ".join(f"{nm} {X[i, j]:+.6f}" for j, nm in enumerate(names)))
    log("\n== T1 손 계산 기대값")
    for nm, v in HAND.items():
        got = X[0, names.index(nm)]
        good = abs(got - v) <= 1e-12
        ok &= good
        log(f"  {nm:11s} 기대 {v:+.12f} 계산 {got:+.12f} -> {'맞음' if good else '틀림'}")
    log("\n== 맺음 피처 확인 (T2 ” 끝, T3 열린 끝, T4 문장 1개). T2는 .” 뒤에서 SENT_RE가 자르지 않아 마지막 문장이 The로 시작 -> last_conn 0")
    chk = [("T2", "end_quote", 1.0), ("T2", "end_open", 0.0), ("T2", "last_conn", 0.0), ("T3", "end_open", 1.0),
           ("T3", "end_quote", 0.0), ("T3", "last_conn", 1.0), ("T4", "end_open", 1.0), ("T4", "start_rep", 0.0),
           ("T4", "sl_corr", 0.0), ("T4", "last_echo", 0.0), ("T4", "bookend", 0.0), ("T4", "last_ratio", 1.0)]
    keys = list(TEXTS)
    for tk, nm, v in chk:
        i = [j for j, k in enumerate(keys) if k.startswith(tk)][0]
        got = X[i, names.index(nm)]
        good = abs(got - v) <= 1e-12
        ok &= good
        log(f"  {tk} {nm:10s} 기대 {v:+.1f} 계산 {got:+.6f} -> {'맞음' if good else '틀림'}")
    log(f"\n### H12 단위 점검 {'통과' if ok else '실패'}")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
