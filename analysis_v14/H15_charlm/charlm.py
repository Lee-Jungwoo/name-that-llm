"""실험 14-H15 문자 언어 모델 (design.md 3.2 ~ 3.3절). 순수 numpy, 새 패키지 없음.

- 알파벳(3.2절): 풀 전체 코드포인트 빈도 상위 254개 = id 1 ~ 254 (많은 순, 같으면 코드포인트 작은 순), 나머지 = 255 (OOV), 0 = BOS.
- 글마다 앞에 BOS를 PAD(= 6)개 붙인 uint8 열을 이어 붙입니다. 실제 문자 위치에서 끝나는 k-gram(k ≤ 7)은 PAD ≥ k − 1이라
  글 경계를 넘지 않고, 앞쪽은 BOS로 채워집니다(= 차수 n일 때 BOS n − 1개를 붙인 것과 같은 gram).
- 키: k-gram = 앞 문자부터 8비트씩 밀어 넣은 uint64 (마지막 문자가 가장 낮은 8비트). 문맥 h = 키 >> 8, 낮은 차수 gram = 키 & (2^(8(k−1)) − 1).
- 개수 (3.3절): 차수 n = 원래 개수. k < n = 이어짐 개수 N1+(• g)(서로 다른 왼쪽 문자 수), 단 첫 문자가 BOS인 gram은 원래 개수.
  이 두 표는 n과 무관하므로 차수마다 raw·cont 표를 한 번 만들고, LM_n = cont 1 ~ n−1 + raw n 으로 조립합니다.
- 할인 D_k = n1_k / (n1_k + 2 n2_k) (그 차수에서 쓰는 개수 기준).
- 확률: p_0 = 1/256, p_k(w|h) = max(c − D, 0)/C + D·N1/C·p_{k−1}(w|h′) (C = c_k(h•) > 0), C = 0이면 p_{k−1}.
- 점수: 글마다 (1/|x|) Σ ln p_n(x_i | 앞 n − 1문자) (nats).
"""
import numpy as np

PAD = 6           # BOS 개수 (k ≤ 7 gram이 글 경계를 넘지 않음)
MAXN = 7
NSYM = 256
BOS, OOV = 0, 255
CP_MAX = 0x110000


# ---------------------------------------------------------------- 알파벳
def codepoints(texts):
    """텍스트 목록 -> (이어 붙인 코드포인트 uint32, 글 길이 int64). 파이썬 len과 같은 단위."""
    lens = np.fromiter((len(t) for t in texts), dtype=np.int64, count=len(texts))
    s = "".join(texts)
    cps = np.frombuffer(s.encode("utf-32-le", errors="surrogatepass"), dtype=np.uint32)
    assert len(cps) == int(lens.sum())
    return cps, lens


def cp_counts(texts, chunk=2000):
    """코드포인트 빈도 (길이 CP_MAX int64)."""
    cnt = np.zeros(CP_MAX, dtype=np.int64)
    for i in range(0, len(texts), chunk):
        cps, _ = codepoints(texts[i:i + chunk])
        cnt += np.bincount(cps, minlength=CP_MAX)
    return cnt


def make_alphabet(cnt):
    """빈도 -> 상위 254개 코드포인트 목록 (많은 순, 같으면 코드포인트 작은 순)."""
    cp = np.nonzero(cnt)[0]
    order = np.lexsort((cp, -cnt[cp]))
    return [int(c) for c in cp[order][:254]]


def make_lut(alphabet):
    lut = np.full(CP_MAX, OOV, dtype=np.uint8)
    lut[np.asarray(alphabet, dtype=np.int64)] = np.arange(1, len(alphabet) + 1, dtype=np.uint8)
    return lut


def encode(texts, lut):
    """텍스트 목록 -> (BOS PAD개 + 문자 id를 이어 붙인 uint8 열, 실제 문자 위치 int64, 위치의 글 번호 int64, 글 길이)."""
    cps, lens = codepoints(texts)
    doc = np.repeat(np.arange(len(texts), dtype=np.int64), lens)
    pos = np.arange(len(cps), dtype=np.int64) + PAD * (doc + 1)
    seq = np.zeros(len(cps) + PAD * len(texts), dtype=np.uint8)
    seq[pos] = lut[cps]
    return seq, pos, doc, lens


def gram_keys(seq, pos, k):
    """실제 문자 위치 pos에서 끝나는 k-gram 키 (uint64)."""
    key = np.zeros(len(pos), dtype=np.uint64)
    for j in range(k - 1, -1, -1):          # 앞 문자부터 밀어 넣음
        key = (key << np.uint64(8)) | seq[pos - j].astype(np.uint64)
    return key


def low_mask(nchars):
    return np.uint64((1 << (8 * nchars)) - 1) if nchars < 8 else np.uint64(0xFFFFFFFFFFFFFFFF)


# ---------------------------------------------------------------- 표
def _ctx_table(ukeys, cnt):
    """정렬된 gram 키·개수 -> 문맥 표 (문맥 키, c(h•), N1+(h•)). 키가 정렬돼 있으므로 문맥도 정렬된 순서."""
    ctx = ukeys >> np.uint64(8)
    u, start = np.unique(ctx, return_index=True)
    tot = np.add.reduceat(cnt.astype(np.int64), start) if len(cnt) else np.zeros(0, np.int64)
    n1 = np.diff(np.append(start, len(ctx)))
    return u, tot, n1


def _disc(cnt):
    n1, n2 = int((cnt == 1).sum()), int((cnt == 2).sum())
    return n1 / (n1 + 2 * n2) if n1 + n2 > 0 else 0.5


def count_tables(seq, pos, maxn=MAXN):
    """차수 1 ~ maxn의 raw 표와 차수 1 ~ maxn−1의 cont 표.
    돌려주는 값: raw[k] = (키, 개수), cont[k] = (키, 개수) (키 집합은 raw[k]와 같음, 점검함), 정보 dict."""
    raw, cont, info = {}, {}, {}
    for k in range(1, maxn + 1):
        u, c = np.unique(gram_keys(seq, pos, k), return_counts=True)
        raw[k] = (u, c.astype(np.int64))
        info[k] = dict(raw_grams=int(len(u)))
    for k in range(1, maxn):
        u1 = raw[k + 1][0]
        suf = u1 & low_mask(k)                       # (v g)의 g
        su, sc = np.unique(suf, return_counts=True)  # N1+(• g)
        ru, rc = raw[k]
        assert len(su) == len(ru) and (su == ru).all(), f"차수 {k}: 이어짐 표의 키 집합이 raw와 다릅니다."
        if k >= 2:                                   # 첫 문자가 BOS인 gram은 원래 개수
            bos = (ru >> np.uint64(8 * (k - 1))) == 0
            sc = np.where(bos, rc, sc)
        cont[k] = (su, sc.astype(np.int64))
    return raw, cont, info


class KNLM:
    """보간 Kneser–Ney 문자 LM, 차수 n. 표: 차수마다 (gram 키, 개수), (문맥 키, c(h•), N1+(h•)), D_k."""

    def __init__(self, raw, cont, n):
        self.n = n
        self.g, self.c, self.D = {}, {}, {}
        for k in range(1, n + 1):
            u, cnt = raw[k] if k == n else cont[k]
            self.g[k] = (u, cnt)
            self.c[k] = _ctx_table(u, cnt)
            self.D[k] = _disc(cnt)

    def info(self):
        return {k: dict(grams=int(len(self.g[k][0])), ctx=int(len(self.c[k][0])), D=round(self.D[k], 6),
                        n1=int((self.g[k][1] == 1).sum()), n2=int((self.g[k][1] == 2).sum())) for k in self.g}

    @staticmethod
    def _find(keys, q):
        i = np.searchsorted(keys, q)
        i = np.minimum(i, max(len(keys) - 1, 0))
        hit = (keys[i] == q) if len(keys) else np.zeros(len(q), bool)
        return i, hit

    def prob_keys(self, top_keys, order=None):
        """top_keys: 위치마다 차수 n gram 키 (문맥 n−1 + 문자). order(≤ n)를 주면 그 차수까지만(점검용)."""
        n = order or self.n
        p = np.full(len(top_keys), 1.0 / NSYM)
        for k in range(1, n + 1):
            key = top_keys & low_mask(k)
            ctx = key >> np.uint64(8)
            cu, ctot, cn1 = self.c[k]
            ci, chit = self._find(cu, ctx)
            gu, gc = self.g[k]
            gi, ghit = self._find(gu, key)
            cnt = np.where(ghit, gc[gi], 0).astype(np.float64)
            C = np.where(chit, ctot[ci], 1).astype(np.float64)
            N1 = np.where(chit, cn1[ci], 0).astype(np.float64)
            D = self.D[k]
            p = np.where(chit, np.maximum(cnt - D, 0.0) / C + D * N1 / C * p, p)
        return p

    def score(self, seq, pos, doc, lens):
        """글마다 문자당 평균 ln p (nats)."""
        lp = np.log(self.prob_keys(gram_keys(seq, pos, self.n)))
        return np.bincount(doc, weights=lp, minlength=len(lens)) / np.maximum(lens, 1)

    def logp_chars(self, seq, pos):
        return np.log(self.prob_keys(gram_keys(seq, pos, self.n)))


# ---------------------------------------------------------------- 점검용: 사전 기반 직접 구현 (R7 ii)
def dict_lm_logp(train_seqs, test_seqs, n):
    """train_seqs/test_seqs: 글마다 문자 id 목록(BOS 없음). 같은 정의(3.3절)를 파이썬 dict로 직접 구현해 test 문자별 ln p를 돌려줍니다."""
    from collections import defaultdict
    import math
    rawc = {k: defaultdict(int) for k in range(1, n + 1)}
    for s in train_seqs:
        x = [BOS] * (n - 1) + list(s)
        for i in range(n - 1, len(x)):
            for k in range(1, n + 1):
                rawc[k][tuple(x[i - k + 1:i + 1])] += 1
    cnt = {n: dict(rawc[n])}
    for k in range(1, n):
        left = defaultdict(set)
        for g in rawc[k + 1]:
            left[g[1:]].add(g[0])
        cnt[k] = {}
        for g in rawc[k]:
            cnt[k][g] = rawc[k][g] if (k >= 2 and g[0] == BOS) else len(left[g])
    D, ctot, cn1 = {}, {}, {}
    for k in range(1, n + 1):
        vals = list(cnt[k].values())
        a1, a2 = sum(v == 1 for v in vals), sum(v == 2 for v in vals)
        D[k] = a1 / (a1 + 2 * a2) if a1 + a2 > 0 else 0.5
        ctot[k], cn1[k] = defaultdict(int), defaultdict(int)
        for g, v in cnt[k].items():
            ctot[k][g[:-1]] += v
            cn1[k][g[:-1]] += 1

    def p(k, h, w):
        if k == 0:
            return 1.0 / NSYM
        lower = p(k - 1, h[1:], w)
        C = ctot[k].get(h, 0)
        if C == 0:
            return lower
        c = cnt[k].get(h + (w,), 0)
        return max(c - D[k], 0) / C + D[k] * cn1[k][h] / C * lower

    out = []
    for s in test_seqs:
        x = [BOS] * (n - 1) + list(s)
        for i in range(n - 1, len(x)):
            out.append(math.log(p(n, tuple(x[i - n + 1:i]), x[i])))
    return np.array(out)
