"""실험 12-H10 단위 점검 R3 (design.md 5.3). out/v11/H4/smoke/venv(tokenizers 0.23.3, tiktoken 0.14.0)로 돌립니다.

손으로 만든 지문 3개(축약형 don’t·it's, 대시 —, 숫자, 긴 단어, 곱은 따옴표, 줄바꿈 포함)에서:
A. h10tok.tok_feats의 42개 피처 vs 이 파일의 따로 짠 계산(파이썬 기본 연산만: 문자를 하나씩 보며 단어 구간을 찾고,
   토큰 목록을 단어마다 이중 루프로 세어 c(w), 합·평균은 math.fsum)과 비교. 기준 ≤ 1e-12.
B. tiktoken 3개: 구간이 text 전체를 빈틈없이 덮는지(s_0 = 0, s 줄지 않음, e_i = s_{i+1}, 마지막 e = len(text),
   토큰 바이트를 이으면 text.encode('utf-8')) + 구간을 바이트 위치로 따로 계산한 값(토큰 바이트 시작이 들어 있는 문자 위치)과 같은지. 정확히.
C. HF 3개(참고): 구간이 [0, len(text)] 안에 있고 s ≤ e인지, 구간 문자열을 이으면 text와 같은지(기록만, gemma 등은 다를 수 있음).
로그: logs/unit_tok.log. 끝 표시 '### H10 단위 점검 끝' / '### H10 단위 점검 실패'.
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v12/H10_tok_eff/unit_tok.py > analysis_v12/H10_tok_eff/logs/unit_tok.log 2>&1
"""
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import h10tok as HT  # noqa: E402

DONE, FAIL = "### H10 단위 점검 끝", "### H10 단위 점검 실패"
TOKDIR = ROOT / "out/v12/H10/tokenizers"
TOL = 1e-12
T0 = time.time()
ok_all = True

TEXTS = [
    "I don’t think it's 1234 — antidisestablishmentarianism, ok?\n\nNew para.",
    "The well-known café’s 3.14159 results—surprisingly—weren't reproducible; e.g., 2026-11-30 at 07:45. "
    "“Yes,” she said, “it’s Pneumonoultramicroscopicsilicovolcanoconiosis.”",
    "## Heading\n\n- Item one: 1,000,000 tokens\n- Item two:   spaced   out\t(tab)\n\n"
    "Here’s the thing — we'll see. ¿Qué? naïve CO₂ 😀 done.\n",
]
LETTERS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz’'")


def log(*a):
    print(*a, flush=True)


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    log(f"  {'맞음' if cond else '틀림'} {name} {detail}")


def naive_words(text):
    """[A-Za-z’']+ 매치를 문자 하나씩 보며 찾음."""
    out, i = [], 0
    while i < len(text):
        if text[i] in LETTERS:
            j = i
            while j < len(text) and text[j] in LETTERS:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def naive_feats(text, toklists, Vs):
    """toklists: 키 → [(id, s, e), ...]. 반환 42개 (h10tok.FEAT_NAMES 순서)."""
    words = naive_words(text)
    n_w = max(1, len(words))
    n_c = len(text)
    per, logn = [], []
    for k in HT.KEYS:
        tl = toklists[k]
        n_k = len(tl)
        cs = []
        for a, b in words:
            c = 0
            for _, s, e in tl:
                if s < b and e > a:
                    c += 1
            cs.append(c)
        sp2 = sum(1 for c in cs if c >= 2) / len(cs) if cs else 0.0
        sp3 = sum(1 for c in cs if c >= 3) / len(cs) if cs else 0.0
        logid = math.fsum(math.log(1 + t[0]) for t in tl) / n_k
        rare = sum(1 for t in tl if t[0] >= Vs[k] / 2) / n_k
        per += [n_k / n_w, n_c / n_k, sp2, sp3, logid, rare]
        logn.append(math.log(n_k))
    mu = math.fsum(logn) / len(logn)
    return per + [x - mu for x in logn], (math.log(n_w), math.log(n_c))


def main():
    log(f"== 0. 토크나이저 올리기 ({TOKDIR.relative_to(ROOT)}, 인터넷 없음) [{time.time() - T0:.1f}초]")
    toks = HT.load_tokenizers(TOKDIR)
    import tiktoken
    import tokenizers
    log(f"  tokenizers {tokenizers.__version__}, tiktoken {tiktoken.__version__} | "
        + ", ".join(f"{k} {t['kind']} V {t['V']}" for k, t in toks.items()))
    log(f"  피처 이름 42개: {HT.FEAT_NAMES}")

    log(f"\n== A. tok_feats 42개 vs 따로 짠 계산 (기준 ≤ {TOL}) [{time.time() - T0:.1f}초]")
    X, names, logwc, lognc, ntok = HT.tok_feats(TEXTS, toks)
    check("모양·이름", X.shape == (3, 42) and names == HT.FEAT_NAMES, f"{X.shape}")
    for i, t in enumerate(TEXTS):
        tl = {}
        for k in HT.KEYS:
            ids, sp = HT.encode(toks[k], t)
            tl[k] = [(int(a), int(s), int(e)) for a, (s, e) in zip(ids, sp)]
        exp, (lw, lc) = naive_feats(t, tl, {k: toks[k]["V"] for k in HT.KEYS})
        d = np.abs(X[i] - np.array(exp))
        j = int(d.argmax())
        check(f"지문 {i}", d.max() <= TOL, f"최대 차이 {d.max():.3e} ({names[j]}) | log n_w 차이 {abs(logwc[i] - lw):.1e}, "
              f"log n_c 차이 {abs(lognc[i] - lc):.1e} | 단어 {len(naive_words(t))}개, 문자 {len(t)}, 토큰 수 {ntok[i].tolist()}")
        check(f"지문 {i} log n_w·log n_c·토큰 수", abs(logwc[i] - lw) <= TOL and abs(lognc[i] - lc) <= TOL
              and ntok[i].tolist() == [len(tl[k]) for k in HT.KEYS])
        log("    " + ", ".join(f"{n} {v:.4f}" for n, v in zip(names, X[i])))
        for k in ("glm", "gemma", "o200k"):
            log(f"    [{k}] 토큰 {[t[s:e] for _, s, e in tl[k]][:40]}")

    log(f"\n== B. tiktoken 구간이 text를 빈틈없이 덮는지 + 바이트 위치로 따로 계산한 구간과 같은지 (정확히) [{time.time() - T0:.1f}초]")
    for k in ("kimi", "o200k", "cl100k"):
        enc = toks[k]["obj"]
        for i, t in enumerate(TEXTS):
            ids, sp = HT.encode(toks[k], t)
            s, e = sp[:, 0], sp[:, 1]
            bts = [enc.decode_single_token_bytes(int(a)) for a in ids]
            cover = (len(ids) > 0 and s[0] == 0 and (np.diff(s) >= 0).all() and (e[:-1] == s[1:]).all() and e[-1] == len(t)
                     and (s <= e).all() and b"".join(bts) == t.encode("utf-8"))
            # 바이트 → 문자 위치 표
            b2c = []
            for ci, ch in enumerate(t):
                b2c += [ci] * len(ch.encode("utf-8"))
            bpos, ref = 0, []
            for b in bts:
                ref.append(b2c[bpos])
                bpos += len(b)
            same = list(map(int, s)) == ref
            check(f"{k} 지문 {i}", cover and same, f"토큰 {len(ids)}개, 덮음 {cover}, 바이트 위치 계산과 같음 {same}")

    log(f"\n== C. HF 구간 (참고, 기록만) [{time.time() - T0:.1f}초]")
    for k in ("glm", "qwen", "gemma"):
        for i, t in enumerate(TEXTS):
            ids, sp = HT.encode(toks[k], t)
            inr = bool(((sp[:, 0] >= 0) & (sp[:, 1] <= len(t)) & (sp[:, 0] <= sp[:, 1])).all())
            joined = "".join(t[a:b] for a, b in sp)
            gaps = int(sum(1 for j in range(1, len(sp)) if sp[j, 0] > sp[j - 1, 1]))
            log(f"  {k} 지문 {i}: 토큰 {len(ids)}개, 범위 안 {inr}, 구간 이은 문자열 = text {joined == t}, 빈틈 {gaps}곳, "
                f"왕복 decode == text {toks[k]['obj'].decode(ids.tolist(), skip_special_tokens=False) == t}")

    log(f"\n종합: {'모두 맞음' if ok_all else '틀린 항목 있음'} [{time.time() - T0:.1f}초]")
    if not ok_all:
        log(FAIL)
        sys.exit(2)
    log(DONE)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
