"""실험 12-H10 토큰화 (design.md 3.1~3.3, 재현 점검 R2a·R2b·R2c, 5.1 id-빈도 점검, 6장 토큰화 표). CPU, out/v11/H4/smoke/venv.

- 지문: data/train.csv(없으면 data/name-that-llm/train.csv)의 text를 analysis_v10/oof_v10.npz ids 순서로. 정규화·소문자화 없음.
- R2a: 토크나이저 파일 6개 sha256 = 설계 3.1 표 (h10tok.load_tokenizers가 다시 계산).
- R2b: o200k·cl100k 파일로 만든 Encoding vs tiktoken.get_encoding(이름)의 encode_ordinary ids, train 2,699개 전부 (인터넷, 캐시 out/v12/H10/.tiktoken_cache).
- R2c: 왕복 decode(encode(text)) == text 지문 수 (tiktoken 3개·glm·qwen은 2,699/2,699 기대, gemma는 기록만).
- 토크나이저마다 V_k, 총 토큰 수, 평균 tpw, id와 train 출현 빈도의 Spearman ρ(출현한 서로 다른 id마다), 인코딩 시간.
- 피처: h10tok.tok_feats → out/v12/H10/tok_feats.npz (ids, X 2,699 × 42 float64, names, logwc, lognc, ntok 2,699 × 6, tok_meta, keys).
끝 표시 '### H10 토큰화 끝' / 실패 '### H10 토큰화 실패'.
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v12/H10_tok_eff/tokenize_train.py [--out out/v12/H10/tok_feats.npz]
"""
import argparse
import csv
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import h10tok as HT  # noqa: E402

DONE, FAIL = "### H10 토큰화 끝", "### H10 토큰화 실패"
TOKDIR = ROOT / "out/v12/H10/tokenizers"
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{time.time() - T0:.1f}초]"


def tf(v):
    return "맞음" if v else "틀림"


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def rankdata(a):
    """평균 순위(동점은 평균), numpy만."""
    a = np.asarray(a, dtype=np.float64)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    sa = a[o]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))


def load_texts():
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    ids = np.asarray(v10["ids"]).astype(str)
    p = next(q for q in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if q.exists())
    csv.field_size_limit(1 << 30)
    with open(p, newline="", encoding="utf-8") as f:
        rows = {r["id"]: r["text"] for r in csv.DictReader(f)}
    assert len(rows) == len(ids) and set(rows) == set(ids), "train.csv ids와 oof_v10 ids가 다릅니다."
    return ids, [rows[i] for i in ids], p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "out/v12/H10/tok_feats.npz"))
    args = ap.parse_args()
    os.environ["TIKTOKEN_CACHE_DIR"] = str(ROOT / "out/v12/H10/.tiktoken_cache")
    import tiktoken
    import tokenizers
    log(f"== 0. 입력 {el()}")
    ids, texts, csvp = load_texts()
    N = len(ids)
    log(f"  text: {csvp.relative_to(ROOT)} → analysis_v10/oof_v10.npz ids 순서, 지문 {N}개, 문자 수 합 {sum(map(len, texts)):,}")
    log(f"  python {sys.version.split()[0]}, numpy {np.__version__}, tokenizers {tokenizers.__version__}, tiktoken {tiktoken.__version__} | "
        f"TIKTOKEN_CACHE_DIR {os.environ['TIKTOKEN_CACHE_DIR']}")

    # ------------------------------------------------------------ R2a
    log(f"\n== 1. 토크나이저 올리기 (파일만, 인터넷 없음)와 R2a {el()}")
    man = json.loads((TOKDIR / "manifest.json").read_text(encoding="utf-8"))
    t = time.time()
    toks = HT.load_tokenizers(TOKDIR, check_sha=False)
    log(f"  올리기 {time.time() - t:.1f}초, 최대 RSS {rss_gb():.2f}GB")
    ok2a = True
    for k in HT.KEYS:
        m = next(r for r in man["files"] if r["key"] == k)
        same = toks[k]["sha256"] == HT.SHA256[k] == m["sha256"]
        ok2a &= same
        log(f"  R2a {k:6s} {toks[k]['kind']} V_k {toks[k]['V']:,} | sha256 {toks[k]['sha256']} | 설계 3.1 표·manifest와 "
            f"{'같음' if same else '다름'} | {m['url']} ({m['fetched_at']})")
    log(f"  R2a -> {tf(ok2a)}")
    if not ok2a:
        log(f"{FAIL}: 재현 점검 R2a 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ 토크나이저별 인코딩, R2c, 통계
    log(f"\n== 2. 토크나이저별 인코딩, 왕복(R2c), 통계 {el()}")
    n_w = np.array([max(1, len(HT.word_spans(s))) for s in texts])
    ENC = {}
    stats = {}
    ok2c = True
    for k in HT.KEYS:
        t = time.time()
        enc = [HT.encode(toks[k], s) for s in texts]
        sec = time.time() - t
        ENC[k] = enc
        if toks[k]["kind"] == "hf":
            rt = sum(toks[k]["obj"].decode(e[0].tolist(), skip_special_tokens=False) == s for e, s in zip(enc, texts))
        else:
            rt = sum(toks[k]["obj"].decode(e[0].tolist()) == s for e, s in zip(enc, texts))
        nk = np.array([len(e[0]) for e in enc])
        allids = np.concatenate([e[0] for e in enc])
        cnt = np.bincount(allids)
        seen = np.nonzero(cnt)[0]
        rho = spearman(seen, cnt[seen])
        nover = int((allids >= toks[k]["V"]).sum())
        stats[k] = dict(V=toks[k]["V"], ntok_total=int(nk.sum()), tpw_mean=float((nk / n_w).mean()), sec=sec, roundtrip=int(rt),
                        rho_id_freq=rho, distinct=int(len(seen)), over_V=nover)
        need = k != "gemma"
        if need:
            ok2c &= rt == N
        log(f"  {k:6s} V_k {toks[k]['V']:>7,} | 총 토큰 {nk.sum():>8,} | 평균 tpw {(nk / n_w).mean():.4f} | 토큰 수 최소 {nk.min()} 최대 {nk.max()} | "
            f"서로 다른 id {len(seen):,} | id ≥ V_k 토큰 {nover} | id–출현 빈도 Spearman ρ {rho:+.4f} | 인코딩 {sec:.1f}초 | "
            f"왕복 같음 {rt}/{N}{'' if need else ' (기록만)'}")
    log(f"  R2c (tiktoken 3개·glm·qwen 2,699/2,699) -> {tf(ok2c)} | 최대 RSS {rss_gb():.2f}GB")

    # ------------------------------------------------------------ R2b
    log(f"\n== 3. R2b: 파일로 만든 Encoding vs tiktoken.get_encoding(이름)의 encode_ordinary ids, {N}개 전부 {el()}")
    ok2b = True
    for k, nm in (("o200k", "o200k_base"), ("cl100k", "cl100k_base")):
        t = time.time()
        ref = tiktoken.get_encoding(nm)
        ndiff = sum(ref.encode_ordinary(s) != ENC[k][i][0].tolist() for i, s in enumerate(texts))
        ok2b &= ndiff == 0
        log(f"  {k}: get_encoding('{nm}') (n_vocab {ref.n_vocab}) vs 파일 Encoding: ids가 다른 지문 {ndiff}/{N} ({time.time() - t:.1f}초) "
            f"-> {tf(ndiff == 0)}")
    log(f"  R2b -> {tf(ok2b)}")

    # ------------------------------------------------------------ 피처
    log(f"\n== 4. 피처 42개 (h10tok.tok_feats) {el()}")
    t = time.time()
    X, names, logwc, lognc, ntok = HT.tok_feats(texts, toks)
    sec = time.time() - t
    same_n = all((ntok[:, j] == np.array([len(e[0]) for e in ENC[k]])).all() for j, k in enumerate(HT.KEYS))
    fin = bool(np.isfinite(X).all())
    ok7 = X.shape == (N, 42) and fin and same_n
    log(f"  tok_feats {sec:.1f}초 | 모양 {X.shape}, 모두 유한값 {fin}, 토큰 수 = 2절 인코딩 {same_n} -> {tf(ok7)} | 최대 RSS {rss_gb():.2f}GB")
    log(f"  log n_w 평균 {logwc.mean():.4f} (n_w {np.exp(logwc).min():.0f}~{np.exp(logwc).max():.0f}), log n_c 평균 {lognc.mean():.4f}")
    log("  피처 42개: 이름, 평균, 표준편차, 최소, 최대")
    for j, nm in enumerate(names):
        log(f"    {j + 1:2d} {nm:14s} {X[:, j].mean():+10.5f} {X[:, j].std():9.5f} {X[:, j].min():+10.5f} {X[:, j].max():+10.5f}")

    meta = {k: dict(V=toks[k]["V"], sha256=toks[k]["sha256"], kind=toks[k]["kind"], file=HT.FILES[k], **{
        kk: stats[k][kk] for kk in ("ntok_total", "tpw_mean", "sec", "roundtrip", "rho_id_freq", "distinct")}) for k in HT.KEYS}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=ids, X=X.astype(np.float64), names=np.array(names), logwc=logwc, lognc=lognc, ntok=ntok,
                        tok_meta=np.array(json.dumps(meta, ensure_ascii=False)), keys=np.array(HT.KEYS))
    log(f"  저장 {out} (ids, X, names, logwc, lognc, ntok, tok_meta, keys)")

    ok = ok2a and ok2b and ok2c and ok7
    log(f"\n== 요약: R2a {tf(ok2a)}, R2b {tf(ok2b)}, R2c {tf(ok2c)}, 피처 모양·유한값 {tf(ok7)} | 전체 {time.time() - T0:.1f}초, "
        f"최대 RSS {rss_gb():.2f}GB")
    if not ok:
        log(f"{FAIL}: 재현 점검 어긋남")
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
