"""실험 12-H10 토큰화 공통 함수 (design.md 3.1~3.3). tokenize_train.py, unit_tok.py, (채택 시) 노트북이 같은 코드를 씁니다.

표준 라이브러리 + numpy + tokenizers + tiktoken만 씁니다(노트북에 그대로 복사할 수 있게). 인터넷을 쓰지 않고 파일만 읽습니다.
- load_tokenizers(dir): <dir>/<키>/<파일>에서 토크나이저 6개를 순서 KEYS = glm, qwen, gemma, kimi, o200k, cl100k로 올림.
  HF 셋: tokenizers.Tokenizer.from_file. tiktoken 셋: tiktoken.Encoding(name, pat_str(상수), load_tiktoken_bpe(파일), special_tokens={}).
  원격 코드(Kimi tokenization_kimi.py)는 받지도 실행하지도 않고 pat_str만 상수로 옮겼습니다.
- encode(tok, text) -> (ids, spans): HF는 encode(text, add_special_tokens=False)의 ids·offsets(문자 단위),
  tiktoken은 encode_ordinary(text) 뒤 decode_with_offsets의 시작 위치 s_i, 끝 e_i = s_{i+1}(마지막은 len(text)).
- tok_feats(texts, toks) -> X(n × 42), names, logwc, lognc, ntok (설계 3.3, 이름·순서 고정).
"""
import hashlib
import math
import os
import re

import numpy as np

KEYS = ["glm", "qwen", "gemma", "kimi", "o200k", "cl100k"]
FILES = {"glm": "tokenizer.json", "qwen": "tokenizer.json", "gemma": "tokenizer.json", "kimi": "tiktoken.model",
         "o200k": "o200k_base.tiktoken", "cl100k": "cl100k_base.tiktoken"}
SHA256 = {  # 설계 3.1 표 (R2a)
    "glm": "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
    "qwen": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "gemma": "7b512484de7440c449024ae8686cb8dbab12f2cf59bb53aaa89760cd6d86320a",
    "kimi": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
    "o200k": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    "cl100k": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
}
HF_KEYS = ("glm", "qwen", "gemma")

# moonshotai/Kimi-K3 @ c7945ea tokenization_kimi.py 54~63행 (읽기만 해서 옮김)
KIMI_PAT_STR = "|".join([
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])
# tiktoken 0.14.0 tiktoken_ext/openai_public.py o200k_base()·cl100k_base()에서 옮김
O200K_PAT_STR = "|".join([
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])
CL100K_PAT_STR = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
PAT_STR = {"kimi": KIMI_PAT_STR, "o200k": O200K_PAT_STR, "cl100k": CL100K_PAT_STR}
TT_NAME = {"kimi": "kimi_k3_file", "o200k": "o200k_base_file", "cl100k": "cl100k_base_file"}

WORD_RE = re.compile(r"[A-Za-z’']+")   # analysis_intra_org/features.py와 같음
PER_TOK = ["tpw", "cpt", "split2", "split3", "logid", "rare"]
FEAT_NAMES = [f"{f}_{k}" for k in KEYS for f in PER_TOK] + [f"clr_{k}" for k in KEYS]
assert len(FEAT_NAMES) == 42


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_tokenizers(d, check_sha=True):
    """d/<키>/<파일>에서 KEYS 순서로 올림. 반환 dict 키 → dict(key, kind 'hf'|'tt', obj, V, sha256, path).
    check_sha: 파일 sha256이 설계 3.1 표와 다르면 ValueError(R2a)."""
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe
    from tokenizers import Tokenizer
    toks = {}
    for k in KEYS:
        path = os.path.join(str(d), k, FILES[k])
        sha = sha256_file(path)
        if check_sha and sha != SHA256[k]:
            raise ValueError(f"R2a: {path} sha256 {sha} != 설계 {SHA256[k]}")
        if k in HF_KEYS:
            obj = Tokenizer.from_file(path)
            V = obj.get_vocab_size(with_added_tokens=False)
            kind = "hf"
        else:
            old = os.environ.get("TIKTOKEN_CACHE_DIR")
            os.environ["TIKTOKEN_CACHE_DIR"] = ""   # 로컬 파일을 캐시에 복사하지 않음
            try:
                ranks = load_tiktoken_bpe(path, expected_hash=SHA256[k])
            finally:
                if old is None:
                    del os.environ["TIKTOKEN_CACHE_DIR"]
                else:
                    os.environ["TIKTOKEN_CACHE_DIR"] = old
            obj = tiktoken.Encoding(TT_NAME[k], pat_str=PAT_STR[k], mergeable_ranks=ranks, special_tokens={})
            V = len(ranks)
            kind = "tt"
        toks[k] = dict(key=k, kind=kind, obj=obj, V=int(V), sha256=sha, path=path)
    return toks


def encode(tok, text):
    """반환 (ids int64 배열 n, spans int64 배열 n × 2 [s, e) 문자 단위)."""
    if tok["kind"] == "hf":
        enc = tok["obj"].encode(text, add_special_tokens=False)
        ids = np.asarray(enc.ids, dtype=np.int64)
        spans = np.asarray(enc.offsets, dtype=np.int64).reshape(-1, 2)
        return ids, spans
    ids_l = tok["obj"].encode_ordinary(text)
    ids = np.asarray(ids_l, dtype=np.int64)
    if not len(ids_l):
        return ids, np.zeros((0, 2), dtype=np.int64)
    _, starts = tok["obj"].decode_with_offsets(ids_l)
    s = np.asarray(starts, dtype=np.int64)
    e = np.append(s[1:], len(text))
    return ids, np.column_stack([s, e])


def word_spans(text):
    """WORD_RE 매치의 [a, b) 구간 (n_w × 2)."""
    return np.array([m.span() for m in WORD_RE.finditer(text)], dtype=np.int64).reshape(-1, 2)


def split_counts(spans, wsp):
    """단어마다 c(w) = #{i : s_i < b 그리고 e_i > a}. s_i ≤ e_i이고 a < b이므로 = #(s < b) − #(e ≤ a)."""
    if not len(wsp):
        return np.zeros(0, dtype=np.int64)
    s, e = np.sort(spans[:, 0]), np.sort(spans[:, 1])
    return np.searchsorted(s, wsp[:, 1], side="left") - np.searchsorted(e, wsp[:, 0], side="right")


def per_tok_feats(ids, spans, wsp, n_c, V):
    """토크나이저 하나, 지문 하나: [tpw, cpt, split2, split3, logid, rare]와 토큰 수 n_k."""
    n_k = len(ids)
    n_w = max(1, len(wsp))
    c = split_counts(spans, wsp)
    sp2 = float((c >= 2).mean()) if len(c) else 0.0
    sp3 = float((c >= 3).mean()) if len(c) else 0.0
    idf = ids.astype(np.float64)
    return [n_k / n_w, n_c / n_k, sp2, sp3, float(np.log1p(idf).mean()), float((idf >= V / 2).mean())], n_k


def tok_feats(texts, toks, id_counts=None):
    """설계 3.3. texts: 문자열 목록, toks: load_tokenizers 결과.
    반환 X(n × 42 float64, FEAT_NAMES 순서), names, logwc(log n_w, n_w ≥ 1), lognc(log n_c), ntok(n × 6 int64).
    id_counts: dict를 주면 키마다 train 토큰 id 출현 수(np.bincount)를 더해 둠(참고 점검용)."""
    n = len(texts)
    per = np.zeros((n, len(KEYS), len(PER_TOK)))
    ntok = np.zeros((n, len(KEYS)), dtype=np.int64)
    logwc, lognc = np.zeros(n), np.zeros(n)
    for i, t in enumerate(texts):
        wsp = word_spans(t)
        n_c = len(t)
        logwc[i], lognc[i] = math.log(max(1, len(wsp))), math.log(n_c)
        for j, k in enumerate(KEYS):
            ids, spans = encode(toks[k], t)
            per[i, j], ntok[i, j] = per_tok_feats(ids, spans, wsp, n_c, toks[k]["V"])
            if id_counts is not None and len(ids):
                bc = np.bincount(ids)
                cur = id_counts.get(k)
                if cur is None or len(cur) < len(bc):
                    cur = np.pad(cur if cur is not None else np.zeros(0, np.int64), (0, len(bc) - (0 if cur is None else len(cur))))
                cur[:len(bc)] += bc
                id_counts[k] = cur
    ln = np.log(ntok.astype(np.float64))
    clr = ln - ln.mean(1, keepdims=True)
    X = np.hstack([per.reshape(n, -1), clr])
    return X, list(FEAT_NAMES), logwc, lognc, ntok
