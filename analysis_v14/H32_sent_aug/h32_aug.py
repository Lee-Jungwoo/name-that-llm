"""실험 14-H32 증강 파일 만들기 (design.md 2장 규칙, 3.4 점검 A1~A7). 서버 CPU, 수 초. 외부 API 없음.

입력(읽기만): data/name-that-llm/train.csv, analysis_v4/oof_v4.npz (fold, y, prompt_id).
출력: out/v14/H32/aug/h32_aug.parquet (열 src_row, id, model, variant, text, n_sent_src, n_words, perm, start, L)
      out/v14/H32/aug/manifest.json (md5, 개수, 규칙)
규칙 (설계 2장 그대로):
  문장 경계 정규식 (?<=[.!?])(["”’')\\]]*)\\s+(?=["“‘(\\[]?[A-Z0-9]), 닫는 따옴표·괄호는 앞 문장에 붙임.
  경계 앞 문자가 "."이면, 앞 단어(끝 .!? 뗀 뒤 소문자)가 ① 약어 목록 ② 한 글자 ③ 안에 "."이 있음 -> 나누지 않음.
  끝이 [.!?] + 닫는 문자로 끝나지 않는 지문은 증강하지 않음.
  행마다 rng = np.random.default_rng([32, i]) (i = train.csv 행 번호). shuf 먼저(n ≥ 2, 순열이 항등이거나 텍스트가 원문과 같으면
  다시 뽑음, 최대 20번), crop 다음(L ∈ [⌈n/2⌉, n − 1], 남은 단어 수 ≥ 36인 (L, start); 가능한 L을 고르게, 그 L의 가능한 start를 고르게).
대회 지문 원문은 로그에 쓰지 않습니다. --show는 무작위 5행(rng 3232)의 문장 경계를 화면에만 보여 줍니다(앞·뒤 세 단어씩).
사용: .venv/bin/python -I analysis_v14/H32_sent_aug/h32_aug.py > analysis_v14/H32_sent_aug/logs/h32_aug.log
      .venv/bin/python -I analysis_v14/H32_sent_aug/h32_aug.py --show   (화면만, 로그에 넣지 않음)
끝 표시 "== H32 AUG DONE ==", 실패 "== H32 AUG FAIL ==".
"""
import collections
import hashlib
import io
import json
import math
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/name-that-llm/train.csv"
FOLD_REF = ROOT / "analysis_v4/oof_v4.npz"
OUT = ROOT / "out/v14/H32/aug"
PARQ, MANI = OUT / "h32_aug.parquet", OUT / "manifest.json"

BOUND = re.compile(r"(?<=[.!?])([\"”’')\]]*)\s+(?=[\"“‘(\[]?[A-Z0-9])")
END_OK = re.compile(r"[.!?][\"”’')\]]*$")
ABBR = set("mr mrs ms dr st vs etc e.g i.e u.s jr sr prof no fig approx inc ltd co mt a.m p.m".split())
MIN_WORDS = 36
MAX_TRIES = 20
SEED = 32
# 설계 2.1·2.3 (S2 계산) — A2에서 비교
EXP_NSENT = {1: 44, 2: 302, 3: 501, 4: 467, 5: 439, 6: 353, "7+": 593}
EXP = dict(shuf=2654, crop=2288, total=7641, f0_orig=2159, f0_h32=6103, f0_h32sh=4281, h32_f1_4=[6114, 6126, 6120, 6101])
EXP_MULT = {"gpt-5.5": 2.740, "gemini-3.1-pro-preview": 2.907}


def split_sentences(text):
    """설계 2.1. 반환: 문장 목록 (" ".join == 원문이어야 함; A1)."""
    out, last = [], 0
    for m in BOUND.finditer(text):
        dot = m.start() - 1  # lookbehind가 본 [.!?]
        if text[dot] == ".":
            word = text[last:m.start()].split()[-1] if text[last:m.start()].split() else ""
            w = word.rstrip(".!?").lower()
            if w in ABBR or len(w) == 1 or "." in w:
                continue
        out.append(text[last:m.end(1)])
        last = m.end()
    out.append(text[last:])
    return out


def shuf_draw(rng, sents):
    """설계 2.2 shuf: n ≥ 2이면 순열을 뽑아 이음. 항등이거나 원문과 같으면 다시(최대 20번). 반환 (text, perm) 또는 None."""
    n = len(sents)
    orig = " ".join(sents)
    if n >= 2:
        for _ in range(MAX_TRIES):
            p = rng.permutation(n)
            if (p == np.arange(n)).all():
                continue
            t = " ".join(sents[j] for j in p)
            if t == orig:
                continue
            return t, p
    return None


def shuf_eval_text(text, i, seed=3232):
    """설계 4장 기제 ③: 검증 지문의 섞은 판 (rng [3232, i], shuf 규칙). 섞을 수 없는 행(끝 문장부호 규칙 포함)은 원본 그대로.
    반환 (text, 섞였는지)."""
    if not END_OK.search(text):
        return text, False
    r = shuf_draw(np.random.default_rng([seed, i]), split_sentences(text))
    return (text, False) if r is None else (r[0], True)


def make_variants(i, sents, nw_src):
    """행 i의 shuf·crop (설계 2.2). 반환: dict(shuf=(text, perm) 또는 None, crop=(text, start, L) 또는 None)."""
    rng = np.random.default_rng([SEED, i])
    n = len(sents)
    res = dict(shuf=shuf_draw(rng, sents), crop=None)
    wc = [len(s.split()) for s in sents]
    cand = {}
    for L in range(math.ceil(n / 2), n):
        st = [s for s in range(0, n - L + 1) if sum(wc[s:s + L]) >= MIN_WORDS]
        if st:
            cand[L] = st
    if cand:
        Ls = sorted(cand)
        L = Ls[int(rng.integers(len(Ls)))]
        st = cand[L]
        s = st[int(rng.integers(len(st)))]
        res["crop"] = (" ".join(sents[s:s + L]), s, L)
    return res


def build(train):
    rows, nsent, skipped_end = [], [], []
    a1_bad = 0
    for i, t in enumerate(train.text.values):
        sents = split_sentences(t)
        nsent.append(len(sents))
        if " ".join(sents) != t:
            a1_bad += 1
        if not END_OK.search(t):
            skipped_end.append(i)
            continue
        nw = len(t.split())
        v = make_variants(i, sents, nw)
        if v["shuf"] is not None:
            rows.append(dict(src_row=i, id=str(train.id.values[i]), model=train.model.values[i], variant="shuf", text=v["shuf"][0],
                             n_sent_src=len(sents), n_words=len(v["shuf"][0].split()), perm=" ".join(map(str, v["shuf"][1])), start=-1, L=-1))
        if v["crop"] is not None:
            rows.append(dict(src_row=i, id=str(train.id.values[i]), model=train.model.values[i], variant="crop", text=v["crop"][0],
                             n_sent_src=len(sents), n_words=len(v["crop"][0].split()), perm="", start=v["crop"][1], L=v["crop"][2]))
    df = pd.DataFrame(rows, columns=["src_row", "id", "model", "variant", "text", "n_sent_src", "n_words", "perm", "start", "L"])
    df = df.astype(dict(src_row="int64", n_sent_src="int64", n_words="int64", start="int64", L="int64"))
    return df, np.array(nsent), a1_bad, skipped_end


def parquet_bytes(df):
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, engine="pyarrow", compression="zstd")
    return buf.getvalue()


def show(train, df):
    """무작위 5행(rng 3232)의 원문·shuf·crop 문장 경계 (화면만). 문장마다 앞 세 단어 … 뒤 세 단어."""
    rng = np.random.default_rng(3232)
    pick = rng.choice(len(train), 5, replace=False)
    for i in pick:
        s = split_sentences(train.text.values[i])
        print(f"--- 행 {i} ({train.model.values[i]}), 문장 {len(s)}개")
        for j, x in enumerate(s):
            w = x.split()
            print(f"   [{j}] {' '.join(w[:3])} … {' '.join(w[-3:])}  ({len(w)}단어)")
        for _, r in df[df.src_row == i].iterrows():
            ss = split_sentences(r.text)
            print(f"   {r.variant}: perm [{r.perm}] start {r.start} L {r.L} -> " + " | ".join(
                f"{' '.join(x.split()[:2])}…{x.split()[-1]}" for x in ss))


def main():
    train = pd.read_csv(TRAIN)
    train["text"] = train["text"].astype(str)
    z = np.load(FOLD_REF, allow_pickle=True)
    labels = list(z["labels"])
    y = train.model.map({l: k for k, l in enumerate(labels)}).values
    assert (z["y"] == y).all() and (z["prompt_id"] == train.prompt_id.values).all(), "oof_v4 y/prompt_id ≠ train.csv"
    fold = z["fold"]
    df, nsent, a1_bad, skipped_end = build(train)
    if "--show" in sys.argv:
        show(train, df)
        return
    ok = {}
    print(f"train {len(train):,}행 | 학습 fold = analysis_v4/oof_v4.npz fold, fold별 행 수 {np.bincount(fold).tolist()}")
    # A1
    ok["A1"] = a1_bad == 0
    print(f"A1 문장 분리 뒤 ' '.join = 원문: 다른 행 {a1_bad} -> {'같음' if ok['A1'] else '다름'}")
    # 문장 수 분포 (설계 2.1)
    dist = collections.Counter(min(int(n), 7) for n in nsent)
    got = {k: dist.get(k if k != "7+" else 7, 0) for k in EXP_NSENT}
    print(f"문장 수 분포 (1·2·…·6·7+): {got} | 설계 {EXP_NSENT} -> {'같음' if got == EXP_NSENT else '다름'} | 최대 {nsent.max()}, 평균 {nsent.mean():.2f}, 중앙 {np.median(nsent):.0f}")
    print(f"끝이 [.!?]+닫는 문자로 끝나지 않아 증강하지 않은 행: {len(skipped_end)}개 (행 번호 {skipped_end}, 문장 수 {[int(nsent[i]) for i in skipped_end]})")
    # A2
    n_sh, n_cr = int((df.variant == "shuf").sum()), int((df.variant == "crop").sum())
    tr = {k: np.where(fold != k)[0] for k in range(5)}
    cnt = {}
    for k in range(5):
        m = df.src_row.isin(tr[k])
        cnt[k] = dict(orig=len(tr[k]), h32=len(tr[k]) + int(m.sum()), h32sh=len(tr[k]) + int((m & (df.variant == "shuf")).sum()))
    a2 = dict(shuf=n_sh, crop=n_cr, total=len(train) + len(df), f0_orig=cnt[0]["orig"], f0_h32=cnt[0]["h32"], f0_h32sh=cnt[0]["h32sh"],
              h32_f1_4=[cnt[k]["h32"] for k in range(1, 5)])
    mult = {}
    for l in labels:
        no = int((train.model == l).sum())
        mult[l] = (no + int((df.model == l).sum())) / no
    lo_l, hi_l = min(mult, key=mult.get), max(mult, key=mult.get)
    ok["A2"] = a2 == EXP and lo_l == "gpt-5.5" and hi_l == "gemini-3.1-pro-preview" and round(mult[lo_l], 3) == 2.740 and round(mult[hi_l], 3) == 2.907
    print(f"A2 개수: shuf {n_sh:,} ({n_sh / len(train):.1%}) | crop {n_cr:,} ({n_cr / len(train):.1%}) | 원본 + 변형 {a2['total']:,} "
          f"({a2['total'] / len(train):.2f}배)")
    print(f"   fold 0 학습: 원본 {a2['f0_orig']:,} / H32 {a2['f0_h32']:,} / H32sh {a2['f0_h32sh']:,} | fold 1~4 학습 H32 {a2['h32_f1_4']} "
          f"| fold별 원본 학습 {[cnt[k]['orig'] for k in range(5)]}, H32sh {[cnt[k]['h32sh'] for k in range(5)]}")
    print(f"   라벨별 배수 최소 {mult[lo_l]:.3f} ({lo_l}) ~ 최대 {mult[hi_l]:.3f} ({hi_l}) | 전체: " + ", ".join(f"{l} {v:.3f}" for l, v in mult.items()))
    print(f"   설계 2.3: {EXP}, 배수 {EXP_MULT} -> {'같음' if ok['A2'] else '다름 (S2에 알림)'}")
    # A3
    src = train.text.values
    bad3 = []
    for r in df.itertuples():
        o = src[r.src_row]
        if r.variant == "shuf":
            good = sorted(r.text.split()) == sorted(o.split()) and r.text != o and r.n_words == len(o.split())
        else:
            good = r.text in o and MIN_WORDS <= r.n_words < len(o.split()) and r.n_words == len(r.text.split())
        if not good:
            bad3.append((r.src_row, r.variant))
    ok["A3"] = not bad3
    print(f"A3 shuf 단어 다중집합 = 원문, 텍스트 ≠ 원문 | crop 원문의 부분 문자열, 36 ≤ 단어 수 < 원문: 어긋난 행 {len(bad3)} {bad3[:5]} -> {'모두 참' if ok['A3'] else '거짓'}"
          f" | crop 단어 수 최소 {df[df.variant == 'crop'].n_words.min()}, 원문 대비 평균 {(df[df.variant == 'crop'].n_words.values / np.array([len(src[i].split()) for i in df[df.variant == 'crop'].src_row])).mean():.3f}")
    # A4 (fold k 학습에 붙일 변형 = src_row가 fold k 학습 행인 것만 -> 검증 행과 겹침 0)
    leak = {}
    for k in range(5):
        sel = df[df.src_row.isin(tr[k])]
        leak[k] = int(np.isin(sel.src_row.values, np.where(fold == k)[0]).sum())
    ok["A4"] = all(v == 0 for v in leak.values())
    print(f"A4 누수: fold k 학습에 쓰는 변형 중 src_row가 fold k 검증 행인 것 {leak} -> {'0건' if ok['A4'] else '있음'}")
    # A5
    marks = ["—", "“", "”", "‘", "’", ";", ":"]
    bad5 = [r.src_row for r in df[df.variant == "shuf"].itertuples() if any(r.text.count(c) != src[r.src_row].count(c) for c in marks)]
    ok["A5"] = not bad5
    print(f"A5 shuf의 em dash·둥근 따옴표·;·: 개수 = 원문: 어긋난 행 {len(bad5)} -> {'같음' if ok['A5'] else '다름'}")
    # A6
    tset = set(src)
    same_orig = int(df.text.isin(tset).sum())
    dup = int(df.text.duplicated().sum())
    ok["A6"] = same_orig == 0 and dup == 0
    print(f"A6 변형 = train 원문인 것 {same_orig}, 변형끼리 중복 {dup} -> {'0건' if ok['A6'] else '있음'}")
    # A7
    b1 = parquet_bytes(df)
    df2, *_ = build(train)
    b2 = parquet_bytes(df2)
    h1, h2 = hashlib.md5(b1).hexdigest(), hashlib.md5(b2).hexdigest()
    ok["A7"] = h1 == h2 and df.equals(df2)
    print(f"A7 같은 코드 두 번: parquet md5 {h1} / {h2} -> {'같음' if ok['A7'] else '다름'}")
    # 저장
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = PARQ.with_suffix(".tmp")
    tmp.write_bytes(b1)
    tmp.replace(PARQ)
    md5_file = hashlib.md5(PARQ.read_bytes()).hexdigest()
    assert md5_file == h1
    back = pd.read_parquet(PARQ)
    assert back.equals(df), "다시 읽은 parquet이 다름"
    man = dict(file="h32_aug.parquet", md5=md5_file, rows=len(df), shuf=n_sh, crop=n_cr, total_with_orig=a2["total"],
               fold_train_counts={str(k): v for k, v in cnt.items()}, label_mult=mult, not_augmented_end_rows=skipped_end,
               sent_count_dist={str(k): v for k, v in got.items()}, checks={k: bool(v) for k, v in ok.items()},
               rule=dict(boundary=BOUND.pattern, end_ok=END_OK.pattern, abbr=sorted(ABBR), min_words=MIN_WORDS, max_tries=MAX_TRIES,
                         rng="np.random.default_rng([32, i]), shuf then crop", fold_ref="analysis_v4/oof_v4.npz"),
               pandas=pd.__version__, pyarrow=__import__("pyarrow").__version__, numpy=np.__version__)
    MANI.write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"저장: {PARQ.relative_to(ROOT)} ({PARQ.stat().st_size:,}B, md5 {md5_file}), {MANI.relative_to(ROOT)}")
    print("점검:", {k: ("참" if v else "거짓") for k, v in ok.items()})
    if not all(ok.values()):
        print("== H32 AUG FAIL == 점검 거짓:", [k for k, v in ok.items() if not v])
        sys.exit(1)
    print("== H32 AUG DONE ==")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("== H32 AUG FAIL ==")
        sys.exit(1)
