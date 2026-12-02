"""실험 14-H15 문자 LM 단계 (design.md 3.1 ~ 3.7절, 5.1·5.2절, 6.3절 R6·R7·R8). CPU만.

하위 명령:
  selftest : R8(데이터), 알파벳, R7 (i) 확률 합 = 1 (라벨 3개 × 문맥 100개, 차수 1 ~ 6), (ii) 풀 200행 n = 3(·참고 n = 6) LM을
             사전 기반 직접 구현과 비교, (iii) 같은 입력 두 번 = 같은 점수; 가장 큰 라벨의 시간·최대 RSS;
             줄인 경로(라벨마다 300행 LM) build → build_s → calib (R6) -> out/v14/H15/selftest/
  build    : 알파벳 -> 18라벨 LM(차수 1 ~ 7 표 한 번, n 4·5·6·7 조립) -> train 2,699행 점수 -> out/v14/H15/lm_scores.npz (S_n4 ~ S_n7)
  build_s  : H15s (라벨마다 prompt_canon 80%, rng 1) n 6 -> lm_scores.npz에 S_n6_s 추가
  calib    : 3.4절 보정 LR 5 fold (+ H15s·H15r·n 변형) -> out/v14/H15/ntl_charlm_v14h15_oof.npz, R6

끝 표시 "### H15 <단계> 끝", 실패 표시 "### H15 실패". 지문 원문은 출력하지 않습니다.
사용: .venv/bin/python -I -W ignore analysis_v14/H15_charlm/h15_lm.py <selftest|build|build_s|calib> [--out DIR]
"""
import argparse
import gc
import json
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE))
import charlm as C  # noqa: E402

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
ORDERS = (4, 5, 6, 7)
N_MAIN = 6
S_FRAC, S_SEED = 0.8, 1          # 3.7절
LR_C, LR_ITER = 1.0, 3000        # 3.4절
# R8 기대값 (설계 3.1절, 6.3절)
R8_REF = dict(rows_lm=230950, dropped=86, rows_before=231036, labels=18,
              min_label=("gemini-3.7-flash", 3541, 2.65), max_label=("gemini-3.8-flash", 23542, 17.07), chars_before_M=171.5)
FAIL = "### H15 실패"
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def update_stats(out, stage, d):
    p = out / "lm_stats.json"
    js = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    js[stage] = d
    p.write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


# ---------------------------------------------------------------- 데이터 (3.1절, R8)
def load_data():
    from common import load_pool, load_train, norm
    t = time.time()
    pool = load_pool(columns=("text", "model", "match_weight", "prompt_group", "prompt_canon"))
    train = load_train()
    pool["text"] = pool.text.astype(str)
    nch = pool.text.str.len()
    lab_rows = pool.model.value_counts()
    lab_chars = nch.groupby(pool.model).sum()
    tail = pool.prompt_group.fillna("").astype(str).str.split(":").str[-1]
    drop = tail.isin(set(train.prompt_id.astype(str))).values
    lm = pool[~drop].reset_index(drop=True)
    tr_norm = set(train.text.astype(str).map(norm))
    dup = int(lm.text.map(norm).isin(tr_norm).sum())
    info = dict(rows_before=len(pool), chars_before=int(nch.sum()), dropped=int(drop.sum()), rows_lm=len(lm),
                chars_lm=int(lm.text.str.len().sum()), train_norm_dup=dup, labels=int(lm.model.nunique()),
                labels_ok=bool(set(lm.model) == set(LABELS)),
                by_label_before={m: dict(rows=int(lab_rows[m]), chars=int(lab_chars[m])) for m in LABELS},
                dropped_by_label={m: int(v) for m, v in pool.model[drop].value_counts().items()},
                by_label_lm={m: dict(rows=int((lm.model == m).sum()), chars=int(lm.text[lm.model == m].str.len().sum())) for m in LABELS},
                sec=round(time.time() - t, 1))
    mn = min(LABELS, key=lambda m: info["by_label_before"][m]["rows"])
    mx = max(LABELS, key=lambda m: info["by_label_before"][m]["rows"])
    got = dict(rows_lm=info["rows_lm"], dropped=info["dropped"], rows_before=info["rows_before"], labels=info["labels"],
               min_label=(mn, info["by_label_before"][mn]["rows"], round(info["by_label_before"][mn]["chars"] / 1e6, 2)),
               max_label=(mx, info["by_label_before"][mx]["rows"], round(info["by_label_before"][mx]["chars"] / 1e6, 2)),
               chars_before_M=round(info["chars_before"] / 1e6, 1))
    r8 = got == R8_REF and dup == 0 and info["labels_ok"]
    info.update(R8=bool(r8), R8_got=got)
    log(f"== 데이터 (3.1절) {el()}")
    log(f"  풀(load_pool: 라벨 18개, train 정규화 중복 제외) {info['rows_before']:,}행 {info['chars_before'] / 1e6:.2f}M자 -> "
        f"train 프롬프트 id 행 {info['dropped']}개 제외 -> LM 학습 {info['rows_lm']:,}행 {info['chars_lm'] / 1e6:.2f}M자 | 라벨 {info['labels']}개 | "
        f"train 정규화 텍스트 중복 {dup} | 읽기 {info['sec']}초")
    log("  라벨별 (뺀 행 수 전 행 / 문자 -> LM 행 / 문자, 뺀 행): " + "; ".join(
        f"{m} {info['by_label_before'][m]['rows']:,}/{info['by_label_before'][m]['chars'] / 1e6:.2f}M -> "
        f"{info['by_label_lm'][m]['rows']:,}/{info['by_label_lm'][m]['chars'] / 1e6:.2f}M ({info['dropped_by_label'].get(m, 0)})" for m in LABELS))
    log(f"  R8 {got} (기대 {R8_REF}, 중복 0) -> {'맞음' if r8 else '틀림'}")
    y_tr = None
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    assert list(v4["labels"]) == LABELS and (v10["ids"] == train.id.values).all() and (v10["y"] == v4["y"]).all()
    y_tr = v4["y"]
    assert (train.model.map({m: i for i, m in enumerate(LABELS)}).values == y_tr).all()
    tr = dict(texts=train.text.astype(str).tolist(), ids=np.array(train.id.astype(str).tolist(), dtype=str), y=y_tr.astype(np.int64),
              fold=v4["fold"].astype(np.int64), pid=v4["prompt_id"])
    assert min(len(t) for t in tr["texts"]) > 0
    return lm, tr, info


def get_alphabet(lm, out):
    t = time.time()
    cnt = C.cp_counts(lm.text.tolist())
    alpha = C.make_alphabet(cnt)
    tot = int(cnt.sum())
    cov = float(cnt[alpha].sum() / tot)
    js = dict(alphabet=alpha, counts=[int(cnt[c]) for c in alpha], distinct=int((cnt > 0).sum()), total_chars=tot,
              top254_coverage=cov, oov_chars=int(tot - cnt[alpha].sum()), rule="빈도 많은 순, 같으면 코드포인트 작은 순; id = 순위 + 1, 나머지 255, BOS 0")
    (out / "alphabet.json").write_text(json.dumps(js, ensure_ascii=False, indent=0), encoding="utf-8")
    log(f"== 알파벳 (3.2절) {el()}: 서로 다른 문자 {js['distinct']}개, 상위 254개 출현 몫 {cov:.7f}, OOV 문자 {js['oov_chars']:,}개 / {tot:,} "
        f"| {out / 'alphabet.json'} | {time.time() - t:.0f}초")
    return C.make_lut(alpha), js


def s_subset(texts_canon):
    """3.7절: prompt_canon(빈 값은 행마다 따로) 80%를 default_rng(1)로 뽑은 행 마스크 (라벨마다 새 rng)."""
    pcn = texts_canon.fillna("").astype(str)
    nonempty = (pcn.str.strip() != "").values
    key = np.where(nonempty, pcn.values.astype(object), np.array([f"__row{i}" for i in range(len(pcn))], dtype=object))
    uniq = np.unique(key)
    pick = np.random.default_rng(S_SEED).choice(len(uniq), int(round(S_FRAC * len(uniq))), replace=False)
    return np.isin(key, uniq[pick]), len(uniq), len(pick)


def build_scores(lm, tr, lut, orders, subset_s=False, tag=""):
    """라벨 하나씩 LM을 만들고 train 점수만 남깁니다. 돌려주는 값: {n: S [N × 18]}, 라벨별 정보."""
    seq_t, pos_t, doc_t, lens_t = C.encode(tr["texts"], lut)
    N = len(tr["texts"])
    S = {n: np.zeros((N, len(LABELS))) for n in orders}
    infos = {}
    maxn = max(orders)
    for ci, lab in enumerate(LABELS):
        t = time.time()
        g = lm[lm.model == lab]
        extra = {}
        if subset_s:
            m, nu, npk = s_subset(g.prompt_canon)
            g = g[m]
            extra = dict(s_prompts=f"{npk}/{nu}")
        seq, pos, doc, lens = C.encode(g.text.tolist(), lut)
        t_enc = time.time() - t
        raw, cont, ginfo = C.count_tables(seq, pos, maxn)
        del seq, pos, doc, lens
        gc.collect()
        t_cnt = time.time() - t - t_enc
        li = dict(rows=len(g), chars=int(g.text.str.len().sum()), raw_grams={k: ginfo[k]["raw_grams"] for k in ginfo}, **extra)
        for n in orders:
            M = C.KNLM(raw, cont, n)
            S[n][:, ci] = M.score(seq_t, pos_t, doc_t, lens_t)
            li[f"n{n}"] = M.info()
            del M
        del raw, cont
        gc.collect()
        li.update(sec_encode=round(t_enc, 1), sec_count=round(t_cnt, 1), sec_total=round(time.time() - t, 1), maxrss_gb=round(rss_gb(), 3))
        infos[lab] = li
        log(f"  {tag}[{ci + 1:2d}/18] {lab}: {li['rows']:,}행 {li['chars'] / 1e6:.2f}M자{(' (' + extra['s_prompts'] + ' 프롬프트)') if extra else ''} | "
            f"gram 수(raw) " + " ".join(f"{k}:{v:,}" for k, v in li["raw_grams"].items())
            + f" | D(n{N_MAIN if N_MAIN in orders else orders[0]}) " + " ".join(
                f"{v['D']:.3f}" for v in li[f"n{N_MAIN if N_MAIN in orders else orders[0]}"].values())
            + f" | 세기 {t_cnt:.1f}초, 전체 {li['sec_total']}초, 최대 RSS {li['maxrss_gb']:.2f}GB {el()}")
    for n in orders:
        assert np.isfinite(S[n]).all() and (S[n] < 0).all(), f"S_n{n}에 이상한 값"
    return S, infos, lens_t


# ---------------------------------------------------------------- 보정 LR (3.4절)
def calib_oof(S, y, fold, pid, check=True):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = S - S.mean(1, keepdims=True)
    oof = np.zeros_like(X)
    its, leak = [], []
    for k in range(5):
        tr_, te = np.where(fold != k)[0], np.where(fold == k)[0]
        leak.append((int(np.isin(tr_, te).sum()), int((fold[tr_] == k).sum()), len(set(pid[tr_]) & set(pid[te]))))
        sc = StandardScaler().fit(X[tr_])
        m = LogisticRegression(C=LR_C, solver="lbfgs", max_iter=LR_ITER).fit(sc.transform(X[tr_]), y[tr_])
        assert list(m.classes_) == list(range(len(LABELS)))
        oof[te] = m.predict_log_proba(sc.transform(X[te]))
        its.append(int(m.n_iter_[0]))
    return oof, its, leak


def cmd_calib(out, scores_path, tag=""):
    from h1lib import best_t
    z = np.load(scores_path)
    y, fold, ids = z["y"], z["fold"], z["ids"]
    pid = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["prompt_id"]
    assert (np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)["ids"].astype(str) == ids.astype(str)).all()
    res, info = {}, {}
    r6 = True
    variants = [("oof", "S_n6"), ("oof_n4", "S_n4"), ("oof_n5", "S_n5"), ("oof_n7", "S_n7")] + ([("oof_s", "S_n6_s")] if "S_n6_s" in z.files else [])
    log(f"== 보정 LR (3.4절: 행마다 18개 평균 빼기 -> fold 밖 StandardScaler + LR(C {LR_C}, lbfgs, max_iter {LR_ITER})) {el()}")
    for key, sk in variants:
        t = time.time()
        oof, its, leak = calib_oof(z[sk].astype(np.float64), y, fold, pid)
        ok = all(a == 0 and b == 0 and c == 0 for a, b, c in leak)
        r6 &= ok
        res[key] = oof
        info[key] = dict(src=sk, n_iter=its, leak=leak, sec=round(time.time() - t, 1))
        log(f"  {key} <- {sk}: fold별 LR 반복 {its} (max_iter {LR_ITER}) | R6 누수 (학습 행 중 fold k 행, fold 값 k인 행, prompt_id 교집합) "
            f"{leak} -> {'맞음' if ok else '틀림'} | {time.time() - t:.1f}초")
    S6 = z["S_n6"].astype(np.float64)
    res["oof_r"] = 100.0 * (S6 - S6.mean(1, keepdims=True))   # H15r (3.5절): 보정 없는 원점수, 100문자당
    T = best_t(res["oof"], y)
    log(f"  oof_r = 100 · (S_n6 − 행 평균) (보정 없음) | T_H15 = best_t(oof, 전체 OOF) {T}")
    np.savez(out / "ntl_charlm_v14h15_oof.npz", **{k: v.astype(np.float32) for k, v in res.items()}, T=T, ids=ids, y=y, fold=fold)
    log(f"  저장: {out / 'ntl_charlm_v14h15_oof.npz'} 키 {sorted(res)} + T, ids, y, fold")
    update_stats(out, "calib" + tag, dict(info=info, T=T, R6=bool(r6), sec=round(time.time() - T0, 1), maxrss_gb=round(rss_gb(), 3)))
    return r6


def save_scores(out, S, lens, tr, key_fmt="S_n{}", extra_from=None):
    p = out / "lm_scores.npz"
    d = {}
    if p.exists():
        old = np.load(p)
        d = {k: old[k] for k in old.files}
        assert (d["ids"].astype(str) == tr["ids"]).all()
    for n, v in S.items():
        d[key_fmt.format(n)] = v
    d.update(nchar=lens, ids=tr["ids"], y=tr["y"], fold=tr["fold"])
    np.savez(p, **d)
    log(f"  저장: {p} 키 {sorted(d)}")


# ---------------------------------------------------------------- 단계
def cmd_build(out):
    lm, tr, dinfo = load_data()
    if not dinfo["R8"]:
        raise SystemExit(f"{FAIL}: R8 어긋남")
    lut, ajs = get_alphabet(lm, out)
    sel = out / "selftest/alphabet.json"
    if sel.exists():
        same = json.loads(sel.read_text(encoding="utf-8"))["alphabet"] == ajs["alphabet"]
        log(f"  selftest 알파벳과 같음: {same}")
    log(f"== 18라벨 LM (차수 1 ~ 7 표, n {ORDERS}) -> train {len(tr['texts'])}행 점수 {el()}")
    t = time.time()
    S, infos, lens = build_scores(lm, tr, lut, ORDERS)
    save_scores(out, S, lens, tr)
    update_stats(out, "build", dict(data=dinfo, labels=infos, sec=round(time.time() - T0, 1), lm_sec=round(time.time() - t, 1),
                                    maxrss_gb=round(rss_gb(), 3)))
    log(f"  train 글자 수 합 {int(lens.sum()):,}, 최소 {int(lens.min())}, 최대 {int(lens.max())} | 최대 RSS {rss_gb():.2f}GB")


def cmd_build_s(out):
    lm, tr, dinfo = load_data()
    if not dinfo["R8"]:
        raise SystemExit(f"{FAIL}: R8 어긋남")
    alpha = json.loads((out / "alphabet.json").read_text(encoding="utf-8"))["alphabet"]
    lut = C.make_lut(alpha)
    log(f"== H15s LM (라벨마다 prompt_canon {S_FRAC:.0%}, default_rng({S_SEED}) 라벨마다 새로; 알파벳은 H15와 같음, n {N_MAIN}) {el()}")
    t = time.time()
    S, infos, lens = build_scores(lm, tr, lut, (N_MAIN,), subset_s=True, tag="H15s ")
    save_scores(out, {N_MAIN: S[N_MAIN]}, lens, tr, key_fmt="S_n{}_s")
    update_stats(out, "build_s", dict(labels=infos, sec=round(time.time() - T0, 1), lm_sec=round(time.time() - t, 1), maxrss_gb=round(rss_gb(), 3)))


def cmd_selftest(out):
    so = out / "selftest"
    so.mkdir(parents=True, exist_ok=True)
    lm, tr, dinfo = load_data()
    lut, ajs = get_alphabet(lm, so)
    ok = dict(R8=dinfo["R8"])
    st = dict(data=dinfo)

    # R7 (i), (iii), 가장 큰 라벨 시간·RSS
    log(f"\n== R7 (i) Σ_w p(w|h) = 1 (라벨 3개 × 문맥 100개, 차수 1 ~ {N_MAIN}), (iii) 결정성 {el()}")
    seq_t, pos_t, doc_t, lens_t = C.encode(tr["texts"], lut)
    worst, r7i = 0.0, True
    rng = np.random.default_rng(0)
    big = {}
    for lab in ("gemini-3.7-flash", "glm-5.3", "gemini-3.8-flash"):
        t = time.time()
        r0 = rss_gb()
        g = lm[lm.model == lab]
        seq, pos, doc, lens = C.encode(g.text.tolist(), lut)
        raw, cont, gi = C.count_tables(seq, pos, C.MAXN)
        M = C.KNLM(raw, cont, N_MAIN)
        tb = time.time() - t
        sums = []
        for j in range(100):
            k = 1 + j % N_MAIN
            if k == 1:
                h = np.uint64(0)
            elif j % 4 != 3:               # 본 문맥 3/4
                cu = M.c[k][0]
                h = cu[rng.integers(len(cu))]
            else:                          # 무작위 문맥 1/4 (대부분 안 본 문맥 -> 낮은 차수로)
                h = np.uint64(0)
                for _ in range(k - 1):
                    h = (h << np.uint64(8)) | np.uint64(rng.integers(1, 256))
            keys = (np.uint64(h) << np.uint64(8)) | np.arange(256, dtype=np.uint64)
            sums.append(M.prob_keys(keys, order=k).sum())
        # 차수 n 전체 문맥(h 길이 n − 1)도 본 것 20개
        for _ in range(20):
            cu = M.c[N_MAIN][0]
            h = cu[rng.integers(len(cu))]
            sums.append(M.prob_keys((h << np.uint64(8)) | np.arange(256, dtype=np.uint64)).sum())
        e = float(np.max(np.abs(np.array(sums) - 1)))
        worst = max(worst, e)
        s1 = M.score(seq_t, pos_t, doc_t, lens_t)
        big[lab] = dict(rows=len(g), chars=int(lens.sum()), raw_grams={k: v["raw_grams"] for k, v in gi.items()}, n6=M.info(),
                        sec_build=round(tb, 1), maxrss_gb=round(rss_gb(), 3), rss_before_gb=round(r0, 3), max_abs_sum_err=e)
        log(f"  {lab}: {len(g):,}행 {int(lens.sum()) / 1e6:.2f}M자 | 표(차수 1 ~ 7) + LM n6 {tb:.1f}초, 최대 RSS {rss_gb():.2f}GB | "
            f"gram 수 " + " ".join(f"{k}:{v['raw_grams']:,}" for k, v in gi.items())
            + f" | D(n6) " + " ".join(f"{v['D']:.4f}" for v in M.info().values())
            + f" | 문맥 120개 max |Σp − 1| {e:.2e} | train 점수 평균 {s1.mean():.4f} nats/자")
        if lab == "gemini-3.7-flash":     # (iii) 같은 입력 두 번
            del raw, cont, M
            raw2, cont2, _ = C.count_tables(seq, pos, C.MAXN)
            M2 = C.KNLM(raw2, cont2, N_MAIN)
            s2 = M2.score(seq_t, pos_t, doc_t, lens_t)
            s3 = M2.score(seq_t, pos_t, doc_t, lens_t)
            d23 = float(max(np.abs(s1 - s2).max(), np.abs(s2 - s3).max()))
            ok["R7iii"] = d23 == 0.0
            log(f"  R7 (iii) {lab} 표 두 번 만들기·점수 두 번: 최대 절대 차이 {d23} (기대 0) -> {'맞음' if ok['R7iii'] else '틀림'}")
            del raw2, cont2, M2
        else:
            del raw, cont, M
        del seq, pos, doc, lens
        gc.collect()
    r7i = worst <= 1e-9
    ok["R7i"] = r7i
    log(f"  R7 (i) 최대 |Σ_w p(w|h) − 1| {worst:.3e} (허용 1e-9) -> {'맞음' if r7i else '틀림'}")
    st["R7_labels"] = big

    # R7 (ii)
    log(f"\n== R7 (ii) 풀 200행 작은 말뭉치: numpy LM vs 사전 기반 직접 구현, 문자별 ln p {el()}")
    idx = np.sort(np.random.default_rng(0).choice(len(lm), 200, replace=False))
    small = lm.text.values[idx].tolist()
    test = tr["texts"][:15] + lm.text.values[np.random.default_rng(1).choice(len(lm), 5, replace=False)].tolist()
    sq, ps, dc, ln = C.encode(small, lut)
    tq, tp, td, tl = C.encode(test, lut)
    ids_small = [list(sq[ps[dc == i]]) for i in range(len(small))]
    ids_test = [list(tq[tp[td == i]]) for i in range(len(test))]
    r7ii = {}
    for n in (3, 6):
        raw, cont, _ = C.count_tables(sq, ps, n)
        M = C.KNLM(raw, cont, n)
        mine = M.logp_chars(tq, tp)
        ref = C.dict_lm_logp(ids_small, ids_test, n)
        d = float(np.abs(mine - ref).max())
        r7ii[n] = d
        log(f"  n = {n}{' (판정)' if n == 3 else ' (참고)'}: 학습 {int(ln.sum()):,}자, 비교 {len(mine):,}자 | 문자별 ln p 최대 절대 차이 {d:.3e} "
            f"(허용 1e-9) | 평균 ln p {mine.mean():.4f} / {ref.mean():.4f}")
    ok["R7ii"] = r7ii[3] <= 1e-9 and r7ii[6] <= 1e-9
    log(f"  R7 (ii) -> {'맞음' if ok['R7ii'] else '틀림'}")
    st["R7ii"] = r7ii

    # 줄인 경로: 라벨마다 300행 -> build, build_s, calib
    log(f"\n== 줄인 경로 (라벨마다 300행, rng 0): build -> build_s -> calib (R6) -> {so} {el()}")
    pick = np.concatenate([np.sort(np.random.default_rng(0).choice(np.where(lm.model.values == m)[0], 300, replace=False)) for m in LABELS])
    lms = lm.iloc[pick].reset_index(drop=True)
    p = so / "lm_scores.npz"
    if p.exists():
        p.unlink()       # 이 세션이 만든 selftest 산출물만 지움
    S, _, lens = build_scores(lms, tr, lut, ORDERS, tag="small ")
    save_scores(so, S, lens, tr)
    S2, _, _ = build_scores(lms, tr, lut, (N_MAIN,), subset_s=True, tag="small H15s ")
    save_scores(so, {N_MAIN: S2[N_MAIN]}, lens, tr, key_fmt="S_n{}_s")
    ok["R6"] = cmd_calib(so, p, tag="_selftest")
    st.update(ok={k: bool(v) for k, v in ok.items()}, sec=round(time.time() - T0, 1), maxrss_gb=round(rss_gb(), 3))
    update_stats(out, "selftest", st)
    log(f"\n== selftest 판정: " + ", ".join(f"{k} {'맞음' if v else '틀림'}" for k, v in ok.items()) + f" | 최대 RSS {rss_gb():.2f}GB {el()}")
    if not all(ok.values()):
        raise SystemExit(f"{FAIL}: selftest 점검 어긋남")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "build", "build_s", "calib"])
    ap.add_argument("--out", default=str(ROOT / "out/v14/H15"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"### H15 {a.cmd} 시작 {time.strftime('%F %T')} | numpy {np.__version__}")
    if a.cmd == "selftest":
        cmd_selftest(out)
    elif a.cmd == "build":
        cmd_build(out)
    elif a.cmd == "build_s":
        cmd_build_s(out)
    else:
        if not cmd_calib(out, out / "lm_scores.npz"):
            raise SystemExit(f"{FAIL}: R6 어긋남")
    log(f"최대 RSS {rss_gb():.2f}GB")
    log(f"### H15 {a.cmd} 끝 {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code not in (None, 0):
            print(e.code if isinstance(e.code, str) else FAIL, flush=True)
            if isinstance(e.code, str) and not e.code.startswith(FAIL):
                print(FAIL, flush=True)
            sys.exit(2)
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
