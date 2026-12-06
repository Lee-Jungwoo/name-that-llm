"""v15-H10 특징 → LR OOF 후보 npz·대리 확률·쌍 AUC (design.md 2.4·2.5·5장 (i)). CPU, 모델 없음.

  0. 커널 출력 확인: h10_report.json, famlm_<모델>.npz, 행 순서(train → H41 → R7 = h3k_proxy_saved B 순서)
  1. 특징: h8lib.lm_feats(앞 8토큰 뺀 통계 26개) × 모델. NaN은 fold 밖(대리는 OOF 전체) 중앙값으로 채움
  2. LR OOF(커널 fold 5개, StandardScaler → LogisticRegression C 1.0, h8lib.lr_oof와 같은 식 + 중앙값 채우기):
     구성 FAM(측정한 모델 전부), QW(Qwen 하나), 모델 하나씩 → out/v15/H10/cand/<구성>.npz (oof = log 확률, ids, y, fold)
  3. 대리: OOF 2,699행 전부로 맞춘 LR → 대리 B 행 log 확률 → out/v15/H10/cand/<구성>_proxy.npz
  4. 쌍 AUC: H22 네 쌍, 가문 안 쌍, 가문 대 가문(이진 LR), 학습 없는 lp 평균 차 AUC. FAM과 QW 나란히
사용: .venv/bin/python -I -W ignore analysis_v15/H10_family_lm/h10_feats.py [--kout out/v15/H10/kernel_out] [--out out/v15/H10] [--smoke]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_v12/H8_lm_stats"))
sys.path.insert(0, str(ROOT / "tools/eval"))
import h8lib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kout", default=str(ROOT / "out/v15/H10/kernel_out"))
ap.add_argument("--out", default=str(ROOT / "out/v15/H10"))
ap.add_argument("--smoke", action="store_true", help="smoke 커널 출력(행이 적음): 행 수 확인을 건너뛰고 앞 행만 씀")
a = ap.parse_args()
KO, OUT = Path(a.kout), Path(a.out)
(OUT / "cand").mkdir(parents=True, exist_ok=True)
C, K = 1.0, 18
MODELS = ["qwen3_8b", "glm4_9b", "gptoss_20b"]
FAMILY_MODEL = dict(qwen="qwen3_8b", glm="glm4_9b", gpt="gptoss_20b")
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# ---------------------------------------------------------------- 0. 커널 출력
print("== 0. 커널 출력")
rep = json.load(open(KO / "h10_report.json", encoding="utf-8"))
for n, r in rep["models"].items():
    print(f"  {n}: " + (f"건너뜀 ({r.get('skip')})" if r.get("skip") else
                        f"{r.get('rows_done')}/{r.get('rows')}행 dtype {r.get('dtype')} R2 {r.get('r2_max'):.2e} 앞 토큰 {r.get('prefix_str')!r} "
                        f"{r.get('s_per_row'):.4f}초/행 올리기 {r.get('load_s', 0):.0f}초 sha {('smoke' if isinstance(r.get('sha'), str) else {k: v['same'] for k, v in (r.get('sha') or {}).items()})}"))
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
LABELS = [str(x) for x in v4["labels"]]
y, fold, pid = v4["y"], v4["fold"], v4["prompt_id"]
tr_ids = v10["ids"].astype(str)
SVP = ROOT / "out/v15/H3n/proxy_ds/h3k_proxy_saved.npz"
if SVP.exists():
    sv = np.load(SVP)
    px_ids, px_y = sv["ids"].astype(str), sv["y"]
else:   # H3n 세션이 proxy_ds를 지운 뒤: 커널이 읽은 원본 parquet 둘(H41 → R7 순서)에서 id·라벨을 다시 만듦
    import pandas as pd
    pq = [pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet"), pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")]
    px_ids = np.r_[pq[0].id.astype(str).values, pq[1].id.astype(str).values]
    px_m = np.r_[pq[0].model.astype(str).values, pq[1].model.astype(str).values]
    assert set(px_m) <= set(LABELS), sorted(set(px_m) - set(LABELS))
    px_y = np.array([LABELS.index(m) for m in px_m])
    print(f"  대리 id·라벨: h3k_proxy_saved 없음 → H41·R7 parquet에서 다시 만듦 ({len(px_ids)}행)")
ids_all = np.r_[tr_ids, px_ids]
avail = [n for n in MODELS if (KO / f"famlm_{n}.npz").exists() and not rep["models"].get(n, {}).get("skip")]
print(f"쓰는 모델: {avail}")
Z = {n: np.load(KO / f"famlm_{n}.npz") for n in avail}
for n, z in Z.items():
    zi = z["ids"].astype(str)
    if a.smoke:
        check(f"{n} 행 순서 (smoke: 앞 행)", True)
    else:
        check(f"{n} 행 순서 = train 2,699 → 대리 B 6,295 (h3k_proxy_saved)", len(zi) == len(ids_all) and (zi == ids_all).all())
    print(f"  {n}: 끝낸 행 {int(z['done'].sum())}/{len(zi)} | OOF 행 다 됨 {bool(z['done'][:2699].all()) if not a.smoke else '-'}")

# ---------------------------------------------------------------- 1. 특징
print("\n== 1. 특징 (h8lib.lm_feats, 앞 8토큰 뺀 통계 26개)")
F, done = {}, {}
for n, z in Z.items():
    ids_, X, names, nu, nt = h8lib.lm_feats(z)
    F[n] = X
    done[n] = z["done"].astype(bool) & ~np.isnan(X).all(1)
    print(f"  {n}: {X.shape}, NaN 칸이 있는 행 {int(np.isnan(X).any(1).sum())} (끝낸 행 중 {int((np.isnan(X).any(1) & z['done']).sum())}), 쓴 토큰 평균 {nu[z['done']].mean():.1f}")
NAMES = h8lib.FEAT_NAMES
if a.smoke:
    n_oof = int(rep["rows"]["n_oof"])
    y_s = np.random.default_rng(0).integers(0, K, len(ids_all))
    n_all = len(next(iter(Z.values()))["ids"])
    y_o = np.arange(n_oof) % K
    fold_o = np.arange(n_oof) % 5
    pid_o = np.arange(n_oof).astype(str)
    px_n = n_all - n_oof
    py = np.arange(px_n) % K
else:
    n_oof, y_o, fold_o, pid_o, py = 2699, y, fold, pid, px_y
assert all(done[n][:n_oof].all() for n in avail), "OOF 행을 다 끝내지 못한 모델이 있습니다(설계: OOF 먼저)."
folds = [(np.where(fold_o != k)[0], np.where(fold_o == k)[0]) for k in range(5)]


def stack(models, rows):
    return np.hstack([F[m][rows] for m in models])


def fill(Xa, Xb):
    med = np.nanmedian(Xa, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    return np.where(np.isnan(Xa), med, Xa), np.where(np.isnan(Xb), med, Xb)


def lr_oof(X):
    out = np.full((len(X), K), np.nan)
    for tr, te in folds:
        Xa, Xb = fill(X[tr], X[te])
        sc = StandardScaler().fit(Xa)
        m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Xa), y_o[tr])
        assert list(m.classes_) == list(range(K))
        out[te] = m.predict_log_proba(sc.transform(Xb))
    return out


def lr_full(X, Xp):
    Xa, Xb = fill(X, Xp)
    sc = StandardScaler().fit(Xa)
    m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Xa), y_o)
    return m.predict_log_proba(sc.transform(Xb))


def bas(yy, p):
    return float(np.mean([(p[yy == k] == k).mean() for k in np.unique(yy)]))


# ---------------------------------------------------------------- 2·3. LR OOF와 대리
print("\n== 2. 18라벨 LR OOF (커널 fold 5개, C 1.0) → 후보 npz / 3. 대리 확률 (OOF 전체로 맞춤)")
CONF = {}
if len(avail) >= 1:
    CONF["FAM"] = avail
if "qwen3_8b" in avail:
    CONF["QW"] = ["qwen3_8b"]
for n in avail:
    CONF[f"M_{n}"] = [n]
base = dict(ng=v10["ng_logits"], lora=v10["lora_logits"], deb=np.load(ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz")["oof"])
px_rows = np.arange(n_oof, n_oof + len(py))
px_ok = np.all([done[m][px_rows] for m in avail], axis=0)
S = dict(models=avail, conf={}, pairs={})
print("| 구성 | 모델 | 특징 수 | 단독 OOF BA | fold별 | 1순위 다름 ng / lora / deb | 대리 행 | 대리 단독 BA |\n|---|---|:-:|:-:|:-:|:-:|:-:|:-:|")
for c, ms in CONF.items():
    X = stack(ms, np.arange(n_oof))
    lp = lr_oof(X)
    p = lp.argmax(1)
    fba = [bas(y_o[te], p[te]) for _, te in folds]
    dif = {k: float((p != v.argmax(1)).mean()) for k, v in base.items()} if not a.smoke else {}
    np.savez(OUT / "cand" / f"{c}.npz", oof=lp.astype(np.float64), ids=(tr_ids if not a.smoke else ids_all[:n_oof]).astype("U"), y=y_o, fold=fold_o,
             models=np.array(ms), feat_names=np.array([f"{m}:{f}" for m in ms for f in NAMES]))
    pxl = lr_full(X, stack(ms, px_rows))
    np.savez(OUT / "cand" / f"{c}_proxy.npz", lp=pxl, ids=ids_all[px_rows].astype("U") if not a.smoke else np.arange(len(py)).astype("U"), y=py, ok=px_ok)
    pba = bas(py[px_ok], pxl[px_ok].argmax(1)) if px_ok.any() else float("nan")
    S["conf"][c] = dict(models=ms, n_feat=X.shape[1], ba=bas(y_o, p), fold_ba=fba, diff=dif, px_rows=int(px_ok.sum()), px_ba=pba)
    print(f"| {c} | {'+'.join(ms)} | {X.shape[1]} | {bas(y_o, p):.4f} | {' / '.join(f'{v:.3f}' for v in fba)} | "
          f"{' / '.join(f'{dif[k]:.3f}' for k in ('ng', 'lora', 'deb')) if dif else '-'} | {int(px_ok.sum())} | {pba:.4f} |")
print("참고: v12-H8 Qwen3-4B 통계 26개 LR 단독 OOF BA 0.1545")

# ---------------------------------------------------------------- 4. 쌍 AUC
print("\n== 4. 쌍 AUC (fold 밖 이진 LR C 1.0의 decision_function으로 줄 세운 AUC; 학습 없는 점수는 lp 평균 차)")
L2I = {l: i for i, l in enumerate(LABELS)}
FAMS = {f: [L2I[l] for l in LABELS if l.startswith(p)] for f, p in (("gemini", "gemini"), ("gpt", "gpt"), ("glm", "glm"), ("claude", "claude"), ("qwen", "qwen"))}


def pair_auc(X, pos, neg):
    """pos·neg: 라벨 번호 목록. 두 묶음 행만으로 fold 밖 이진 LR → AUC(pos = 1)."""
    pr = np.isin(y_o, pos + neg)
    sc_ = np.full(len(y_o), np.nan)
    for tr, te in folds:
        tr, te = tr[pr[tr]], te[pr[te]]
        Xa, Xb = fill(X[tr], X[te])
        s = StandardScaler().fit(Xa)
        m = LogisticRegression(C=C, max_iter=5000).fit(s.transform(Xa), np.isin(y_o[tr], pos).astype(int))
        sc_[te] = m.decision_function(s.transform(Xb))
    return float(roc_auc_score(np.isin(y_o[pr], pos), sc_[pr]))


H22 = dict(gem=("gemini-3.7-flash", "gemini-3.8-flash"), glm=("glm-5.3", "glm-5.3-flash"), fg53=("claude-fable-5", "glm-5.3"), fgfl=("claude-fable-5", "glm-5.3-flash"))
REF = dict(gem="v12-H8 0.5740, v14-H16 0.5813", glm="v12-H8 0.5112", fg53="v12-H8 0.5468", fgfl="v12-H8 0.5781")
cols = [c for c in ("FAM", "QW") if c in CONF]
XS = {c: stack(CONF[c], np.arange(n_oof)) for c in cols}
print("| 쌍 | " + " | ".join(cols) + " | 비교 |\n|---|" + ":-:|" * len(cols) + "---|")
for nm, (la, lb) in H22.items():
    v = {c: pair_auc(XS[c], [L2I[la]], [L2I[lb]]) for c in cols}
    S["pairs"][f"H22 {nm}"] = v
    print(f"| H22 {nm} ({la} · {lb}) | " + " | ".join(f"{v[c]:.4f}" for c in cols) + f" | {REF[nm]} |")
for f in ("gemini", "gpt", "glm", "claude"):
    labs = FAMS[f]
    pp = list(itertools.combinations(labs, 2))
    v = {c: [pair_auc(XS[c], [i], [j]) for i, j in pp] for c in cols}
    S["pairs"][f"가문 안 {f}"] = {c: dict(mean=float(np.mean(v[c])), min=float(np.min(v[c])), max=float(np.max(v[c])), n=len(pp)) for c in cols}
    print(f"| 가문 안 {f} ({len(pp)}쌍 평균 [최소, 최대]) | " + " | ".join(f"{np.mean(v[c]):.4f} [{np.min(v[c]):.3f}, {np.max(v[c]):.3f}]" for c in cols) + " | |")
for fa, fb in (("gemini", "gpt"), ("gemini", "glm"), ("gpt", "glm"), ("gpt", "claude"), ("glm", "claude"), ("qwen", "glm")):
    v = {c: pair_auc(XS[c], FAMS[fa], FAMS[fb]) for c in cols}
    raw = ""
    ma, mb = FAMILY_MODEL.get(fa), FAMILY_MODEL.get(fb)
    if ma in avail and mb in avail:
        pr = np.isin(y_o, FAMS[fa] + FAMS[fb])
        s_ = F[ma][:n_oof, 0] - F[mb][:n_oof, 0]   # lp 평균(가문 A 모델) − lp 평균(가문 B 모델)
        raw = f"학습 없는 lp 평균 차({ma} − {mb}) AUC {roc_auc_score(np.isin(y_o[pr], FAMS[fa]), s_[pr]):.4f}"
        v["raw"] = float(roc_auc_score(np.isin(y_o[pr], FAMS[fa]), s_[pr]))
    S["pairs"][f"{fa} 대 {fb}"] = v
    print(f"| 가문 대 가문 {fa} 대 {fb} | " + " | ".join(f"{v[c]:.4f}" for c in cols) + f" | {raw} |")
json.dump(S, open(OUT / "h10_feats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(f"\n저장: {OUT / 'cand'}/*.npz, {OUT / 'h10_feats.json'}")
print("### H10 FEATS 끝" if ok else "### H10 FEATS: 확인 실패 있음")
sys.exit(0 if ok else 1)
