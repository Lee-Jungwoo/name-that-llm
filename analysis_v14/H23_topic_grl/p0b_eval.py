"""실험 14-H23 P0b 평가 (design.md 5.2 B1~B4, 5.3 판정 입력, 6.3 R5·R6). CPU만, 재학습 없음. 대회 지문 원문은 출력하지 않습니다.

입력 (out/v14/H23/p0b/ = P0b 커널 출력):
  ntl_deb_v14h23_oof_partial.npz (fold 0 OOF, done [0]), h23_s1b_train_{emb,logits}.npy, h23_probe_{emb,topic_logits,ids}.npy,
  deb_curve_v14h23.csv, deb_topic_v14h23.csv, h23_stage1b.log, h23_stage1b_rank1.log, h23_stage2.log, h23_extract.log
비교 (읽기만): V11 = out/v11/H4/ntl_deb_v11h4_oof.npz, C0h5 = out/v12/H5/ntl_deb_v12h5c0_oof.npz,
  H4 Stage 1b = out/v14/H8/emb/ (train_logits·train_emb, pool_emb 230,950행 풀 순서).
B1 fold 0 단독 BA, B2 하이브리드(V11 DeBERTa OOF의 fold 0 행만 H23) -> h1lib Blend(분기별 온도, 0.6/0.2/0.2, 회사 게이트 fold 밖 LR)
  -> sinkhorn_balance(ρ 0.35, 2,699행) -> fold 0 540행 SK BA vs V11, B3 고침/망침, B4 (a) A1 탐침(K8, Stage 1b train 로짓),
  (b) 풀 탐침 표본 20,000행 z -> c64 (LR C=1, 표준화, GroupKFold(5) 그룹 = 묶음), (c) A3 T, (d) 주제 헤드 정확도.
R5 학습 로그 점검, R6 하이브리드에서 fold 0을 V11로 되돌리면 Δ = 0.
사용: .venv/bin/python -I -W ignore analysis_v14/H23_topic_grl/p0b_eval.py [--p0b out/v14/H23/p0b]
"""
import argparse
import json
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12" / "H1_blend_w"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from h1lib import DEB_PATHS, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
import p0a_eval as pa  # noqa: E402
import topic_build as tb  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--p0b", default=str(ROOT / "out/v14/H23/p0b"))
args = ap.parse_args()
P = Path(args.p0b)
H8 = ROOT / "out/v14/H8/emb"
TOPIC = ROOT / "out/v14/H23/topic"
C0H5 = ROOT / "out/v12/H5/ntl_deb_v12h5c0_oof.npz"
OUT_JSON = ROOT / "out/v14/H23/p0b.json"
FAIL = "### H23 P0b 평가 실패"
T0 = time.time()
R5_EXPECT = dict(rows="230,950", wmin="0.545", wmax="3.623", steps="14435", warmup="721", seed="43")
VAL0 = (1.1683, 0.5572)


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}분]", *a, flush=True)


def stop(msg):
    say(f"{FAIL}: {msg}")
    sys.exit(2)


def tf(v):
    return "참" if v else "거짓"


def pool_probe(name, Z, c, groups):
    """design 5.2 B4(b): z -> c64, 표준화(학습 fold), LogisticRegression(C=1.0, max_iter=5000), GroupKFold(5) 그룹 = 묶음."""
    folds = list(GroupKFold(5).split(Z, groups=groups))

    def one(a, b):
        mu, sd = Z[a].mean(0), Z[a].std(0)
        sd[sd < 1e-12] = 1.0
        lr = LogisticRegression(C=1.0, max_iter=5000).fit((Z[a] - mu) / sd, c[a])
        return b, lr.predict((Z[b] - mu) / sd)
    t = time.time()
    pred = np.full(len(c), -1)
    for b, p in Parallel(n_jobs=2)(delayed(one)(a, b) for a, b in folds):
        pred[b] = p
    acc = float((pred == c).mean())
    maj = pa.majority_acc(c, folds)
    say(f"B4(b) {name}: 풀 탐침 표본 {len(c):,}행 z({Z.shape[1]}차원) -> c64 정확도 {acc:.4f} | 우연(fold별 최빈) {maj:.4f} | {(time.time() - t) / 60:.1f}분")
    return dict(acc=acc, maj=maj)


def r5_check():
    """R5: 학습 로그 (stage1b·stage2 로그, 곡선, 주제 기록)."""
    s1 = (P / "h23_stage1b.log").read_text(encoding="utf-8", errors="replace")
    s2 = (P / "h23_stage2.log").read_text(encoding="utf-8", errors="replace") if (P / "h23_stage2.log").exists() else ""
    say("R5 학습 로그 (h23_stage1b.log, h23_stage2.log) 주요 줄:")
    for l in (s1 + "\n" + s2).splitlines():
        if re.search(r"Stage 1 데이터|행 가중치\(라벨 균형\)|시작 가중치:|train prompt_id와 같은 풀 행|v14-H23 주제 군집|\[deb-stage1\] 행|"
                     r"\[deb-stage1\] v14-H23|\[deb-stage1\] val|λ 점검|Kaggle 커널 분할\(oof_v4 fold\)과 같은가|\[deb-stage1\] 완료|GPU 메모리|"
                     r"GPU:|DDP:|Stage 1 fold 0 BA|DeBERTa fold 0 BA|fold 0: DeBERTa BA|== H23", l):
            say("    " + l.strip()[:250])
    m = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e-]+) / 헤드 ([\d.e-]+) \| 배치 seed (\d+)", s1)
    mw = re.search(r"DeBERTa Stage 1 행 가중치\(라벨 균형\): 최소 ([\d.]+) / 최대 ([\d.]+)", s1)
    mv = re.search(r"\[deb-stage1\] val 0/\d+: loss ([\d.]+), BA ([\d.]+)", s1)
    mf = re.findall(r"Kaggle 커널 분할\(oof_v4 fold\)과 같은가: (True|False)", s1 + s2)
    lam = dict((int(a), float(b)) for a, b in re.findall(r"\[deb-stage1\] λ 점검: 스텝 (\d+) λ ([\d.]+)", s1))
    mt = re.search(r"v14-H23 주제 군집: .* 풀 행에서 빠진 행 (\d+)", s1)
    mdone = re.search(r"\[deb-stage1\] 완료: (\d+)스텝", s1)
    got = dict(rows=m.group(1) if m else None, wmin=mw.group(1) if mw else None, wmax=mw.group(2) if mw else None,
               steps=m.group(2) if m else None, warmup=m.group(3) if m else None, seed=m.group(6) if m else None)
    items = [(k, got[k] == v, f"{got[k]} (기대 {v})") for k, v in R5_EXPECT.items()]
    items.append(("lr 본체/헤드", bool(m) and float(m.group(4)) == 1e-5 and float(m.group(5)) == 2e-4, f"{m.group(4) if m else None} / {m.group(5) if m else None}"))
    mfs = re.findall(r"fold별 검증 행 수: (\[[\d, ]+\])", s1 + s2)
    items.append(("fold = oof_v4 fold(커널 분할)", bool(mfs) and all(x == "[540, 540, 540, 539, 540]" for x in mfs),
                  f"oof_v4 fold 사용 줄 {len(mfs)}개 {sorted(set(mfs))} | StratifiedGroupKFold가 oof_v4와 같은가(기록) {mf}"))
    v0 = bool(mv) and abs(float(mv.group(1)) - VAL0[0]) <= 0.003 and abs(float(mv.group(2)) - VAL0[1]) <= 0.003
    items.append(("0스텝 검증", v0, f"{mv.groups() if mv else None} (기대 {VAL0[0]} / {VAL0[1]} ± 0.003)"))
    items.append(("λ 721 = 0, 7,218 = 0.1", lam.get(721) == 0.0 and abs(lam.get(7218, -1) - 0.1) < 1e-6, f"{lam}"))
    items.append(("주제 군집 빠진 행 0", bool(mt) and mt.group(1) == "0", f"{mt.group(1) if mt else None}"))
    items.append(("Stage 1b 끝까지", bool(mdone) and mdone.group(1) == "14435", f"{mdone.group(1) if mdone else None}"))
    for k, okk, txt in items:
        say(f"  R5 {k}: {txt} -> {'맞음' if okk else '틀림'}")
    ok = all(o for _, o, _ in items)
    say(f"  R5 -> {'맞음' if ok else '틀림'}")
    return ok, {k: txt for k, _, txt in items}


def main():
    say("== H23 P0b 평가 시작 ==")
    for f in ("ntl_deb_v14h23_oof_partial.npz", "h23_s1b_train_logits.npy", "h23_s1b_train_emb.npy", "h23_probe_emb.npy",
              "h23_probe_topic_logits.npy", "h23_probe_ids.npy", "h23_stage1b.log", "deb_curve_v14h23.csv", "deb_topic_v14h23.csv"):
        if not (P / f).exists():
            stop(f"{P / f} 없음")
        say(f"  입력 {f}: {(P / f).stat().st_size:,}B, 수정 {time.strftime('%F %T', time.localtime((P / f).stat().st_mtime))}")
    res = {}
    r5, r5d = r5_check()
    res["R5"] = dict(ok=r5, items=r5d)

    D = load_base()
    y, fold, folds = D["y"], D["fold"], D["folds"]
    N = len(y)
    v11 = load_deb(DEB_PATHS["H4"], D).astype(np.float32)
    c0 = load_deb(C0H5, D)
    z = np.load(P / "ntl_deb_v14h23_oof_partial.npz")
    if not ((z["ids"] == D["ids"]).all() and list(z["done"]) == [0]):
        stop(f"부분 OOF ids/done 다름 (done {list(z['done'])})")
    h23 = z["oof"].astype(np.float32)
    f0 = folds[0][1]
    if not (np.isfinite(h23[f0]).all() and np.abs(h23[f0]).sum() > 0 and (h23[np.setdiff1d(np.arange(N), f0)] == 0).all()):
        stop("부분 OOF: fold 0 행이 비었거나 다른 fold 행이 0이 아님")
    say(f"fold 0 = oof_v4 fold 0 ({len(f0)}행)")

    # ---- B1
    b1 = dict(h23=bas(y[f0], h23[f0].argmax(1)), v11=bas(y[f0], v11[f0].argmax(1)), c0h5=bas(y[f0], c0[f0].argmax(1)))
    say(f"B1 fold 0 DeBERTa 단독 BA: H23 {b1['h23']:.4f} | V11 {b1['v11']:.4f} (기대 0.6019) | C0h5 {b1['c0h5']:.4f} (기대 0.6148) | "
        f"H23 − V11 {b1['h23'] - b1['v11']:+.4f}")
    res["B1"] = b1

    # ---- B2
    hyb = v11.copy()
    hyb[f0] = h23[f0]

    def sk_pred(deb):
        b = Blend(D["ng"], D["lora"], deb, y, folds)
        G = b.gate(b.blend(W_BASE))
        return sinkhorn_balance(G).argmax(1), G.argmax(1), b.T
    pv, gv, Tv = sk_pred(v11)
    ph, gh, Th = sk_pred(hyb)
    back = hyb.copy()
    back[f0] = v11[f0]
    pb, _, _ = sk_pred(back)
    r6 = bool((pb == pv).all()) and bas(y[f0], pb[f0]) == bas(y[f0], pv[f0])
    say(f"R6 하이브리드에서 fold 0을 V11로 되돌리면 SK 예측이 V11과 같음 (Δ = {bas(y[f0], pb[f0]) - bas(y[f0], pv[f0]):+.6f}) -> {'맞음' if r6 else '틀림'}")
    sk_v, sk_h = bas(y[f0], pv[f0]), bas(y[f0], ph[f0])
    say(f"  V11 전체 SK BA {bas(y, pv):.4f} (기대 0.6446) | 온도 V11 {Tv} / 하이브리드 {Th}")
    say(f"B2 교체 블렌드 SK fold 0 (540행) BA: 하이브리드 {sk_h:.4f} vs V11 {sk_v:.4f} -> Δ {sk_h - sk_v:+.4f} ({sk_h - sk_v:+.6f}) | "
        f"참고 게이트 뒤 fold 0: {bas(y[f0], gh[f0]):.4f} vs {bas(y[f0], gv[f0]):.4f} | 전체 2,699행 SK {bas(y, ph):.4f} vs {bas(y, pv):.4f}")
    res["B2"] = dict(sk_hyb=sk_h, sk_v11=sk_v, delta=sk_h - sk_v, gate_hyb=bas(y[f0], gh[f0]), gate_v11=bas(y[f0], gv[f0]),
                     sk_all_hyb=bas(y, ph), sk_all_v11=bas(y, pv))
    # ---- B3
    fix = int(((pv[f0] != y[f0]) & (ph[f0] == y[f0])).sum())
    brk = int(((pv[f0] == y[f0]) & (ph[f0] != y[f0])).sum())
    chg = int((pv[f0] != ph[f0]).sum())
    say(f"B3 fold 0 SK: 예측이 바뀐 지문 {chg} | 고침 {fix} | 망침 {brk}")
    res["B3"] = dict(fix=fix, brk=brk, changed=chg)

    # ---- B4
    say("== B4 주제 탐침 (기제, 판정 안 함) ==")
    train = tb.load_train()
    tt = pd.read_csv(TOPIC / "train_topic.csv")
    pids = sorted(train.prompt_id.astype(str).unique())
    row_pidx = train.prompt_id.astype(str).map(dict(zip(pids, range(len(pids))))).values
    p_c8 = np.zeros(len(pids), dtype=np.int64)
    p_c64 = np.zeros(len(pids), dtype=np.int64)
    p_c8[row_pidx], p_c64[row_pidx] = tt.c8.values, tt.c64.values
    gfolds = list(GroupKFold(5).split(train, groups=row_pidx))
    tid = np.load(P / "h23_s1b_train_ids.npy").astype(str) if (P / "h23_s1b_train_ids.npy").exists() else train["id"].astype(str).values
    if not (tid == train["id"].astype(str).values).all() or not (np.load(H8 / "train_ids.npy").astype(str) == train["id"].astype(str).values).all():
        stop("train 순서 다름")
    L23 = np.load(P / "h23_s1b_train_logits.npy").astype(np.float64)
    L4 = np.load(H8 / "train_logits.npy").astype(np.float64)
    say(f"  Stage 1b train 로짓 BA: H23 {bas(y, L23.argmax(1)):.4f} | H4 {bas(y, L4.argmax(1)):.4f}")
    res["B4a_h23"] = pa.probe_with_chance("B4(a) H23 Stage 1b train 로짓 → K8", pa.center(L23), p_c8, row_pidx, gfolds, pa.N_PERM_A1)
    res["B4a_h4"] = pa.probe_with_chance("B4(a) H4 Stage 1b train 로짓 → K8", pa.center(L4), p_c8, row_pidx, gfolds, pa.N_PERM_A1)
    # (b)
    pool = tb.load_s1b_pool(train, check_h8=False)
    pt = pd.read_parquet(TOPIC / "pool_topic.parquet")
    if not (pt["id"].astype(str).values == pool["id"].values).all():
        stop("pool_topic 순서 다름")
    pid_probe = np.load(P / "h23_probe_ids.npy").astype(str)
    if not (pid_probe == np.load(TOPIC / "probe_ids.npy").astype(str)).all():
        stop("탐침 표본 id가 probe_ids.npy와 다름")
    pos = dict(zip(pool["id"].values, range(len(pool))))
    idx = np.array([pos[i] for i in pid_probe])
    c = pt.c64.values[idx].astype(np.int64)
    grp = pd.factorize(pt.bundle.values[idx])[0]
    Z23 = np.load(P / "h23_probe_emb.npy").astype(np.float32)
    Z4 = np.load(H8 / "pool_emb.npy", mmap_mode="r")[idx].astype(np.float32)
    res["B4b_h23"] = pool_probe("H23 Stage 1b", Z23, c, grp)
    res["B4b_h4"] = pool_probe("H4 Stage 1b", Z4, c, grp)
    # (c)
    tab = np.ones((tb.K64, tb.K))
    np.add.at(tab, (pt.c64.values.astype(np.int64), pool.y.values), 1)
    ql = np.bincount(pool.y.values, minlength=tb.K) + 1.0
    u = np.log(tab / tab.sum(1, keepdims=True)) - np.log(ql / ql.sum())[None, :]
    res["B4c_h23"] = pa.a3("H23 Stage 1b train 로짓", L23, u, p_c64, row_pidx)
    res["B4c_h4"] = pa.a3("H4 Stage 1b train 로짓", L4, u, p_c64, row_pidx)
    # (d)
    Tp = np.load(P / "h23_probe_topic_logits.npy")
    acc_d = float((Tp.argmax(1) == c).mean())
    say(f"B4(d) H23 주제 헤드 정확도 (탐침 표본 {len(c):,}행, 학습에 쓴 행이라 표본 안 정확도) {acc_d:.4f} | 최빈 군집 비율 {np.bincount(c).max() / len(c):.4f}")
    res["B4d"] = dict(acc=acc_d, maj=float(np.bincount(c).max() / len(c)))
    tl = pd.read_csv(P / "deb_topic_v14h23.csv")
    say("  주제 기록 (step: 라벨 손실 / 주제 손실 / 주제 헤드 학습 정확도 / λ): "
        + "; ".join(f"{int(r.step)}: {r.label_loss:.3f} / {r.topic_loss:.3f} / {r.topic_acc:.3f} / {r.lam:.4f}" for _, r in tl.iloc[::5].iterrows())
        + f" | 끝 {int(tl.step.iloc[-1])}: {tl.label_loss.iloc[-1]:.3f} / {tl.topic_loss.iloc[-1]:.3f} / {tl.topic_acc.iloc[-1]:.3f} / {tl.lam.iloc[-1]:.4f}")
    cv = pd.read_csv(P / "deb_curve_v14h23.csv")
    v = cv[cv.stage == "deb-stage1"].dropna(subset=["val_loss"])
    h4c = pd.read_csv(ROOT / "analysis_v11/H4_deb_stage1_ep2/logs/deb_curve_v11h4.csv")
    h4v = h4c[h4c.stage == "deb-stage1"].dropna(subset=["val_loss"])
    say("  Stage 1b 검증 곡선 (step: 손실 / BA): " + "; ".join(f"{int(r.step)}: {r.val_loss:.4f} / {r.val_ba:.4f}" for _, r in v.iterrows())
        + f" | H4 끝 {int(h4v.step.iloc[-1])}: {h4v.val_loss.iloc[-1]:.4f} / {h4v.val_ba.iloc[-1]:.4f}")
    e = cv[cv.stage == "deb-stage1"].iloc[-1]
    say(f"  Stage 1b {int(e.step)}/{int(e.n_steps)}스텝, {e.minutes:.1f}분, 건너뜀 {int(e.skipped)}, fp16 overflow {int(e.overflow)}")
    mech = res["B4a_h23"]["acc"] < res["B4a_h4"]["acc"] and res["B4b_h23"]["acc"] < res["B4b_h4"]["acc"]
    say(f"B4 (a)·(b)가 H4보다 내려갔는가: (a) {res['B4a_h23']['acc']:.4f} vs {res['B4a_h4']['acc']:.4f}, (b) {res['B4b_h23']['acc']:.4f} vs "
        f"{res['B4b_h4']['acc']:.4f} -> {'내려감' if mech else '기제 미작동(설계 5.3: 둘 다 내려가지 않음 또는 하나만)'}")

    # ---- 판정 입력
    p1 = b1["h23"] >= b1["v11"]
    p2 = res["B2"]["delta"] > 0
    p3 = fix > brk
    res.update({"P0b-1": bool(p1), "P0b-2": bool(p2), "P0b-3": bool(p3), "R6": r6})
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON.relative_to(ROOT)}")
    say(f"재현 점검: R5 {'맞음' if r5 else '틀림'}, R6 {'맞음' if r6 else '틀림'}")
    if not (r5 and r6):
        stop("R5 또는 R6 어긋남")
    say(f"P0b-1: H23 fold 0 단독 BA {b1['h23']:.4f} ≥ V11 {b1['v11']:.4f} -> {tf(p1)}")
    say(f"P0b-2: 교체 블렌드 SK fold 0 Δ {res['B2']['delta']:+.4f} > 0 -> {tf(p2)}")
    say(f"P0b-3: 고침 {fix} > 망침 {brk} -> {tf(p3)}")
    print(f"P0b {tf(p1 and p2 and p3)} (P0b-1 {b1['h23']:.4f} vs {b1['v11']:.4f}, P0b-2 Δ {res['B2']['delta']:+.4f}, P0b-3 고침 {fix} / 망침 {brk})",
          flush=True)
    say("### H23 P0b 평가 끝")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
