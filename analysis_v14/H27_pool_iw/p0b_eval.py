"""실험 14-H27 P0b 평가 (design.md 5.2 B1~B3, 5.3 판정 입력, 6.3 R5·R6). CPU만, 재학습 없음. 대회 지문 원문은 출력하지 않습니다.
analysis_v14/H23_topic_grl/p0b_eval.py를 복사해 B4(주제 탐침)를 빼고 R5를 H27(행 가중치)용으로 바꿨습니다.

입력 (out/v14/H27/p0b/ = P0b 커널 출력):
  ntl_deb_v14h27_oof_partial.npz (fold 0 OOF, done [0]), deb_curve_v14h27.csv, h27_stage1b.log, h27_stage1b_rank1.log, h27_stage2.log
  out/v14/H27/p0a.json (가중치 파일 md5, 최종 행 가중치 최소·최대)
비교 (읽기만): V11 = out/v11/H4/ntl_deb_v11h4_oof.npz, C0h5 = out/v12/H5/ntl_deb_v12h5c0_oof.npz, H4 곡선 deb_curve_v11h4.csv.
B1 fold 0 단독 BA, B2 하이브리드(V11 DeBERTa OOF의 fold 0 행만 H27) -> h1lib Blend(분기별 온도, 0.6/0.2/0.2, 회사 게이트 fold 밖 LR)
  -> sinkhorn_balance(ρ 0.35, 2,699행) -> fold 0 540행 SK BA vs V11 (참고: 같은 방식의 C0h5 하이브리드 Δ), B3 고침/망침.
R5 학습 로그 점검, R6 하이브리드에서 fold 0을 V11로 되돌리면 Δ = 0.
판정 입력 (설계 5.3): P0b-1 B2 Δ > 0, P0b-2 고침 > 망침.
사용: .venv/bin/python -I -W ignore analysis_v14/H27_pool_iw/p0b_eval.py [--p0b out/v14/H27/p0b]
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
sys.path.insert(0, str(ROOT / "analysis_v12" / "H1_blend_w"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from h1lib import DEB_PATHS, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--p0b", default=str(ROOT / "out/v14/H27/p0b"))
ap.add_argument("--selftest", action="store_true", help="H27 = V11 fold 0 로짓으로 경로 점검 (R5·곡선 건너뜀, Δ 정확히 0이어야 함, 저장 안 함)")
args = ap.parse_args()
P = Path(args.p0b)
C0H5 = ROOT / "out/v12/H5/ntl_deb_v12h5c0_oof.npz"
P0A = ROOT / "out/v14/H27/p0a.json"
OUT_JSON = ROOT / "out/v14/H27/p0b.json"
H4_CURVE = ROOT / "analysis_v11/H4_deb_stage1_ep2/logs/deb_curve_v11h4.csv"
FAIL = "### H27 P0b 평가 실패"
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


def r5_check(p0a):
    """R5: 학습 로그 (stage1b·stage2 로그)."""
    s1 = (P / "h27_stage1b.log").read_text(encoding="utf-8", errors="replace")
    s2 = (P / "h27_stage2.log").read_text(encoding="utf-8", errors="replace") if (P / "h27_stage2.log").exists() else ""
    say("R5 학습 로그 (h27_stage1b.log, h27_stage2.log) 주요 줄:")
    for l in (s1 + "\n" + s2).splitlines():
        if re.search(r"Stage 1 데이터|행 가중치\(라벨 균형\)|최종 행 가중치|시작 가중치:|train prompt_id와 같은 풀 행|v14-H27 중요도 가중치|\[deb-stage1\] 행|"
                     r"\[deb-stage1\] v14-H27|\[deb-stage1\] val|Kaggle 커널 분할\(oof_v4 fold\)과 같은가|\[deb-stage1\] 완료|GPU 메모리|"
                     r"GPU:|DDP:|Stage 1 fold 0 BA|DeBERTa fold 0 BA|fold 0: DeBERTa BA|== H27", l):
            say("    " + l.strip()[:250])
    m = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e-]+) / 헤드 ([\d.e-]+) \| 배치 seed (\d+)", s1)
    mw = re.search(r"DeBERTa Stage 1 행 가중치\(라벨 균형\): 최소 ([\d.]+) / 최대 ([\d.]+)", s1)
    mi = re.search(r"v14-H27 중요도 가중치: .* \(md5 (\w+)\) ([\d,]+)행 \| 풀 행에서 빠진 행 (\d+) \(0으로\) \| 풀과 같은 순서 (True|False)", s1)
    mfw = re.search(r"DeBERTa Stage 1 최종 행 가중치\(라벨 균형 x w\): 평균 ([\d.]+) / 최소 ([\d.]+) / 최대 ([\d.]+)", s1)
    mv = re.search(r"\[deb-stage1\] val 0/\d+: loss ([\d.]+), BA ([\d.]+)", s1)
    mf = re.findall(r"Kaggle 커널 분할\(oof_v4 fold\)과 같은가: (True|False)", s1 + s2)
    mdone = re.search(r"\[deb-stage1\] 완료: (\d+)스텝", s1)
    got = dict(rows=m.group(1) if m else None, wmin=mw.group(1) if mw else None, wmax=mw.group(2) if mw else None,
               steps=m.group(2) if m else None, warmup=m.group(3) if m else None, seed=m.group(6) if m else None)
    items = [(k, got[k] == v, f"{got[k]} (기대 {v})") for k, v in R5_EXPECT.items()]
    items.append(("lr 본체/헤드", bool(m) and float(m.group(4)) == 1e-5 and float(m.group(5)) == 2e-4, f"{m.group(4) if m else None} / {m.group(5) if m else None}"))
    mfs = re.findall(r"fold별 검증 행 수: (\[[\d, ]+\])", s1 + s2)
    items.append(("fold = oof_v4 fold(커널 분할)", bool(mfs) and all(x == "[540, 540, 540, 539, 540]" for x in mfs),
                  f"oof_v4 fold 사용 줄 {len(mfs)}개 {sorted(set(mfs))} | StratifiedGroupKFold가 oof_v4와 같은가(기록) {mf}"))
    items.append(("가중치 파일 md5 = p0a.json", bool(mi) and mi.group(1) == p0a["pool_weights_md5"], f"{mi.group(1) if mi else None} (기대 {p0a['pool_weights_md5']})"))
    items.append(("가중치 빠진 행 0, 풀과 같은 순서", bool(mi) and mi.group(3) == "0" and mi.group(4) == "True",
                  f"빠진 행 {mi.group(3) if mi else None}, 같은 순서 {mi.group(4) if mi else None}"))
    fw_ok = bool(mfw) and abs(float(mfw.group(1)) - 1) <= 1e-6 and abs(float(mfw.group(2)) - p0a["A3"]["final_min"]) <= 2e-6 \
        and abs(float(mfw.group(3)) - p0a["A3"]["final_max"]) <= 2e-6
    items.append(("최종 행 가중치 평균 1 ± 1e-6, 최소·최대 = p0a.json", fw_ok,
                  f"{mfw.groups() if mfw else None} (기대 1 / {p0a['A3']['final_min']:.6f} / {p0a['A3']['final_max']:.6f})"))
    v0 = bool(mv) and abs(float(mv.group(1)) - VAL0[0]) <= 0.003 and abs(float(mv.group(2)) - VAL0[1]) <= 0.003
    items.append(("0스텝 검증", v0, f"{mv.groups() if mv else None} (기대 {VAL0[0]} / {VAL0[1]} ± 0.003)"))
    items.append(("Stage 1b 끝까지", bool(mdone) and mdone.group(1) == "14435", f"{mdone.group(1) if mdone else None}"))
    for k, okk, txt in items:
        say(f"  R5 {k}: {txt} -> {'맞음' if okk else '틀림'}")
    ok = all(o for _, o, _ in items)
    say(f"  R5 -> {'맞음' if ok else '틀림'}")
    return ok, {k: txt for k, _, txt in items}


def main():
    say(f"== H27 P0b 평가 시작{' (selftest)' if args.selftest else ''} ==")
    for f in ([] if args.selftest else ("ntl_deb_v14h27_oof_partial.npz", "h27_stage1b.log", "h27_stage2.log", "deb_curve_v14h27.csv")):
        if not (P / f).exists():
            stop(f"{P / f} 없음")
        say(f"  입력 {f}: {(P / f).stat().st_size:,}B, 수정 {time.strftime('%F %T', time.localtime((P / f).stat().st_mtime))}")
    p0a = None if args.selftest else json.loads(P0A.read_text())
    res = {}
    r5, r5d = (True, {}) if args.selftest else r5_check(p0a)
    res["R5"] = dict(ok=r5, items=r5d)

    D = load_base()
    y, folds = D["y"], D["folds"]
    N = len(y)
    v11 = load_deb(DEB_PATHS["H4"], D).astype(np.float32)
    c0 = load_deb(C0H5, D).astype(np.float32)
    if args.selftest:
        _o = np.zeros_like(v11)
        _o[folds[0][1]] = v11[folds[0][1]]
        z = dict(ids=D["ids"], done=np.array([0]), oof=_o)
    else:
        z = np.load(P / "ntl_deb_v14h27_oof_partial.npz")
    if not ((z["ids"] == D["ids"]).all() and list(z["done"]) == [0]):
        stop(f"부분 OOF ids/done 다름 (done {list(z['done'])})")
    h27 = z["oof"].astype(np.float32)
    f0 = folds[0][1]
    if not (np.isfinite(h27[f0]).all() and np.abs(h27[f0]).sum() > 0 and (h27[np.setdiff1d(np.arange(N), f0)] == 0).all()):
        stop("부분 OOF: fold 0 행이 비었거나 다른 fold 행이 0이 아님")
    f4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"]
    if not (np.sort(f0) == np.flatnonzero(f4 == 0)).all():
        stop("h1lib fold 0이 oof_v4 fold 0과 다름")
    say(f"fold 0 = oof_v4 fold 0 ({len(f0)}행)")

    # ---- B1
    b1 = dict(h27=bas(y[f0], h27[f0].argmax(1)), v11=bas(y[f0], v11[f0].argmax(1)), c0h5=bas(y[f0], c0[f0].argmax(1)))
    say(f"B1 fold 0 DeBERTa 단독 BA: H27 {b1['h27']:.4f} | V11 {b1['v11']:.4f} (기대 0.6019) | C0h5 {b1['c0h5']:.4f} (기대 0.6148) | "
        f"H27 − V11 {b1['h27'] - b1['v11']:+.4f} | H27 − C0h5 {b1['h27'] - b1['c0h5']:+.4f}")
    res["B1"] = b1

    # ---- B2
    def sk_pred(deb):
        b = Blend(D["ng"], D["lora"], deb, y, folds)
        G = b.gate(b.blend(W_BASE))
        return sinkhorn_balance(G).argmax(1), G.argmax(1), b.T

    def hybrid(src):
        h = v11.copy()
        h[f0] = src[f0]
        return h
    pv, gv, Tv = sk_pred(v11)
    ph, gh, Th = sk_pred(hybrid(h27))
    back = hybrid(h27)
    back[f0] = v11[f0]
    pb, _, _ = sk_pred(back)
    r6 = bool((pb == pv).all()) and bas(y[f0], pb[f0]) == bas(y[f0], pv[f0])
    say(f"R6 하이브리드에서 fold 0을 V11로 되돌리면 SK 예측이 V11과 같음 (Δ = {bas(y[f0], pb[f0]) - bas(y[f0], pv[f0]):+.6f}) -> {'맞음' if r6 else '틀림'}")
    sk_v, sk_h = bas(y[f0], pv[f0]), bas(y[f0], ph[f0])
    say(f"  V11 전체 SK BA {bas(y, pv):.4f} (기대 0.6446) | 온도 V11 {Tv} / 하이브리드 {Th}")
    say(f"B2 교체 블렌드 SK fold 0 (540행) BA: 하이브리드 {sk_h:.4f} vs V11 {sk_v:.4f} -> Δ {sk_h - sk_v:+.4f} ({sk_h - sk_v:+.6f}) | "
        f"참고 게이트 뒤 fold 0: {bas(y[f0], gh[f0]):.4f} vs {bas(y[f0], gv[f0]):.4f} | 전체 2,699행 SK {bas(y, ph):.4f} vs {bas(y, pv):.4f}")
    pc, gc_, _ = sk_pred(hybrid(c0))
    sk_c = bas(y[f0], pc[f0])
    fix_c = int(((pv[f0] != y[f0]) & (pc[f0] == y[f0])).sum())
    brk_c = int(((pv[f0] == y[f0]) & (pc[f0] != y[f0])).sum())
    say(f"  참고 C0h5 하이브리드(같은 방식, 잡음 감): SK fold 0 {sk_c:.4f} -> Δ(C0h5 − V11) {sk_c - sk_v:+.4f} | 고침 {fix_c} / 망침 {brk_c}")
    res["B2"] = dict(sk_hyb=sk_h, sk_v11=sk_v, delta=sk_h - sk_v, gate_hyb=bas(y[f0], gh[f0]), gate_v11=bas(y[f0], gv[f0]),
                     sk_all_hyb=bas(y, ph), sk_all_v11=bas(y, pv), c0h5_sk=sk_c, c0h5_delta=sk_c - sk_v, c0h5_fix=fix_c, c0h5_brk=brk_c)
    # ---- B3
    fix = int(((pv[f0] != y[f0]) & (ph[f0] == y[f0])).sum())
    brk = int(((pv[f0] == y[f0]) & (ph[f0] != y[f0])).sum())
    chg = int((pv[f0] != ph[f0]).sum())
    say(f"B3 fold 0 SK: 예측이 바뀐 지문 {chg} | 고침 {fix} | 망침 {brk}")
    res["B3"] = dict(fix=fix, brk=brk, changed=chg)

    if args.selftest:
        ok = res["B2"]["delta"] == 0 and fix == 0 and brk == 0 and chg == 0 and r6
        say(f"selftest: H27 = V11 -> B2 Δ {res['B2']['delta']:+.6f}, 고침 {fix}, 망침 {brk}, 바뀐 지문 {chg}, R6 {r6} -> {'맞음' if ok else '틀림'}")
        if not ok:
            stop("selftest 어긋남")
        say("### H27 P0b 평가 selftest 끝")
        return
    # ---- 기록: 곡선, 학습 손실, overflow, 시간
    cv = pd.read_csv(P / "deb_curve_v14h27.csv")
    v = cv[cv.stage == "deb-stage1"].dropna(subset=["val_loss"])
    h4c = pd.read_csv(H4_CURVE)
    h4v = h4c[h4c.stage == "deb-stage1"].dropna(subset=["val_loss"]).set_index("step")
    rows = []
    for _, r in v.iterrows():
        st = int(r.step)
        if st in h4v.index:
            rows.append(f"{st}: {r.val_loss:.4f} / {r.val_ba:.4f} (H4 {h4v.loc[st, 'val_loss']:.4f} / {h4v.loc[st, 'val_ba']:.4f}, "
                        f"차이 {r.val_loss - h4v.loc[st, 'val_loss']:+.4f} / {r.val_ba - h4v.loc[st, 'val_ba']:+.4f})")
        else:
            rows.append(f"{st}: {r.val_loss:.4f} / {r.val_ba:.4f} (H4 같은 스텝 없음)")
    say("기록 Stage 1b 검증 곡선 (step: 손실 / BA): " + "; ".join(rows))
    e = cv[cv.stage == "deb-stage1"].iloc[-1]
    say(f"기록 Stage 1b {int(e.step)}/{int(e.n_steps)}스텝, 학습 손실(지수 평균) {e.train_loss:.4f}, {e.minutes:.1f}분, 건너뜀 {int(e.skipped)}, "
        f"fp16 overflow {int(e.overflow)}")
    res["curve"] = v[["step", "val_loss", "val_ba", "train_loss", "minutes"]].to_dict("records")

    # ---- 판정 입력
    p1 = res["B2"]["delta"] > 0
    p2 = fix > brk
    res.update({"P0b-1": bool(p1), "P0b-2": bool(p2), "R6": r6})
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON.relative_to(ROOT)}")
    say(f"재현 점검: R5 {'맞음' if r5 else '틀림'}, R6 {'맞음' if r6 else '틀림'}")
    if not (r5 and r6):
        stop("R5 또는 R6 어긋남")
    say(f"P0b-1: 교체 블렌드 SK fold 0 Δ(H27 − V11) {res['B2']['delta']:+.4f} > 0 -> {tf(p1)}")
    say(f"P0b-2: 고침 {fix} > 망침 {brk} -> {tf(p2)}")
    print(f"P0b {tf(p1 and p2)} (P0b-1 Δ {res['B2']['delta']:+.4f}, P0b-2 고침 {fix} / 망침 {brk}; B1 H27 {b1['h27']:.4f} vs V11 {b1['v11']:.4f})",
          flush=True)
    say("### H27 P0b 평가 끝")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
