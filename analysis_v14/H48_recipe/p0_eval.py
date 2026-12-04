"""실험 14-H48 P0 평가 (design.md 4장 지표 정의, 5장 P0-a·b·c와 '함께 보고'). CPU만, 재학습 없음.
(analysis_v14/H14_pair_supcon/p0_eval.py를 복사해 군을 C0_42, C0_43, H48_42, H48_43으로 바꿨습니다. 특징·E-ext 지표는 뺐습니다.)

입력: out/v14/H48/p0/ (Colab P0 산출: ntl_lora_<tag>_oof.npz — 2,699행 중 fold 0 행만 값, curve_stage1b.csv, loss_stage1b.csv, <군>.log).
  태그: H48_42 v14h48_42, H48_43 v14h48_43, C0_42 v14h48c0_42, C0_43 v14h48c0_43.
기준: V11 = analysis_v10/oof_v10.npz lora_logits, S43·S44 = out/v12/H4/s43·s44 OOF (R6 재현용). n-gram v8, DeBERTa H4(h1lib DEB_PATHS["H4"]).
정의(H14 p0_eval·s2_ref.py와 같음): fold 0 = 540행. 단독 BA = 18라벨 argmax BA.
  fold 0 SK = V11 블렌드에서 LoRA 로짓의 fold 0 행만 군 로짓으로 바꾸고 h1lib.Blend(lora 0.6/deb 0.2/ng 0.2) → 게이트 → Sinkhorn(ρ 0.35) → argmax.
  고침/망침 = fold 0 행에서 비교군은 틀리고 이 군은 맞힌 수 / 반대.
  목표 4쌍 쌍 안 정확도 = 정답이 A 또는 B인 행에서 z[A] > z[B]가 정답 쪽인 비율(쌍별, 4쌍 합침).
P0 (모든 Δ = 같은 시드 H48_s − C0_s, 평균 = (Δ_42 + Δ_43) / 2):
  P0-a 단독 BA Δ 평균 > 0 / P0-b fold 0 SK BA Δ 평균 > 0 / P0-c fold 0 SK (고침 − 망침) vs C0_s 두 시드 합 > 0. P0 = 모두 참.
함께 보고: Stage 1b만 fold 0 BA(v9 Stage 1만 0.5611), Stage 1b 끝 손실(v9 끝 1.342), 단독 BA H48_s − V11, 목표 4쌍, 고침/망침 표,
  G2 경로 Δ(fold 0 행만 바꾼 식)는 sim_h48.py --p0가 냄(이 스크립트가 fold 0 행만 바꾼 OOF를 out/v14/H48/p0/combined/에 씀).
  T6: C0_s fold 0 로짓 vs v14-H14 C0_s(out/v14/H14/p0/h14_C0_s_fold0.npz, Kaggle) 단독 BA 차이(≤ 0.005면 같음, 넘어도 기록만). T9: fold·y·ids.
selftest (--selftest): R6 = H14 s2_ref 표의 V11·S43·S44 줄(단독 BA, 쌍 정확도, SK, 고침/망침)을 같은 코드로 다시 냄(정확히 같음).
  R5 = 가짜 P0 폴더(H48_s = C0_s = V11 fold 0 로짓) → 모든 Δ 0, 고침 = 망침 = 0, P0 거짓.
  R5b = 가짜 P0 폴더(C0 = V11, H48_42 = S43, H48_43 = S44 fold 0 로짓) → 고침/망침이 R6의 S43·S44 vs V11과 같음.
사용: .venv/bin/python -I -W ignore analysis_v14/H48_recipe/p0_eval.py [--selftest] [--p0-dir out/v14/H48/p0]
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
import h1lib as H  # noqa: E402  (import만, 고치지 않음)
from h1lib import bas  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--p0-dir", default=str(ROOT / "out/v14/H48/p0"))
args = ap.parse_args()
OUT = ROOT / "out/v14/H48"
GROUPS = ["C0_42", "H48_42", "C0_43", "H48_43"]
TAGS = {"H48_42": "v14h48_42", "H48_43": "v14h48_43", "C0_42": "v14h48c0_42", "C0_43": "v14h48c0_43"}
SEEDS = [42, 43]
L = {l: i for i, l in enumerate(H.LABELS)}
T4 = [("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("glm-5.3", "glm-5.3-flash"), ("gemini-3.7-flash", "gemini-3.8-flash")]
R6_REF = {"V11": dict(ba=0.5870, pair_acc=0.5917, sk=0.6296, fix=None, brk=None),
          "S43": dict(ba=0.5759, pair_acc=0.5875, sk=0.6185, fix=4, brk=10),
          "S44": dict(ba=0.5704, pair_acc=0.5833, sk=0.6222, fix=4, brk=8)}
V9_S1_FOLD0, V9_END_LOSS = 0.5611, 1.342

D = H.load_base()
y, fold = D["y"], D["fold"]
deb = H.load_deb(H.DEB_PATHS["H4"], D)
f0 = np.where(fold == 0)[0]
assert len(f0) == 540


def sk_pred(lo):
    B = H.Blend(D["ng"], lo, deb, y, D["folds"])
    return H.sinkhorn_balance(B.gate(B.blend(H.W_BASE))).argmax(1)


def pair_stats(z):
    """z: fold 0 행(f0 순서)의 로짓 540 × 18. H14 p0_eval pair_stats의 쌍 안 정확도와 같은 정의."""
    yy = y[f0]
    out, hit, n = {}, 0.0, 0
    for a, b in T4:
        ia, ib = L[a], L[b]
        r = np.isin(yy, [ia, ib])
        acc = np.mean(((z[r, ia] - z[r, ib]) > 0) == (yy[r] == ia))
        out[f"{a}|{b}"] = dict(acc=float(acc), n=int(r.sum()))
        hit += acc * r.sum()
        n += r.sum()
    return out, float(hit / n)


BASE_SK = sk_pred(D["lora"])


def lora_metrics(z0):
    """fold 0 로짓(f0 순서) 하나의 지표 + fold 0 행만 바꾼 SK 예측(2,699행)."""
    ps, pooled = pair_stats(z0)
    full = D["lora"].copy()
    full[f0] = z0
    sk = sk_pred(full)
    return dict(ba=float(bas(y[f0], z0.argmax(1))), pair_acc=pooled, pairs=ps, sk=float(bas(y[f0], sk[f0])),
                fix_v11=int(((BASE_SK[f0] != y[f0]) & (sk[f0] == y[f0])).sum()),
                brk_v11=int(((BASE_SK[f0] == y[f0]) & (sk[f0] != y[f0])).sum())), sk, full


def fix_break(sk_new, sk_ref):
    return int(((sk_ref[f0] != y[f0]) & (sk_new[f0] == y[f0])).sum()), int(((sk_ref[f0] == y[f0]) & (sk_new[f0] != y[f0])).sum())


def fbf(new, ref):
    """fold 0 행에서 ref -> new 예측의 고침·망침 수와 f(바뀐 예측 비율). v15 개정(design 11장 1): 모든 Δ에 함께 적음."""
    a, b, yy = new[f0], ref[f0], y[f0]
    return int(((b != yy) & (a == yy)).sum()), int(((b == yy) & (a != yy)).sum()), float((a != b).mean())


NOISE = 0.007  # design 11장 1: |Δ| < +0.007이면 "잡음 안"


def dtxt(d, fix=None, brk=None, f=None):
    t = f"{d:+.4f}"
    if fix is not None:
        t += f" (고침 {fix} / 망침 {brk}, f {f:.3f})"
    return t + (" 잡음 안" if abs(d) < NOISE else "")


def load_group(p0_dir, g):
    """노트북 산출 npz(2,699행, fold 0 행만 값)를 읽고 T9(fold·y·ids)와 fold 0 행만 값이 있는지 확인. fold 0 로짓(f0 순서)을 돌려줌."""
    p = p0_dir / f"ntl_lora_{TAGS[g]}_oof.npz"
    z = np.load(p)
    t9 = dict(fold=bool((z["fold"] == fold).all()), y=bool((z["y"] == y).all()), ids=bool((z["ids"].astype(str) == D["ids"].astype(str)).all()))
    assert all(t9.values()), f"{p}: T9 어긋남 {t9}"
    nz = np.abs(z["oof"]).sum(1) > 0
    assert nz[f0].all() and np.isfinite(z["oof"]).all(), f"{p}: fold 0 행에 값이 없거나 비정상 로짓"
    return z["oof"][f0].astype(np.float32), dict(t9=t9, other_rows_zero=bool(not nz[fold != 0].any()),
                                                 mtime=time.strftime("%F %T", time.localtime(p.stat().st_mtime)))


def evaluate(p0_dir, verbose=True, write_combined=False):
    say = print if verbose else (lambda *a, **k: None)
    p0_dir = Path(p0_dir)
    R, SK, INFO = {}, {}, {}
    for g in GROUPS:
        z0, INFO[g] = load_group(p0_dir, g)
        R[g], SK[g], full = lora_metrics(z0)
        R[g]["z0"] = z0
        if write_combined:  # sim_h48.py --p0 입력: V11 OOF에서 fold 0 행만 이 군 로짓으로 바꾼 것
            cd = p0_dir / "combined"
            cd.mkdir(exist_ok=True)
            np.savez(cd / f"ntl_lora_{TAGS[g]}_oof.npz", oof=full, y=y, fold=fold, ids=D["ids"].astype(str))
    for g in GROUPS:
        s = g.split("_")[1]
        R[g]["fix_c0"], R[g]["brk_c0"] = fix_break(SK[g], SK[f"C0_{s}"])
    AM = {g: np.zeros(len(y), int) for g in GROUPS}  # 단독 예측(fold 0 행만 씀)
    for g in GROUPS:
        AM[g][f0] = R[g]["z0"].argmax(1)
    AM_V11 = D["lora"].argmax(1)
    D_ = {}
    for s in SEEDS:
        h, c = R[f"H48_{s}"], R[f"C0_{s}"]
        D_[s] = dict(ba=h["ba"] - c["ba"], sk=h["sk"] - c["sk"], fix=h["fix_c0"], brk=h["brk_c0"], fix_minus_break=h["fix_c0"] - h["brk_c0"],
                     pair_acc=h["pair_acc"] - c["pair_acc"], ba_vs_v11=h["ba"] - R6_REF["V11"]["ba"], sk_vs_v11=h["sk"] - R6_REF["V11"]["sk"])
        g, c0 = f"H48_{s}", f"C0_{s}"
        D_[s]["ba_fix"], D_[s]["ba_brk"], D_[s]["ba_f"] = fbf(AM[g], AM[c0])
        D_[s]["sk_f"] = fbf(SK[g], SK[c0])[2]
        D_[s]["ba_fix_v11"], D_[s]["ba_brk_v11"], D_[s]["ba_f_v11"] = fbf(AM[g], AM_V11)
        D_[s]["sk_fix_v11"], D_[s]["sk_brk_v11"], D_[s]["sk_f_v11"] = fbf(SK[g], BASE_SK)
    mean = lambda k: (D_[42][k] + D_[43][k]) / 2  # noqa: E731
    P = {"P0-a": dict(value=mean("ba"), rule="단독 BA Δ 두 시드 평균 > 0", ok=bool(mean("ba") > 0)),
         "P0-b": dict(value=mean("sk"), rule="fold 0 SK BA Δ 두 시드 평균 > 0", ok=bool(mean("sk") > 0)),
         "P0-c": dict(value=D_[42]["fix_minus_break"] + D_[43]["fix_minus_break"], rule="SK (고침 − 망침) 두 시드 합 > 0",
                      ok=bool(D_[42]["fix_minus_break"] + D_[43]["fix_minus_break"] > 0))}
    p0 = all(v["ok"] for v in P.values())

    # 함께 보고: Stage 1b 곡선·손실 (산출이 있을 때)
    extra = {}
    cv = p0_dir / "curve_stage1b.csv"
    if cv.exists():
        c = pd.read_csv(cv)
        extra["curve"] = c.to_dict("records")
        end = c[c.step == c.n_steps]
        if len(end):
            extra["stage1b_fold0_ba"] = float(end.fold0_ba.iloc[-1])
        st0 = c[c.step == 0]
        if len(st0):
            extra["v9_stage1_fold0_ba_T2"] = float(st0.fold0_ba.iloc[0])
    lg = p0_dir / "H48_42.log"
    if lg.exists():
        m = re.findall(r"stage1 fold 0 BA: ([\d.]+)", lg.read_text(errors="replace"))
        if m:
            extra["stage1b_fold0_ba_log"] = float(m[-1])
    ll = p0_dir / "loss_stage1b.csv"
    if ll.exists():
        l_ = pd.read_csv(ll)
        dn = l_[l_.event == "done"]
        if len(dn):
            extra["stage1b_end_loss"] = float(dn.loss_ema.iloc[-1])
        extra["loss_events"] = l_.event.value_counts().to_dict()
    # T6: v14-H14 C0 (Kaggle) 대비
    T6 = {}
    for s in SEEDS:
        h14 = ROOT / f"out/v14/H14/p0/h14_C0_{s}_fold0.npz"
        if h14.exists():
            zh = np.load(h14)
            assert (zh["idx"] == f0).all()
            bh = float(bas(y[f0], zh["logits"].argmax(1)))
            T6[f"C0_{s}"] = dict(ba_h48=R[f"C0_{s}"]["ba"], ba_h14=bh, diff=R[f"C0_{s}"]["ba"] - bh, ok=abs(R[f"C0_{s}"]["ba"] - bh) <= 0.005,
                                 logit_maxabs=float(np.abs(zh["logits"] - R[f"C0_{s}"]["z0"]).max()),
                                 argmax_agree=float((zh["logits"].argmax(1) == R[f"C0_{s}"]["z0"].argmax(1)).mean()))

    say("\n== 군별 fold 0 (540행) 지표 (SK = fold 0 행만 바꾼 V11 블렌드 → 게이트 → Sinkhorn)")
    say(f"{'군':<7} {'단독 BA':>8} {'4쌍 정확도':>10} {'SK BA':>7} {'고침/망침 vs V11':>16} {'고침/망침 vs C0_s':>17}")
    for g in GROUPS:
        r = R[g]
        vc = f"{r['fix_c0']}/{r['brk_c0']}" if g.startswith("H48") else "-"
        say(f"{g:<7} {r['ba']:>8.4f} {r['pair_acc']:>10.4f} {r['sk']:>7.4f} {str(r['fix_v11']) + '/' + str(r['brk_v11']):>16} {vc:>17}")
    say(f"{'V11':<7} {R6_REF['V11']['ba']:>8.4f} {R6_REF['V11']['pair_acc']:>10.4f} {R6_REF['V11']['sk']:>7.4f} (기준, H14 s2_ref)")
    say("\n== 목표 4쌍 쌍 안 정확도 (쌍별, 각 60행)")
    for g in GROUPS:
        say(f"  {g:<7} " + " | ".join(f"{k} {v['acc']:.3f}" for k, v in R[g]["pairs"].items()))
    say("\n== 입력 점검 (T9: fold·y·ids = analysis_v10·v4, fold 0 밖 행은 0)")
    for g in GROUPS:
        say(f"  {g:<7} {INFO[g]}")
    say(f"\n== 같은 시드 Δ (H48_s − C0_s) / H48_s − V11 (fold 0 540행; 고침·망침·f = 바뀐 예측 비율, |Δ| < {NOISE}이면 잡음 안)")
    for s in SEEDS:
        d = D_[s]
        say(f"  seed {s} H48 − C0: 단독 BA {dtxt(d['ba'], d['ba_fix'], d['ba_brk'], d['ba_f'])} | SK BA {dtxt(d['sk'], d['fix'], d['brk'], d['sk_f'])}"
            f" | 4쌍 정확도 {dtxt(d['pair_acc'])}")
        say(f"  seed {s} H48 − V11: 단독 BA {dtxt(d['ba_vs_v11'], d['ba_fix_v11'], d['ba_brk_v11'], d['ba_f_v11'])}"
            f" | SK BA {dtxt(d['sk_vs_v11'], d['sk_fix_v11'], d['sk_brk_v11'], d['sk_f_v11'])}")
    for s in SEEDS:
        c0 = f"C0_{s}"
        cf = fbf(SK[c0], BASE_SK)
        say(f"  seed {s} C0 − V11 (커널 재현 차이): SK BA {dtxt(R[c0]['sk'] - R6_REF['V11']['sk'], *cf)}")
    say("\n== 함께 보고 (조건 아님)")
    say(f"  Stage 1b만 fold 0 BA: 곡선 {extra.get('stage1b_fold0_ba')}, 로그 {extra.get('stage1b_fold0_ba_log')} (v9 Stage 1만 {V9_S1_FOLD0})")
    say(f"  T2 불러온 v9 Stage 1만 fold 0 BA (곡선 0%): {extra.get('v9_stage1_fold0_ba_T2')} (기대 0.5611 ± 0.003)")
    say(f"  Stage 1b 끝 손실(이동 평균): {extra.get('stage1b_end_loss')} (v9 끝 {V9_END_LOSS}) | 손실 기록 사건 {extra.get('loss_events')}")
    for k, v in T6.items():
        say(f"  T6 {k}: 단독 BA H48 커널 {v['ba_h48']:.4f} vs v14-H14 Kaggle {v['ba_h14']:.4f}, 차이 {v['diff']:+.4f} (≤ 0.005 -> "
            f"{'같음' if v['ok'] else '넘음, 기록만'}) | 로짓 최대 차이 {v['logit_maxabs']:.4f}, argmax 일치 {v['argmax_agree']:.4f}")
    say("  G2 경로 Δ(fold 0 행만 바꾼 식): sim_h48.py --p0 로그")
    say("\n== P0 판정 입력 (design 5장, 문턱은 실행 전 고정. 판정은 S2)")
    for k, v in P.items():
        val = v["value"]
        vs = dtxt(val) if isinstance(val, float) else f"{val:+d}"
        say(f"  {k}: {vs} | 기준 {v['rule']} -> {'참' if v['ok'] else '거짓'}")
    say(f"  P0 (P0-a·b·c 모두 참): {'참' if p0 else '거짓'}")
    for g in GROUPS:
        R[g].pop("z0")
    return dict(groups=R, delta=D_, P0=P, p0=p0, extra=extra, T6=T6, inputs=INFO)


def r6():
    """H14 s2_ref 표(V11·S43·S44 줄)를 같은 코드로 다시 냄."""
    rows, ok = {}, True
    for k, z in (("V11", D["lora"]), ("S43", np.load(ROOT / "out/v12/H4/s43/ntl_lora_v12h4_s43_oof.npz")["oof"]),
                 ("S44", np.load(ROOT / "out/v12/H4/s44/ntl_lora_v12h4_s44_oof.npz")["oof"])):
        r, _, _ = lora_metrics(z[f0])
        got = dict(ba=round(r["ba"], 4), pair_acc=round(r["pair_acc"], 4), sk=round(r["sk"], 4),
                   fix=None if k == "V11" else r["fix_v11"], brk=None if k == "V11" else r["brk_v11"])
        same = got == R6_REF[k]
        ok &= same
        print(f"  R6 {k}: {got} | H14 s2_ref {R6_REF[k]} -> {'같음' if same else '다름'}")
        rows[k] = r
    return ok, rows


def make_fake(dst, logits_by_group):
    """selftest용 가짜 P0 폴더: 노트북 산출과 같은 모양(2,699행, fold 0 행만 값)."""
    dst.mkdir(parents=True, exist_ok=True)
    for g, lo in logits_by_group.items():
        oof = np.zeros((len(y), 18), np.float32)
        oof[f0] = lo[f0]
        np.savez(dst / f"ntl_lora_{TAGS[g]}_oof.npz", oof=oof, test=np.zeros((3, 18), np.float32), y=y, fold=fold,
                 ids=D["ids"].astype(str), test_ids=np.array(["a", "b", "c"]))


print("### H48 P0 평가 시작", time.strftime("%F %T"), "| selftest" if args.selftest else f"| {args.p0_dir}", flush=True)
print(f"V11 fold 0 SK BA {bas(y[f0], BASE_SK[f0]):.4f}, 단독 BA {bas(y[f0], D['lora'][f0].argmax(1)):.4f}")
if args.selftest:
    print("== 재현 점검 (selftest)")
    ok6, rows = r6()
    st = OUT / "selftest_p0"
    s43 = np.load(ROOT / "out/v12/H4/s43/ntl_lora_v12h4_s43_oof.npz")["oof"]
    s44 = np.load(ROOT / "out/v12/H4/s44/ntl_lora_v12h4_s44_oof.npz")["oof"]
    make_fake(st / "same", {g: D["lora"] for g in GROUPS})
    res = evaluate(st / "same", verbose=True)
    zero = all(v == 0 for s in SEEDS for k, v in res["delta"][s].items() if k not in ("ba_vs_v11", "sk_vs_v11"))  # 고침·망침·f 포함
    zero &= all(abs(res["delta"][s]["ba_vs_v11"]) < 5e-5 and abs(res["delta"][s]["sk_vs_v11"]) < 5e-5 for s in SEEDS)  # R6_REF는 4자리 반올림
    ok5 = zero and all(res["delta"][s]["fix"] == 0 and res["delta"][s]["brk"] == 0 for s in SEEDS) and not res["p0"]
    print(f"  R5 H48_s = C0_s = V11: 모든 Δ 0 {zero}, 고침 = 망침 = 0 {[(res['delta'][s]['fix'], res['delta'][s]['brk']) for s in SEEDS]}, "
          f"P0 거짓 {not res['p0']} -> {'맞음' if ok5 else '틀림'}")
    make_fake(st / "s43", {"C0_42": D["lora"], "H48_42": s43, "C0_43": D["lora"], "H48_43": s44})
    res2 = evaluate(st / "s43", verbose=False)
    fb = [(res2["delta"][s]["fix"], res2["delta"][s]["brk"]) for s in SEEDS]
    ok5b = (fb == [(4, 10), (4, 8)] and abs(res2["delta"][42]["ba"] - (rows["S43"]["ba"] - rows["V11"]["ba"])) < 1e-12
            and abs(res2["P0"]["P0-a"]["value"] - ((rows["S43"]["ba"] + rows["S44"]["ba"]) / 2 - rows["V11"]["ba"])) < 1e-12)
    print(f"  R5b C0 = V11, H48_42 = S43, H48_43 = S44: 고침/망침 vs C0 {fb} (기대 R6 [(4, 10), (4, 8)]), Δ 단독 BA 평균 = R6 차 -> "
          f"{'맞음' if ok5b else '틀림'}")
    shutil.rmtree(st, ignore_errors=True)  # 이 selftest가 만든 가짜 폴더만 지움
    allok = ok6 and ok5 and ok5b
    print(f"  selftest {'통과' if allok else '실패'} (R5 {ok5}, R5b {ok5b}, R6 {ok6})")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(R5=ok5, R5b=ok5b, R6=ok6), open(OUT / "p0_eval_selftest.json", "w"), indent=1)
    if not allok:
        print("### H48 P0 평가 실패 (selftest)")
        sys.exit(1)
else:
    res = evaluate(args.p0_dir, write_combined=True)
    json.dump(res, open(OUT / "p0.json", "w"), indent=1, ensure_ascii=False, default=float)
    print("저장:", OUT / "p0.json", "| fold 0 행만 바꾼 OOF:", Path(args.p0_dir) / "combined")
print(f"### H48 P0 평가 끝 ({(time.time() - T0) / 60:.1f}분)", flush=True)
