"""실험 14-H37 P0 평가 (design.md 5.1 지표, 5.2 P0-1 ~ P0-3 입력 줄, 5.3 R1 ~ R6). CPU만, 재학습 없음. 대회 지문 원문은 출력하지 않습니다.
틀: analysis_v14/H30_tta/h30_p0_eval.py (하이브리드 fold 0 교체 SK, bootstrap, 고침/망침, R1 규칙, R4, selftest).

입력 (out/v14/H37/p0/, Colab 산출물): h37_fold0.npz (ids, y, rows, prompt, logits_<군>, z_<군>, u_H37_42, u_H37_1042, z_stage1b),
  h37_train.json, h37_gpu.log (R2), deb_curve_v14h37.csv, h37_steps_v14h37.csv. 군: C0_42, H37_42, C0_1042, H37_1042, R_42.
비교 (읽기만): V11 = out/v11/H4/ntl_deb_v11h4_oof.npz (md5 0a60a248…), n-gram·LoRA = analysis_v10/oof_v10.npz, fold = analysis_v4/oof_v4.npz.
단독 BA = fold 0 540행 argmax BA. 하이브리드 H_X = V11 DeBERTa OOF에서 fold 0 행만 X로 바꿈 -> h1lib Blend(분기별 온도 OOF NLL 최소, 0.6/0.2/0.2,
  회사 게이트 fold 밖 LR) -> sinkhorn_balance(ρ 0.35, 2,699행) -> argmax, fold 0 540행 SK BA. Δ_s = H_{H37_s} − H_{C0_s}(같은 시드).
  fold 0 30프롬프트 단위 paired bootstrap 1,000회(seed 0) P(Δ > 0).
고침/망침 = fold 0에서 H_{C0_s} SK 오답 -> H_{H37_s} 정답(고침), 반대(망침). 참고로 vs H_V11.
표현 진단 = s2_ref.py의 diag 그대로 (D1 같은 라벨·다른 프롬프트 cos, D2 다른 라벨·같은 프롬프트 cos, gap = D2 − D1, NN 최근접 같은 라벨 비율).
목표 4쌍 = v14-H14 정의: 쌍 안 정확도(정답이 A 또는 B인 행에서 로짓 z[A] > z[B]가 정답 쪽인지, 4쌍 합침), 쌍 AUC(z[A] − z[B]로 줄 세운 AUC, 정답 A 양성).
P0-1 H37_s 원 특징 z에서 D1 > 0.8 이고 D2 > 0.8이면 붕괴 -> 두 시드 모두 해당 없음이어야 참. P0-2 SK Δ 두 시드 평균 > 0. P0-3 두 시드 합 고침 > 망침.
R1 R_42 단독 BA vs 0.6019 (±0.004 맞음, [0.5979, 0.6188] 재학습 잡음 범위, 밖이면 판정 안 함; R_42가 없으면 C0_42).
R2 학습 로그. R3 NaN/inf, 건너뜀, overflow. R4 H_V11 전체 SK 0.6446, M2 0.6420 (±0.0005). R5 Stage 1b z 진단 = 설계 1.2절 (±0.003).
--selftest (R6): H37 로짓 = C0 로짓으로 넣음 -> 모든 Δ 정확히 0, 고침 = 망침 = 0. h37_fold0.npz가 없으면 모든 군 로짓 = V11 fold 0,
  z = Stage 1b 특징(out/v14/H8/emb/train_emb.npy)으로 가짜 입력을 만듦 (GPU 실행 전 점검용).
사용: .venv/bin/python -I -W ignore analysis_v14/H37_xp_supcon/p0_eval.py [--selftest] [--dir out/v14/H37/p0]
끝 표시: "### H37 P0 평가 끝" (selftest: "### H37 P0 selftest 끝"), 실패: "### H37 P0 평가 실패".
"""
import argparse
import hashlib
import json
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12" / "H1_blend_w"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from h1lib import DEB_PATHS, LABELS, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from s2_ref import diag  # noqa: E402  (S2 기준 계산의 함수 그대로)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--dir", default=str(ROOT / "out/v14/H37/p0"))
args = ap.parse_args()
P = Path(args.dir)
NPZ, TJSON, GLOG = P / "h37_fold0.npz", P / "h37_train.json", P / "h37_gpu.log"
CURVE, STEPS = P / "deb_curve_v14h37.csv", P / "h37_steps_v14h37.csv"
OUT_JSON = ROOT / "out/v14/H37" / ("p0_eval_selftest.json" if args.selftest else "p0_eval.json")
FAIL = "### H37 P0 평가 실패"
T0 = time.time()
V11_F0, C0H5_F0, R1_TOL = 0.6019, 0.6148, 0.004
R4_REF, R4_TOL = dict(SK=0.6446, M2=0.6420), 0.0005
R5_REF, R5_TOL = dict(d1=0.6483, d2=0.2582, nn=0.5074), 0.003
V11_MD5 = "0a60a248727c24690b0f29f8a5097108"
STAGE1_MD5 = "7e8c71a25a23d3d0ec04957bab563d6c"
SEEDS = [42, 1042]
ARMS = ["C0_42", "H37_42", "C0_1042", "H37_1042", "R_42"]
EXP_STEPS = dict(C0_42=273, H37_42=273, C0_1042=272, H37_1042=272, R_42=270)
EXP_SEED = dict(C0_42=42, H37_42=42, C0_1042=1042, H37_1042=1042, R_42=42)
T4 = [("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("glm-5.3", "glm-5.3-flash"), ("gemini-3.7-flash", "gemini-3.8-flash")]
L2I = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
N_BOOT = 1000


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}분]", *a, flush=True)


def stop(msg, code=2):
    say(f"{FAIL}: {msg}")
    sys.exit(code)


def tf(v):
    return "참" if v else "거짓"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def fast_ba(y, p):
    """balanced accuracy (있는 라벨의 recall 평균). 중복 행(bootstrap)은 가중치처럼 셈 = sklearn과 같음."""
    tot = np.bincount(y, minlength=K)
    hit = np.bincount(y[p == y], minlength=K)
    m = tot > 0
    return float((hit[m] / tot[m]).mean())


def pair_stats(z, yy):
    """v14-H14 p0_eval.py pair_stats와 같은 정의 (로짓 z[A] − z[B])."""
    out, hit, n = {}, 0.0, 0
    for a, b in T4:
        ia, ib = L2I[a], L2I[b]
        r = np.isin(yy, [ia, ib])
        d = z[r, ia].astype(np.float64) - z[r, ib].astype(np.float64)
        acc = np.mean((d > 0) == (yy[r] == ia))
        auc = roc_auc_score(yy[r] == ia, d)
        out[f"{a}|{b}"] = dict(acc=float(acc), auc=float(auc), n=int(r.sum()))
        hit += acc * r.sum()
        n += r.sum()
    return out, float(hit / n), float(np.mean([v["auc"] for v in out.values()]))


def r2_check(tj):
    """R2: 학습 로그 (행 2,159, n_steps 273/272/270, warmup 27, lr 1e-5 / 2e-4, 배치 seed, 시작 md5, float16, fold = oof_v4, H37 같은 프롬프트 쌍 합 0)."""
    if not GLOG.exists():
        say(f"R2: {GLOG} 없음 -> 틀림")
        return False, {}
    s = GLOG.read_text(encoding="utf-8", errors="replace")
    items = []
    for arm in ARMS:
        m = re.search(rf"\[deb-stage2-fold0-{arm}\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e+-]+) / 헤드 ([\d.e+-]+) \| 배치 seed (\d+)", s)
        md = re.search(rf"\[deb-stage2-fold0-{arm}\] 완료: (\d+)스텝", s)
        if not m:
            items.append((f"{arm} 학습 줄", False, "없음"))
            continue
        good = (m.group(1) == "2,159" and int(m.group(2)) == EXP_STEPS[arm] and m.group(3) == "27" and float(m.group(4)) == 1e-5
                and float(m.group(5)) == 2e-4 and int(m.group(6)) == EXP_SEED[arm] and md is not None and int(md.group(1)) == EXP_STEPS[arm])
        items.append((f"{arm}", good, f"행 {m.group(1)}, 스텝 {m.group(2)} (기대 {EXP_STEPS[arm]}), warmup {m.group(3)}, lr {m.group(4)} / {m.group(5)}, "
                      f"배치 seed {m.group(6)}, 완료 {md.group(1) if md else '없음'}"))
    mm = re.search(r"시작 가중치 .* md5 ([0-9a-f]{32})", s)
    mp = re.search(r"연산 정밀도 (\S+)", s)
    mf = re.search(r"fold별 검증 행 수: (\[[\d, ]+\])", s)
    items += [("시작 md5", bool(mm and mm.group(1) == STAGE1_MD5), mm and mm.group(1)),
              ("연산 정밀도", bool(mp and mp.group(1) == "torch.float16"), mp and mp.group(1)),
              ("fold = oof_v4", bool(mf and mf.group(1) == "[540, 540, 540, 539, 540]"), mf and mf.group(1))]
    for arm in ("H37_42", "H37_1042", "C0_42", "C0_1042"):
        a = tj.get("arms", {}).get(arm, {})
        sp = a.get("same_prompt_pairs_total")
        items.append((f"{arm} 같은 프롬프트 쌍 합", sp == 0, sp))
    for k, okk, txt in items:
        say(f"  R2 {k}: {txt} -> {'맞음' if okk else '틀림'}")
    ok = all(bool(o) for _, o, _ in items)
    say(f"  R2 -> {'맞음' if ok else '틀림'}")
    return ok, {k: str(t) for k, _, t in items}


def make_fake(D, v11, f0):
    """selftest용 가짜 입력: 모든 군 로짓 = V11 fold 0, z = Stage 1b 특징(v14-H8), u = z 앞 128열."""
    E = np.load(ROOT / "out/v14/H8/emb/train_emb.npy")[f0]
    out = dict(ids=D["ids"][f0], y=D["y"][f0], rows=f0, prompt=D["pid"][f0].astype(str), z_stage1b=E.astype(np.float16))
    for a in ARMS:
        out[f"logits_{a}"] = v11[f0].copy()
        out[f"z_{a}"] = E.astype(np.float16)
    for s in SEEDS:
        out[f"u_H37_{s}"] = E[:, :128].astype(np.float16)
    return out


def main():
    say(f"== H37 P0 평가 시작 ({'selftest R6' if args.selftest else '본'}) ==")
    if md5(DEB_PATHS["H4"]) != V11_MD5:
        stop("V11 OOF md5 다름")
    D = load_base()
    y, folds, pid = D["y"], D["folds"], D["pid"]
    v11 = load_deb(DEB_PATHS["H4"], D).astype(np.float32)
    f0 = folds[0][1]
    yf = y[f0]
    pf = pid[f0]
    res = {"mode": "selftest" if args.selftest else "main"}
    tj = {}
    if NPZ.exists():
        z = dict(np.load(NPZ))
        say(f"입력 {NPZ}: {NPZ.stat().st_size:,}B, md5 {md5(NPZ)}, 수정 {time.strftime('%F %T', time.localtime(NPZ.stat().st_mtime))}, 키 {sorted(z)}")
        if TJSON.exists():
            tj = json.loads(TJSON.read_text())
    elif args.selftest:
        say(f"{NPZ} 없음: selftest는 가짜 입력(모든 군 = V11 fold 0 로짓, z = Stage 1b 특징)을 씁니다.")
        z = make_fake(D, v11, f0)
    else:
        stop(f"{NPZ} 없음")
    if not ((z["ids"] == D["ids"][f0]).all() and (z["y"] == yf).all() and (z["rows"] == f0).all() and (z["prompt"] == pf.astype(str)).all()):
        stop("npz ids/y/rows/prompt가 oof_v4 fold 0과 다름")
    arms = [a for a in ARMS if f"logits_{a}" in z]
    missing = [a for a in ARMS if a not in arms]
    if missing:
        say(f"주의: 없는 군 {missing} (시간 멈춤일 수 있음)")
    for need in ("C0_42", "H37_42", "C0_1042", "H37_1042"):
        if need not in arms:
            stop(f"판정 군 {need} 없음: 설계 4장에 따라 판정하지 않음")
    L = {a: z[f"logits_{a}"].astype(np.float32) for a in arms}
    Z = {a: z[f"z_{a}"].astype(np.float32) for a in arms}
    U = {f"H37_{s}": z[f"u_H37_{s}"].astype(np.float32) for s in SEEDS if f"u_H37_{s}" in z}
    if "z_stage1b" in z:
        Z["stage1b"] = z["z_stage1b"].astype(np.float32)
    if args.selftest:
        for s in SEEDS:
            L[f"H37_{s}"] = L[f"C0_{s}"].copy()
        say("R6 selftest: H37 로짓 = 같은 시드 C0 로짓")

    # ---- R2, R3
    if not args.selftest:
        r2, r2d = r2_check(tj)
        res["R2"] = dict(ok=r2, items=r2d)
    bad = {k: int((~np.isfinite(v)).sum()) for k, v in L.items()}
    sk_ = {a: tj.get("arms", {}).get(a, {}).get("skipped") for a in arms}
    ov_ = {a: tj.get("arms", {}).get(a, {}).get("overflow") for a in arms}
    r3 = all(v == 0 for v in bad.values()) and (args.selftest or (all(v == 0 for v in sk_.values()) and all(v is not None and v <= 3 for v in ov_.values())))
    say(f"R3 로짓 NaN/inf {bad} | 비정상 손실 건너뜀 {sk_} (0) | fp16 overflow 건너뜀 {ov_} (≤ 3) -> {'맞음' if r3 else '틀림'}"
        + ("" if r3 or args.selftest else " (S2에 알림)"))
    res["R3"] = dict(ok=bool(r3), nonfinite=bad, skipped=sk_, overflow=ov_)

    # ---- 단독 BA, R1
    b1 = {a: bas(yf, L[a].argmax(1)) for a in arms}
    b1["V11"] = bas(yf, v11[f0].argmax(1))
    r1_arm = "R_42" if "R_42" in arms else "C0_42"
    d = b1[r1_arm] - V11_F0
    lo_, hi_ = min(V11_F0, C0H5_F0) - R1_TOL, max(V11_F0, C0H5_F0) + R1_TOL
    r1 = "맞음" if abs(d) <= R1_TOL else ("재학습 잡음 범위" if lo_ <= b1[r1_arm] <= hi_ else "범위 밖")
    say(f"R1 {r1_arm} fold 0 단독 BA {b1[r1_arm]:.4f} vs V11 {V11_F0} (재계산 {b1['V11']:.4f}) -> 차이 {d:+.4f} -> {r1} "
        f"(±{R1_TOL} 맞음, [{lo_:.4f}, {hi_:.4f}] 재학습 잡음 범위)" + ("" if r1_arm == "R_42" else " | R_42가 없어 C0_42에 적용"))
    res["R1"] = dict(arm=r1_arm, ba=b1[r1_arm], v11=b1["V11"], diff=d, verdict=r1)
    if r1 == "범위 밖" and not args.selftest:
        say("R1 범위 밖: 설계 5.3절 규칙에 따라 판정하지 않음(아래 숫자는 참고). S3가 S2에 알림.")

    # ---- R5
    if "stage1b" in Z:
        d1, d2, gap, nn = diag(Z["stage1b"], pf, yf)
        r5 = abs(d1 - R5_REF["d1"]) <= R5_TOL and abs(d2 - R5_REF["d2"]) <= R5_TOL and abs(nn - R5_REF["nn"]) <= R5_TOL
        say(f"R5 Stage 1b z (VM) 진단: D1 {d1:.4f} (기대 0.6483) | D2 {d2:.4f} (기대 0.2582) | NN {nn:.4f} (기대 0.5074) | ±{R5_TOL} -> {'맞음' if r5 else '틀림'}")
        res["R5"] = dict(ok=bool(r5), d1=d1, d2=d2, nn=nn)
    else:
        say("R5: z_stage1b 없음 -> 틀림")
        res["R5"] = dict(ok=False)

    # ---- 하이브리드
    cache = {}

    def run_hyb(name, X0):
        deb = v11.copy()
        deb[f0] = X0
        b = Blend(D["ng"], D["lora"], deb, y, folds)
        G = b.gate(b.blend(W_BASE))
        S = sinkhorn_balance(G)
        cache[name] = dict(sk=S.argmax(1), gate=G.argmax(1), T=b.T)
    t = time.time()
    run_hyb("V11", v11[f0])
    for a in arms:
        run_hyb(a, L[a])
    say(f"하이브리드 {len(cache)}개 Blend·게이트·SK {time.time() - t:.0f}초 | 온도 V11 {cache['V11']['T']} / C0_42 {cache['C0_42']['T']} / H37_42 {cache['H37_42']['T']}")
    skf = {k: fast_ba(yf, v["sk"][f0]) for k, v in cache.items()}
    up = np.unique(pf)
    rows_of = [np.where(pf == p)[0] for p in up]
    rng = np.random.default_rng(0)
    picks = [np.concatenate([rows_of[i] for i in rng.integers(0, len(up), len(up))]) for _ in range(N_BOOT)]

    def boot(xa, xb):
        pa_, pb_ = cache[xa]["sk"][f0], cache[xb]["sk"][f0]
        ds = np.array([fast_ba(yf[r], pa_[r]) - fast_ba(yf[r], pb_[r]) for r in picks])
        return dict(p=float((ds > 0).mean()), lo=float(np.quantile(ds, 0.025)), hi=float(np.quantile(ds, 0.975)))

    def fixbrk(xa, xb):
        pa_, pb_ = cache[xa]["sk"][f0], cache[xb]["sk"][f0]
        return int(((pb_ != yf) & (pa_ == yf)).sum()), int(((pb_ == yf) & (pa_ != yf)).sum()), int((pa_ != pb_).sum())

    # ---- 시드별 (판정 입력)
    say("== 시드별: 단독 BA, 교체 블렌드 fold 0 SK, 고침/망침 (H37_s vs C0_s 같은 시드) ==")
    per = {}
    for s in SEEDS:
        h, c = f"H37_{s}", f"C0_{s}"
        dsk = skf[h] - skf[c]
        bb = boot(h, c)
        fx, bk, ch = fixbrk(h, c)
        fxv, bkv, chv = fixbrk(h, "V11")
        per[s] = dict(b1_h=b1[h], b1_c=b1[c], b1_d=b1[h] - b1[c], sk_h=skf[h], sk_c=skf[c], d=dsk, boot=bb, fix=fx, brk=bk, changed=ch,
                      d_v11=skf[h] - skf["V11"], boot_v11=boot(h, "V11"), fix_v11=fxv, brk_v11=bkv, c0_d_v11=skf[c] - skf["V11"])
        say(f"  시드 {s}: 단독 BA H37 {b1[h]:.4f} / C0 {b1[c]:.4f} (Δ {b1[h] - b1[c]:+.4f}) | SK fold 0 H_H37 {skf[h]:.4f} / H_C0 {skf[c]:.4f} -> "
            f"Δ {dsk:+.4f} ({dsk:+.6f}), bootstrap(30프롬프트, {N_BOOT}회, seed 0) P(Δ>0) {bb['p']:.3f}, 95% [{bb['lo']:+.4f}, {bb['hi']:+.4f}] | "
            f"고침 {fx} / 망침 {bk} (바뀜 {ch})")
        say(f"      참고 vs H_V11 ({skf['V11']:.4f}): H_H37 − V11 {skf[h] - skf['V11']:+.4f} (P {per[s]['boot_v11']['p']:.3f}), 고침 {fxv} / 망침 {bkv} | "
            f"H_C0 − V11 {skf[c] - skf['V11']:+.4f}")
    dmean = float(np.mean([per[s]["d"] for s in SEEDS]))
    fx_sum, bk_sum = sum(per[s]["fix"] for s in SEEDS), sum(per[s]["brk"] for s in SEEDS)
    res["per_seed"] = per
    res["b1"] = b1
    res["sk_f0"] = skf
    res["sk_all"] = {k: bas(y, v["sk"]) for k, v in cache.items()}
    res["gate_f0"] = {k: fast_ba(yf, v["gate"][f0]) for k, v in cache.items()}

    # ---- 표현 진단
    say("== 표현 진단 (s2_ref.diag, fold 0 540행; 원 특징 L2 정규화 / fold 0 평균 뺌; NN 우연 0.0556) ==")
    DG = {}
    feats = [("stage1b", Z.get("stage1b"))] + [(a, Z[a]) for a in ["R_42", "C0_42", "H37_42", "C0_1042", "H37_1042"] if a in Z] \
        + [(f"{a} u", U[a]) for a in ["H37_42", "H37_1042"] if a in U]
    say("| 특징 | 원 D1 | 원 D2 | 원 gap | 원 NN | 평균 뺌 D1 | 평균 뺌 D2 | 평균 뺌 gap | 평균 뺌 NN | 붕괴(원 D1 > 0.8 이고 D2 > 0.8) |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for name, F in feats:
        if F is None:
            continue
        r = diag(F, pf, yf)
        c = diag(F.astype(np.float64) - F.astype(np.float64).mean(0), pf, yf)
        col = r[0] > 0.8 and r[1] > 0.8
        DG[name] = dict(raw=r, cen=c, collapse=bool(col))
        say(f"| {name} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:+.4f} | {r[3]:.4f} | {c[0]:.4f} | {c[1]:.4f} | {c[2]:+.4f} | {c[3]:.4f} | {'예' if col else '아니오'} |")
    res["diag"] = DG

    # ---- P0 입력 줄
    col_any = [s for s in SEEDS if DG.get(f"H37_{s}", {}).get("collapse")]
    p1 = not col_any
    p2 = dmean > 0
    p3 = fx_sum > bk_sum
    res.update({"P0-1": bool(p1), "P0-2": bool(p2), "P0-3": bool(p3), "dmean": dmean, "fix_sum": fx_sum, "brk_sum": bk_sum})
    say("P0-1 입력: H37_s 원 특징 z 붕괴(D1 > 0.8 이고 D2 > 0.8): " + ", ".join(
        f"시드 {s} D1 {DG[f'H37_{s}']['raw'][0]:.4f} / D2 {DG[f'H37_{s}']['raw'][1]:.4f} -> {'붕괴' if DG[f'H37_{s}']['collapse'] else '해당 없음'}" for s in SEEDS)
        + f" -> {tf(p1)}")
    say(f"P0-2 입력: 교체 블렌드 fold 0 SK Δ(H37_s − C0_s) 시드 42 {per[42]['d']:+.4f}, 시드 1042 {per[1042]['d']:+.4f}, 두 시드 평균 {dmean:+.4f} ({dmean:+.6f}) > 0 -> {tf(p2)}")
    say(f"P0-3 입력: 두 시드 합 고침 {fx_sum} (42: {per[42]['fix']}, 1042: {per[1042]['fix']}) > 망침 {bk_sum} (42: {per[42]['brk']}, 1042: {per[1042]['brk']}) -> {tf(p3)}")
    print(f"P0 입력 줄: P0-1 {tf(p1)} | P0-2 {tf(p2)} (Δ 평균 {dmean:+.4f}) | P0-3 {tf(p3)} (고침 {fx_sum} / 망침 {bk_sum}) | R1 {r1} | 셋 다 참: {tf(p1 and p2 and p3)}",
          flush=True)

    # ---- 함께 보고
    say("== 함께 보고 (판정 무관) ==")
    if "R_42" in arms:
        fx_, bk_, ch_ = fixbrk("C0_42", "R_42")
        say(f"  C0_42 − R_42 (샘플러 몫): 단독 {b1['C0_42'] - b1['R_42']:+.4f} | SK fold 0 {skf['C0_42'] - skf['R_42']:+.4f} (P {boot('C0_42', 'R_42')['p']:.3f}) | "
            f"고침 {fx_} / 망침 {bk_}")
        say(f"  R_42 − V11 (재학습 잡음): 단독 {b1['R_42'] - b1['V11']:+.4f} | SK fold 0 {skf['R_42'] - skf['V11']:+.4f} | 1순위 불일치율 "
            f"{float((L['R_42'].argmax(1) != v11[f0].argmax(1)).mean()):.4f}")
        res["C0_R"] = dict(b1=b1["C0_42"] - b1["R_42"], sk=skf["C0_42"] - skf["R_42"])
        res["R_V11"] = dict(b1=b1["R_42"] - b1["V11"], sk=skf["R_42"] - skf["V11"])
    say(f"  C0_42 − C0_1042 (시드 잡음): 단독 {b1['C0_42'] - b1['C0_1042']:+.4f} | SK fold 0 {skf['C0_42'] - skf['C0_1042']:+.4f} | "
        f"H37_42 − H37_1042: 단독 {b1['H37_42'] - b1['H37_1042']:+.4f}, SK {skf['H37_42'] - skf['H37_1042']:+.4f}")
    say("  단독 BA: " + " | ".join(f"{k} {v:.4f}" for k, v in b1.items()))
    say("  SK fold 0: " + " | ".join(f"{k} {v:.4f}" for k, v in skf.items()) + " || 게이트 뒤 fold 0: "
        + " | ".join(f"{k} {v:.4f}" for k, v in res["gate_f0"].items()))
    say("  전체 2,699행 SK (fold 0만 교체): " + " | ".join(f"{k} {v:.4f}" for k, v in res["sk_all"].items()))

    say("== 목표 4쌍 (v14-H14 정의, 단독 로짓): 쌍 안 정확도 / 쌍 AUC ==")
    PS = {}
    for a in ["V11"] + arms:
        X = v11[f0] if a == "V11" else L[a]
        PS[a] = pair_stats(X, yf)
    say("| 쌍 | n | " + " | ".join(["V11"] + arms) + " |")
    say("|---|---|" + "---|" * (1 + len(arms)))
    for a_, b_ in T4:
        key = f"{a_}|{b_}"
        say(f"| {a_} · {b_} | {PS['V11'][0][key]['n']} | " + " | ".join(f"{PS[x][0][key]['acc']:.3f} / {PS[x][0][key]['auc']:.3f}" for x in ["V11"] + arms) + " |")
    say("| 4쌍 합침 정확도 / 평균 AUC | | " + " | ".join(f"{PS[x][1]:.4f} / {PS[x][2]:.4f}" for x in ["V11"] + arms) + " |")
    for s in SEEDS:
        say(f"  시드 {s} H37 − C0: 쌍 안 정확도 {PS[f'H37_{s}'][1] - PS[f'C0_{s}'][1]:+.4f}, 쌍 AUC 평균 {PS[f'H37_{s}'][2] - PS[f'C0_{s}'][2]:+.4f}")
    res["pairs4"] = {k: dict(per=v[0], acc=v[1], auc=v[2]) for k, v in PS.items()}

    # ---- 곡선·시간·메모리
    if tj:
        say("== 학습 (h37_train.json): 시간·최대 GPU 메모리·끝 손실 ==")
        for a in arms:
            i = tj["arms"].get(a, {})
            say(f"  {a}: 학습 {i.get('train_secs', float('nan')) / 60:.1f}분, 예측 {i.get('predict_secs', float('nan')):.1f}초, GPU 최대 {i.get('gpu_peak_gib', float('nan')):.2f}GiB, "
                f"스텝 {i.get('n_steps')}, warmup {i.get('warmup')}, 배치 {i.get('batches_per_epoch')}, 건너뜀 {i.get('skipped')}, overflow {i.get('overflow')}"
                + (f", 끝 CE 이동 평균 {i['ce_end']:.4f}" if i.get("ce_end") is not None else "")
                + (f", L_sup 이동 평균 {i['sup_end']:.4f}" if i.get("sup_end") is not None else "")
                + (f", 앵커 평균 {i['anchors_mean']:.2f}" if i.get("anchors_mean") is not None else ""))
        res["train"] = {a: {k: tj["arms"].get(a, {}).get(k) for k in ("train_secs", "predict_secs", "gpu_peak_gib", "n_steps", "skipped", "overflow")} for a in arms}
    if CURVE.exists():
        cv = pd.read_csv(CURVE)
        say(f"== 검증 곡선 ({CURVE.name}; step: 검증 손실 / BA) ==")
        for a in arms:
            s_ = cv[(cv.stage == f"deb-stage2-fold0-{a}") & cv.val_loss.notna()]
            say(f"  {a}: " + "; ".join(f"{int(r.step)}: {r.val_loss:.4f} / {r.val_ba:.4f}" for _, r in s_.iterrows()))
    if STEPS.exists():
        sc = pd.read_csv(STEPS)
        say(f"== CE·L_sup 곡선 ({STEPS.name}; 27스텝마다 이동 평균) ==")
        for a in [x for x in arms if x != "R_42"]:
            s_ = sc[sc.stage == f"deb-stage2-fold0-{a}"]
            s_ = s_[(s_.step % 27 == 26) | (s_.step == s_.step.max())]
            say(f"  {a}: " + "; ".join(f"{int(r.step) + 1}: CE {r.ce_ma:.3f}" + ("" if pd.isna(r.sup_ma) else f" L_sup {r.sup_ma:.3f}") for _, r in s_.iterrows()))

    # ---- R6 (selftest)
    if args.selftest:
        allz = all(per[s]["d"] == 0 and per[s]["b1_d"] == 0 and per[s]["fix"] == 0 and per[s]["brk"] == 0 and per[s]["changed"] == 0 for s in SEEDS)
        res["R6"] = bool(allz)
        say(f"R6 H37 = C0 -> 모든 Δ 정확히 0, 고침 = 망침 = 0: {'맞음' if allz else '틀림'}")

    # ---- R4 (마지막: 판정 입력 줄은 이미 출력됨)
    sk_v, m2_v = bas(y, cache["V11"]["sk"]), bas(y, cache["V11"]["gate"])
    r4 = abs(sk_v - R4_REF["SK"]) <= R4_TOL and abs(m2_v - R4_REF["M2"]) <= R4_TOL
    say(f"R4 H_V11 전체 2,699행: SK {sk_v:.4f} (기대 0.6446) | M2 게이트 뒤 {m2_v:.4f} (기대 0.6420) | ±{R4_TOL} -> {'맞음' if r4 else '틀림'}")
    res["R4"] = dict(ok=bool(r4), sk=sk_v, m2=m2_v)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON}")
    if args.selftest:
        if not (res["R6"] and r4 and res["R5"]["ok"]):
            stop("selftest 어긋남 (R6·R4·R5)", 1)
        say("### H37 P0 selftest 끝")
        return
    if not r4:
        stop("R4 어긋남 (판정 입력 줄은 위에 있음)")
    say("### H37 P0 평가 끝")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
