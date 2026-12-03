"""v15-H2 P0-b: 대리 test에서 n-gram 점수만 바꾼 판들의 test 경로 비교 (design.md 4.3, 6.1). R6(커널 환경 재확인)도 이 스크립트입니다.

노트북 셀 24·26·30·32(v14-H41·v15-H2 노트북에서 글자 그대로)를 exec합니다(h41lib.run_path). OOF는 커널 OOF(h41lib.load_base: v11 커널 저장분,
v15 커널 저장분과의 차이를 기록), 온도는 셀 24가 OOF로 다시 고름(0.2·1·1 확인), 게이트 특화 분류기는 train OOF 전체로 맞춤, G2는 대리 본문 군집,
Sinkhorn 적용. LoRA = lora_folds.mean(0), DeBERTa = deb (둘 다 v15 커널 출력 out/v14/H41/kernel_out/h41_proxy_logits.npz). n-gram만 바꿉니다.

판 (--src local, 기본): V15 = 로컬 ng_full, H2 = 로컬 ng_folds.mean(0), C0 = 로컬 ng_full_c0, K = v15 커널 ng, F0~F4 = 로컬 ng_folds[k]
판 (--src kernel, R6): V15 = v15-H2 커널 ng_full, H2 = v15-H2 커널 ng_folds.mean(0), K = v15 커널 ng, F0~F4 (C0 없음)

지표: D_path, D_path(C0), ΔBA_path(프롬프트 prompt_key 단위 paired bootstrap 2,000회), 고침/망침, 단계별, n-gram 단독(상관·D_ng·일치율),
보정(T = 0.2), 환경(K − V15), 공개 test 3행, 라벨·출처. R0-4: K 판 경로 끝 BA = 0.5707. 끝에 design 6.1 표를 위에서 아래로 기계 적용.

사용: .venv/bin/python -I -W ignore analysis_v15/H2_ng_folds/p0b.py [--src local|kernel] [--kernel-out <폴더>] [--out <폴더>]
  기본 출력: local → out/v15/H2/p0/, kernel → out/v15/H2/p0_kernel/. 로그는 stdout.
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "analysis_v14/H41_test_folds"))
sys.stdout.reconfigure(line_buffering=True)
import h41lib  # noqa: E402
from h41lib import CFG, K, L2I, LABELS, ROOT, bas, load_base, run_path  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--src", choices=("local", "kernel"), default="local")
ap.add_argument("--kernel-out", default=str(ROOT / "out/v15/H2/kernel_out"))
ap.add_argument("--out", default=None)
args = ap.parse_args()
H2OUT = ROOT / "out/v15/H2"
PO = Path(args.out).resolve() if args.out else H2OUT / ("p0" if args.src == "local" else "p0_kernel")
PO.mkdir(parents=True, exist_ok=True)
V15_OUT = ROOT / "out/v14/H41/kernel_out"
NB2 = ROOT / "name_that_llm_v15_H2.ipynb"
N_BOOT = 2000
print(f"src {args.src} | 출력 {PO.relative_to(ROOT)}")

# 경로 셀이 새 노트북에서도 글자 그대로인지
SRC2 = h41lib.cells_of(NB2)
for i in (24, 26, 30, 32, 34):
    assert SRC2[i] == h41lib.SRC[i], f"셀 {i}가 v15-H2 노트북과 v14-H41 노트북에서 다릅니다."
print("경로 셀 24·26·30·32·34: v15-H2 노트북 = v14-H41 노트북 = v11 노트북 (글자 그대로)")

base = load_base()
zo = np.load(V15_OUT / "oof_v10.npz")
assert (zo["ids"] == base["train"].id.astype(str).values).all()
print("OOF: v11 커널 저장분(h41lib.load_base) | v15 커널 저장분과의 최대 절대 차이 "
      + ", ".join(f"{k} {float(np.abs(zo[k2].astype(np.float64) - base[k].astype(np.float64)).max()):.3g}"
                  for k, k2 in (("oof_ng", "ng_logits"), ("lora_oof", "lora_logits"), ("deb_oof", "deb_logits")))
      + " | 1순위 다른 행 " + ", ".join(f"{k} {int((zo[k2].argmax(1) != base[k].argmax(1)).sum())}"
                                   for k, k2 in (("oof_ng", "ng_logits"), ("lora_oof", "lora_logits"), ("deb_oof", "deb_logits"))))

P = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
P["text"] = P.text.fillna("").astype(str)
z41 = np.load(V15_OUT / "h41_proxy_logits.npz")
assert list(z41["ids"]) == P.id.astype(str).tolist(), "v15 커널 대리 로짓 ids와 대리 parquet 순서가 다릅니다."
lmean, deb = z41["lora_folds"].mean(0), z41["deb"]
NG = {}
if args.src == "local":
    zl = np.load(H2OUT / "p0/h2_ng_local.npz")
    assert list(zl["proxy_ids"]) == P.id.astype(str).tolist()
    NG["V15"], NG["H2"], NG["C0"] = zl["proxy_ng_full"], zl["proxy_ng_folds"].mean(0), zl["proxy_ng_full_c0"]
    folds_px, leak = zl["proxy_ng_folds"], zl["proxy_leak"].astype(bool)
    t_full, t_folds, t_ids = zl["test_ng_full"], zl["test_ng_folds"], zl["test_ids"]
    oof_local = zl["oof_ng"]
    print(f"n-gram 대리 점수: 로컬 {(H2OUT / 'p0/h2_ng_local.npz').relative_to(ROOT)} (V15 = ng_full, H2 = ng_folds.mean(0), C0 = ng_full_c0)")
else:
    KO = Path(args.kernel_out).resolve()
    zk = np.load(KO / "h2_proxy_logits.npz")
    assert list(zk["ids"]) == P.id.astype(str).tolist()
    NG["V15"], NG["H2"] = zk["ng_full"].astype(np.float64), zk["ng_folds"].astype(np.float64).mean(0)
    folds_px, leak = zk["ng_folds"].astype(np.float64), np.zeros(len(P), bool)
    zt = np.load(KO / "h2_test_logits.npz")
    t_full, t_folds, t_ids = zt["ng_full"], zt["ng_folds"], zt["ids"]
    oof_local = np.load(KO / "oof_v10.npz")["ng_logits"]
    r0p = H2OUT / "p0/h2_ng_local.npz"
    if r0p.exists():
        leak = np.load(r0p)["proxy_leak"].astype(bool)
    print(f"n-gram 대리 점수: v15-H2 커널 {KO.relative_to(ROOT)}/h2_proxy_logits.npz (V15 = ng_full, H2 = ng_folds.mean(0)). C0 없음")
NG["K"] = z41["ng"].astype(np.float64)
for k in range(folds_px.shape[0]):
    NG[f"F{k}"] = folds_px[k]
for k, v in NG.items():
    assert v.shape == (len(P), K) and np.isfinite(v).all(), k

# R0-2에서 겹친 대리 행은 뺌
keep = ~leak
if leak.any():
    print(f"R0-2에서 겹친 대리 행 {int(leak.sum())}개를 뺍니다.")
P = P[keep].reset_index(drop=True)
lmean, deb = lmean[keep], deb[keep]
NG = {k: v[keep] for k, v in NG.items()}
folds_px = folds_px[:, keep]
yp = P.model.map(L2I).values
grp = P.prompt_key.values
print(f"대리 행 {len(P):,}, 프롬프트 {P.prompt_key.nunique():,}, 라벨 {len(np.unique(yp))}개 | LoRA = lora_folds.mean(0), DeBERTa = deb (v15 커널 h41_proxy_logits.npz)")

test = P[["id", "text"]].copy()
STAGES = ("ng", "blend", "gate", "g2", "final")
R = {}
for name, ng in NG.items():
    t = time.time()
    ns, out = run_path(base, test, ng, lmean, deb, PO / f"work_{name}")
    st = dict(ng=ng, blend=ns["test_lp_pre"], gate=ns["test_lp"], final=ns["final_lp"])
    st["g2"] = ns["center_by_cluster_gamma"](ns["test_lp"], ns["clusters"], ns["GAMMA_FNS"][CFG["center_gamma"]])
    R[name] = dict(stage=st, pred={s: st[s].argmax(1) for s in STAGES}, clusters=ns["clusters"])
    keepl = [l for l in out.splitlines() if l.startswith(("n-gram 온도", "LoRA 온도", "DeBERTa 온도", "최종 검증 BA", "OOF BA: 블렌드",
                                                           "테스트 묶음", "테스트에 적용", "  rho=0.35"))]
    print(f"\n[{name}] 경로 계산 {time.time() - t:.0f}초 [{(time.time() - T0) / 60:.1f}분]")
    if name in ("V15", "H2"):
        for l in keepl:
            print("   ", l)
    assert any(l == "n-gram 온도: 0.2" for l in keepl) and any(l == "LoRA 온도: 1" for l in keepl) and any(l == "DeBERTa 온도: 1" for l in keepl)
    assert np.array_equal(R[name]["clusters"], R["V15"]["clusters"])
sizes = pd.Series(R["V15"]["clusters"]).value_counts()
print(f"\n대리 묶음 {len(sizes)}개, 중심화 대상(2~18) {int(sizes[(sizes >= 2) & (sizes <= 18)].sum())}행, 묶음 크기 최대 {sizes.max()}")

# 프롬프트 단위 paired bootstrap
ukeys, inv = np.unique(grp, return_inverse=True)
members = [np.where(inv == g)[0] for g in range(len(ukeys))]
BOOT = None


def boot_idx():
    global BOOT
    if BOOT is None:
        rng = np.random.default_rng(zlib.crc32(b"v15h2_p0b"))
        BOOT = [np.concatenate([members[g] for g in rng.integers(0, len(ukeys), len(ukeys))]) for _ in range(N_BOOT)]
    return BOOT


def paired(pb, pa):
    """BA(pb) − BA(pa): 점 추정, 95% 구간, P(Δ > 0), bootstrap 평균."""
    oka, okb = (pa == yp), (pb == yp)
    d = np.empty(N_BOOT)
    for i, idx in enumerate(boot_idx()):
        yy = yp[idx]
        cnt = np.bincount(yy, minlength=K).astype(float)
        have = cnt > 0
        d[i] = (np.bincount(yy, weights=okb[idx], minlength=K)[have] / cnt[have]).mean() - (np.bincount(yy, weights=oka[idx], minlength=K)[have] / cnt[have]).mean()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(d=bas(yp, pb) - bas(yp, pa), lo=float(lo), hi=float(hi), p=float((d > 0).mean()), mean=float(d.mean()))


def compare(b, a, stage="final"):
    pa, pb = R[a]["pred"][stage], R[b]["pred"][stage]
    ch = pa != pb
    fix, brk = int((ch & (pb == yp) & (pa != yp)).sum()), int((ch & (pa == yp) & (pb != yp)).sum())
    return dict(D=float(ch.mean()), n=int(ch.sum()), fix=fix, brk=brk, both=int(ch.sum()) - fix - brk,
                ba_a=bas(yp, pa), ba_b=bas(yp, pb), **paired(pb, pa))


fmt = lambda c: (f"D {c['D']:.4f} ({c['n']} / {len(P)}) | BA {c['ba_a']:.4f} → {c['ba_b']:.4f} | Δ {c['d']:+.4f} 95% [{c['lo']:+.4f}, {c['hi']:+.4f}] "
                 f"P(Δ > 0) {c['p']:.3f} | 고침 {c['fix']} / 망침 {c['brk']} / 둘 다 틀림 {c['both']}")
main = compare("H2", "V15")
c0 = compare("C0", "V15") if "C0" in R else None
env = compare("K", "V15")
print("\n== 핵심 (경로 끝 = 블렌드 → 게이트 → G2 → Sinkhorn 뒤 1순위, 대리 행)")
print(f"D_path (H2 vs V15, 경로 끝 1순위가 다른 대리 행 비율) {main['D']:.4f} ({main['n']} / {len(P)})")
print("D_path(C0) (C0 vs V15, 같은 조건 재적합) " + (f"{c0['D']:.4f} ({c0['n']} / {len(P)})" if c0 else "C0 없음"))
print(f"대리 BA (경로 끝, 있는 라벨 {len(np.unique(yp))}개 recall 평균): V15 {main['ba_a']:.4f} → H2 {main['ba_b']:.4f}")
print(f"ΔBA_path (H2 − V15) {main['d']:+.4f}, 프롬프트 단위 paired bootstrap {N_BOOT}회 95% 구간 [{main['lo']:+.4f}, {main['hi']:+.4f}], "
      f"P(Δ > 0) {main['p']:.3f}, bootstrap 평균 {main['mean']:+.4f}")
print(f"바뀐 행 중 고침 {main['fix']} / 망침 {main['brk']} / 둘 다 틀림 {main['both']}")
print(f"H2 vs V15: {fmt(main)}")
if c0:
    print(f"C0 vs V15: {fmt(c0)}")
print(f"환경 K vs V15 (v15 커널 ng − {'로컬' if args.src == 'local' else 'v15-H2 커널'} ng_full): {fmt(env)}")

# 단계별
rows = []
for b, a in (("H2", "V15"),) + ((("C0", "V15"),) if c0 else ()) + (("K", "V15"),):
    for st in STAGES:
        c = compare(b, a, st)
        rows.append(dict(pair=f"{b} vs {a}", stage=st, D=c["D"], n=c["n"], BA_a=c["ba_a"], BA_b=c["ba_b"], dBA=c["d"], P=c["p"],
                         fix=c["fix"], brk=c["brk"]))
stg = pd.DataFrame(rows)
print("\n== 단계별 (대리 행): ng = n-gram 단독, blend = 3분기 블렌드, gate = 게이트 뒤, g2 = G2 뒤, final = Sinkhorn 뒤. D = 1순위 다른 비율, BA_a → BA_b, P = P(Δ > 0)")
print(stg.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
stg.to_csv(PO / "stages.csv", index=False)
print("\n판별 경로 끝·단계 BA (대리 행):")
vt = pd.DataFrame({n: {st: bas(yp, R[n]["pred"][st]) for st in STAGES} for n in R}).T
print(vt.to_string(float_format=lambda v: f"{v:.4f}"))
vt.to_csv(PO / "variants.csv")
print("fold 모델 하나씩 (F0~F4) vs V15 경로 끝: " + "; ".join(
    f"F{k} D {float((R[f'F{k}']['pred']['final'] != R['V15']['pred']['final']).mean()):.4f} ΔBA {bas(yp, R[f'F{k}']['pred']['final']) - main['ba_a']:+.4f}"
    for k in range(folds_px.shape[0])))

# n-gram 단독
full, fmean = NG["V15"], NG["H2"]
pf, pm = full.argmax(1), fmean.argmax(1)
spear = float(np.mean([np.corrcoef(rankdata(full[i]), rankdata(fmean[i]))[0, 1] for i in range(len(P))]))
nF = folds_px.shape[0]
print("\n== n-gram 단독 (대리 행): full(V15) vs fold 평균(H2)")
print(f"점수 상관: 펼친 Pearson {float(np.corrcoef(full.ravel(), fmean.ravel())[0, 1]):.6f}, 행별 Spearman 평균 {spear:.6f} | "
      f"최대 절대 차이 {float(np.abs(full - fmean).max()):.4f}, 평균 절대 차이 {float(np.abs(full - fmean).mean()):.4f}")
print(f"D_ng (n-gram 단독 1순위 불일치율) {float((pf != pm).mean()):.4f} ({int((pf != pm).sum())} / {len(P)}) | 대리 BA full {bas(yp, pf):.4f}, fold 평균 {bas(yp, pm):.4f}"
      + (f", C0 {bas(yp, NG['C0'].argmax(1)):.4f} (full vs C0 불일치 {int((pf != NG['C0'].argmax(1)).sum())} / {len(P)}, 최대 절대 차이 {float(np.abs(full - NG['C0']).max()):.4f})" if c0 else "")
      + f", 커널 ng {bas(yp, NG['K'].argmax(1)):.4f} (full vs 커널 ng 불일치 {int((pf != NG['K'].argmax(1)).sum())} / {len(P)})")
print(f"1순위 일치: fold 하나 vs fold 평균 평균 {np.mean([(folds_px[k].argmax(1) == pm).mean() for k in range(nF)]):.4f}, fold 둘씩 평균 "
      f"{np.mean([(folds_px[i].argmax(1) == folds_px[j].argmax(1)).mean() for i in range(nF) for j in range(i + 1, nF)]):.4f}, "
      f"full vs fold 하나 평균 {np.mean([(folds_px[k].argmax(1) == pf).mean() for k in range(nF)]):.4f}, full vs fold 평균 {float((pf == pm).mean()):.4f}")
print("fold 하나씩 대리 BA: " + ", ".join(f"F{k} {bas(yp, folds_px[k].argmax(1)):.4f}" for k in range(nF)))


# 보정 (n-gram 단독, T = 0.2)
def calib(scores, yy, t=0.2):
    lp = scores / t
    lp = lp - lp.max(1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    p = np.exp(lp)
    return dict(n=len(yy), entropy=float(-(p * lp).sum(1).mean()), maxprob=float(p.max(1).mean()),
                nll=float(-lp[np.arange(len(yy)), yy].mean()), acc=float((p.argmax(1) == yy).mean()), ba=bas(yy, p.argmax(1)),
                norm=float(np.linalg.norm(scores, axis=1).mean()))


y_tr, fold = base["y"], base["fold"]
cal = [dict(set="대리", model=f"fold {k} SVC", **calib(folds_px[k], yp)) for k in range(nF)]
one = pd.DataFrame(cal)
cal.append(dict(set="대리", model="fold SVC 하나 (5개 평균값)", **{c: float(one[c].mean()) for c in one.columns if c not in ("set", "model")}))
cal.append(dict(set="대리", model="fold 평균 점수 (H2)", **calib(fmean, yp)))
cal.append(dict(set="대리", model="full (V15)", **calib(full, yp)))
if c0:
    cal.append(dict(set="대리", model="full 다시 (C0)", **calib(NG["C0"], yp)))
cal.append(dict(set="대리", model="v15 커널 ng (K)", **calib(NG["K"], yp)))
src_name = "로컬" if args.src == "local" else "v15-H2 커널"
for k in range(nF):
    m = fold == k
    cal.append(dict(set="OOF", model=f"fold {k} SVC (자기 검증 행, {src_name})", **calib(oof_local[m], y_tr[m])))
cal.append(dict(set="OOF", model=f"fold SVC OOF 전체 ({src_name})", **calib(oof_local, y_tr)))
cal.append(dict(set="OOF", model="fold SVC OOF 전체 (v11·v15 커널)", **calib(base["oof_ng"], y_tr)))
cal = pd.DataFrame(cal)
print("\n== 보정 (n-gram 단독, T = 0.2): entropy = 평균 엔트로피(nat), maxprob = 평균 최대 확률, nll = 정답 음의 로그 우도, acc·ba, norm = 평균 점수 노름(T 적용 전)")
print(cal.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
cal.to_csv(PO / "calibration.csv", index=False)


# 라벨·출처
def spread(p):
    c = np.bincount(p, minlength=K)
    q = c / c.sum()
    return int(c.min()), int(c.max()), float(np.sum(np.where(q > 0, q * np.log(np.where(q > 0, q, 1) * K), 0))), c


pv, ph = R["V15"]["pred"]["final"], R["H2"]["pred"]["final"]
print("\n== 경로 끝 예측 라벨 수 (대리 행, 정답은 라벨당 150)")
lab_rows = []
for name, p in (("V15", pv), ("H2", ph)):
    mn, mx, kl, c = spread(p)
    print(f"{name}: 최소 {mn} / 최대 {mx}, 균등 대비 KL {kl:.4f}")
    lab_rows.append(c)
rec = pd.DataFrame(dict(label=LABELS, n_true=np.bincount(yp, minlength=K), pred_V15=lab_rows[0], pred_H2=lab_rows[1],
                        recall_V15=[(pv[yp == k] == k).mean() if (yp == k).any() else np.nan for k in range(K)],
                        recall_H2=[(ph[yp == k] == k).mean() if (yp == k).any() else np.nan for k in range(K)]))
rec["d_recall"] = rec.recall_H2 - rec.recall_V15
print(rec.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
rec.to_csv(PO / "per_label.csv", index=False)
srcs = P.source.str.split("|").str[0].values
print("\n== 출처(origin)별 경로 끝 BA·D (H2 vs V15)")
for s in np.unique(srcs):
    m = srcs == s
    print(f"  {s:<24} {m.sum():>5}행 | D {(pv[m] != ph[m]).mean():.4f} ({int((pv[m] != ph[m]).sum())}행) | BA V15 {bas(yp[m], pv[m]):.4f} → H2 {bas(yp[m], ph[m]):.4f}")

# 공개 test 3행
d3 = int((t_full.argmax(1) != t_folds.mean(0).argmax(1)).sum())
print(f"\n== 공개 test 3행 ({src_name} 점수): n-gram 단독 1순위 변화 {d3} / 3 (full → fold 평균), 점수 최대 절대 차이 {float(np.abs(t_full - t_folds.mean(0)).max()):.4f}")
print("   n-gram 단독 1순위: full " + ", ".join(LABELS[i] for i in t_full.argmax(1)) + " | fold 평균 " + ", ".join(LABELS[i] for i in t_folds.mean(0).argmax(1)))
d3s = None
sub_h2 = Path(args.kernel_out) / "submission.parquet"
if args.src == "kernel" and sub_h2.exists():
    s_h = pd.read_parquet(sub_h2).set_index("id").model
    s_v = pd.read_parquet(V15_OUT / "submission.parquet").set_index("id").model
    d3s = int((s_h != s_v.reindex(s_h.index)).sum())
    print(f"   경로 끝(submission.parquet) v15 커널 대비 변화 {d3s} / 3")
else:
    print("   경로 끝 1순위 변화(V15 → H2): 로컬에서는 계산할 수 없음. 3행의 DeBERTa test 로짓이 v15 커널 출력에 저장돼 있지 않음"
          "(h41_test_logits.npz는 LoRA만). 커널을 돌리면 submission.parquet을 v15 제출 파일과 비교해 적음(R5).")

# R0-4와 design 6.1 기계 적용
ba_k = bas(yp, R["K"]["pred"]["final"])
r04 = round(ba_k, 4) == 0.5707
print(f"\nR0-4 경로 재현: {'맞음' if r04 else '틀림'} | K 판(v15 커널 ng + lora_folds.mean(0) + deb) 대리 경로 끝 BA {ba_k:.4f} (H41 P0-b의 H41 판 0.5707)")
r0 = {}
r0p = H2OUT / "p0/r0.json"
if r0p.exists():
    r0 = json.load(open(r0p, encoding="utf-8"))["ok"]
r0["R0-4"] = bool(r04)
print("\n== 제출 조건 (design.md 6.1, 위에서 아래로 처음 맞는 줄)")
print(f"R0: {r0} | 대리 행 {len(P):,} (≥ 1,000) | D_path {main['D']:.4f} ({main['n']}행, 문턱 0.010 = 27행) | D_path(C0) "
      + (f"{c0['D']:.4f} ({c0['n']}행, 문턱 0.5 × D_path = {0.5 * main['D']:.4f})" if c0 else "없음")
      + f" | ΔBA_path {main['d']:+.4f} (> 0), P(Δ > 0) {main['p']:.3f} (≥ 0.60)")
if args.src == "local":
    if not all(r0.get(k, False) for k in ("R0-1", "R0-2", "R0-3", "R0-4")) or len(P) < 1000:
        line, verdict = 1, "S2에 escalation (R0 실패 또는 대리 행 < 1,000)"
    elif main["D"] < 0.010:
        line, verdict = 2, f"보류 (LB로 가릴 수 없는 크기): 정보 문턱 D_path {main['D']:.4f} < 1.0%"
    elif c0["D"] > 0.5 * main["D"]:
        line, verdict = 3, f"보류 (재적합 잡음과 구분 안 됨): 잡음 문턱 D_path(C0) {c0['D']:.4f} > 0.5 × D_path {0.5 * main['D']:.4f}"
    elif main["d"] <= 0 or main["p"] < 0.60:
        line, verdict = 4, f"기각 (대리 test에서 이득 없음): ΔBA_path {main['d']:+.4f}, P(Δ > 0) {main['p']:.3f}"
    else:
        line, verdict = 5, "LB 1회 후보 (S1 승인 뒤 커널 → R1~R6 → 제출)"
    print(f"결과: 6.1의 {line}번 줄 — {verdict}")
else:
    line = None
    r6 = main["d"] > 0
    verdict = f"R6 {'맞음' if r6 else '틀림'}: 커널 판 ΔBA_path {main['d']:+.4f} {'> 0' if r6 else '≤ 0 → 제출하지 않음, 보류 (환경에 따라 부호가 바뀜)'}"
    print(f"R0-4 {'맞음' if r04 else '틀림'} | {verdict}")
    print(f"참고(커널 값에 6.1의 2·4번 조건만 대 보면): D_path ≥ 1.0% {main['D'] >= 0.010}, ΔBA_path > 0 {main['d'] > 0}, P(Δ > 0) ≥ 0.60 {main['p'] >= 0.60}")
summary = dict(src=args.src, n_proxy=len(P), n_prompts=int(P.prompt_key.nunique()), D_path=main["D"], n_changed=main["n"],
               D_path_C0=(c0["D"] if c0 else None), n_changed_C0=(c0["n"] if c0 else None), BA_V15=main["ba_a"], BA_H2=main["ba_b"],
               dBA=main["d"], ci_lo=main["lo"], ci_hi=main["hi"], p_pos=main["p"], fix=main["fix"], brk=main["brk"], both=main["both"],
               D_ng=float((pf != pm).mean()), n_ng=int((pf != pm).sum()), env_D=env["D"], env_dBA=env["d"], BA_K=ba_k, r0=r0,
               d3_ng=d3, d3_sub=d3s, line=line, verdict=verdict)
json.dump(summary, open(PO / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\n표: {PO.relative_to(ROOT)}/summary.json, stages.csv, variants.csv, calibration.csv, per_label.csv")
print(f"p0b 끝 [{(time.time() - T0) / 60:.1f}분]")
