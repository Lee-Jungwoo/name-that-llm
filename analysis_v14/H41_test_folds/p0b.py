"""v14-H41 P0-b: 대리 test에서 V11 판(LoRA = lora_full)과 H41 판(LoRA = lora_folds.mean(0))의 test 경로 비교 (design.md 4.3, 6.2).

노트북 셀 24·26·30·32(v11과 글자 그대로)를 exec합니다(h41lib.run_path). 온도는 셀 24가 OOF로 다시 고름(커널 로그 0.2·1·1과 같음을 확인),
게이트 특화 분류기는 train OOF 전체로 다시 맞춤, G2는 대리 본문의 topic_clusters, Sinkhorn은 대리 행 ≥ 200이면 적용.

지표
- D_path: 경로 끝(블렌드 → 게이트 → G2 → Sinkhorn) 1순위가 두 판에서 다른 대리 행 비율 (정보 문턱 1.0%)
- D_lora: LoRA 단독 1순위가 다른 비율 (참고)
- ΔBA_path: 대리 BA(있는 라벨의 recall 평균) H41 − V11, 프롬프트(prompt_key) 단위 paired bootstrap 2,000회, 95% 구간, P(Δ > 0)
- 보정 (LoRA 단독, T=1): 평균 엔트로피, 평균 최대 확률, NLL, 정확도·BA. fold 모델 하나(각각과 평균) / fold 평균 / full / OOF(각 fold 모델의 자기 검증 행)
- 라벨 비율: 경로 끝 예측 라벨 수 최소·최대, 균등 대비 KL
- 3행: 공개 test 3행 LoRA 단독 1순위 변화 수, 커널 submission과 v11 submission 차이
- 단계별 BA (블렌드, 게이트, G2, Sinkhorn)와 단계별 D
- 제출 문턱(6.2) 기계 적용 결과

사용: .venv/bin/python -I -W ignore analysis_v14/H41_test_folds/p0b.py [kernel_out 폴더] [p0b 출력 폴더]
  기본: out/v14/H41/kernel_out → out/v14/H41/p0b/, 로그는 stdout (logs/p0b.log로 받음)
"""
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h41lib import CFG, K, L2I, LABELS, OUT, ROOT, bas, load_base, run_path  # noqa: E402

T0 = time.time()
KO = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else OUT / "kernel_out"
PO = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else OUT / "p0b"
PO.mkdir(parents=True, exist_ok=True)
N_BOOT = 2000
print(f"kernel_out {KO} → p0b {PO}")

base = load_base()
P = pd.read_parquet(OUT / "proxy/h41_proxy.parquet")
P["text"] = P.text.fillna("").astype(str)
z = np.load(KO / "h41_proxy_logits.npz")
assert list(z["ids"]) == P.id.astype(str).tolist(), "대리 로짓 ids와 대리 parquet 순서가 다릅니다."
ng, lfull, lfolds, deb = (z[k].astype(np.float64) if k == "ng" else z[k] for k in ("ng", "lora_full", "lora_folds", "deb"))
lmean = lfolds.mean(0)
yp = P.model.map(L2I).values
grp = P.prompt_key.values
print(f"대리 행 {len(P):,}, 프롬프트 {P.prompt_key.nunique():,}, 라벨 {len(np.unique(yp))}개 | lora_folds {lfolds.shape} | "
      f"ng {ng.shape} deb {deb.shape}")
for k, v in (("ng", ng), ("lora_full", lfull), ("deb", deb)):
    assert np.isfinite(v).all(), k
assert np.isfinite(lfolds).all()

test = P[["id", "text"]].copy()
runs = {}
for name, lt in (("V11", lfull), ("H41", lmean)):
    t = time.time()
    ns, out = run_path(base, test, ng, lt, deb, PO / f"work_{name}")
    stage = dict(blend=ns["test_lp_pre"], gate=ns["test_lp"], final=ns["final_lp"])
    runs[name] = dict(ns=ns, out=out, stage=stage)
    keep = [l for l in out.splitlines() if l.startswith(("n-gram 온도", "LoRA 온도", "DeBERTa 온도", "최종 검증 BA", "OOF BA: 블렌드",
                                                          "테스트 묶음", "테스트에 적용", "  rho=0.35"))]
    print(f"\n[{name}] 경로 계산 {time.time() - t:.0f}초")
    for l in keep:
        print("   ", l)
    assert any(l == "n-gram 온도: 0.2" for l in keep) and any(l == "LoRA 온도: 1" for l in keep) and any(l == "DeBERTa 온도: 1" for l in keep)

# G2 뒤(Sinkhorn 전) 점수: 셀 30의 center_by_cluster_gamma 결과를 다시 계산
for name in runs:
    ns = runs[name]["ns"]
    runs[name]["stage"]["g2"] = ns["center_by_cluster_gamma"](ns["test_lp"], ns["clusters"], ns["GAMMA_FNS"][CFG["center_gamma"]])
    runs[name]["stage"]["lora"] = lfull if name == "V11" else lmean
assert np.array_equal(runs["V11"]["ns"]["clusters"], runs["H41"]["ns"]["clusters"])
sizes = pd.Series(runs["V11"]["ns"]["clusters"]).value_counts()
print(f"\n대리 묶음 {len(sizes)}개, 중심화 대상(2~18) {int(sizes[(sizes >= 2) & (sizes <= 18)].sum())}행, 묶음 크기 최대 {sizes.max()}")

pv, ph = runs["V11"]["stage"]["final"].argmax(1), runs["H41"]["stage"]["final"].argmax(1)
D_path = float((pv != ph).mean())
D_lora = float((lfull.argmax(1) != lmean.argmax(1)).mean())
ba_v, ba_h = bas(yp, pv), bas(yp, ph)
labs = np.unique(yp)

# 프롬프트 단위 paired bootstrap
ukeys, inv = np.unique(grp, return_inverse=True)
members = [np.where(inv == g)[0] for g in range(len(ukeys))]
rng = np.random.default_rng(zlib.crc32(b"h41_p0b"))
okv, okh = (pv == yp), (ph == yp)
deltas = np.empty(N_BOOT)
for b in range(N_BOOT):
    idx = np.concatenate([members[g] for g in rng.integers(0, len(ukeys), len(ukeys))])
    yy = yp[idx]
    cnt = np.bincount(yy, minlength=K).astype(float)
    have = cnt > 0
    rv = np.bincount(yy, weights=okv[idx], minlength=K)[have] / cnt[have]
    rh = np.bincount(yy, weights=okh[idx], minlength=K)[have] / cnt[have]
    deltas[b] = rh.mean() - rv.mean()
dBA = ba_h - ba_v
lo, hi = np.percentile(deltas, [2.5, 97.5])
p_pos = float((deltas > 0).mean())

print("\n== 핵심")
print(f"D_path (경로 끝 1순위가 다른 대리 행 비율) {D_path:.4f} ({int((pv != ph).sum())} / {len(P)})")
print(f"D_lora (LoRA 단독 1순위가 다른 비율) {D_lora:.4f} ({int((lfull.argmax(1) != lmean.argmax(1)).sum())} / {len(P)})")
print(f"대리 BA (경로 끝, 있는 라벨 {len(labs)}개 recall 평균): V11 {ba_v:.4f} → H41 {ba_h:.4f}")
print(f"ΔBA_path (H41 − V11) {dBA:+.4f}, 프롬프트 단위 paired bootstrap {N_BOOT}회 95% 구간 [{lo:+.4f}, {hi:+.4f}], "
      f"P(Δ > 0) {p_pos:.3f}, bootstrap 평균 {deltas.mean():+.4f}")
fix = int(((pv != ph) & okh & ~okv).sum())
brk = int(((pv != ph) & okv & ~okh).sum())
print(f"바뀐 행 중 고침 {fix} / 망침 {brk} / 둘 다 틀림 {int((pv != ph).sum()) - fix - brk}")

# 단계별
rows = []
for st in ("lora", "blend", "gate", "g2", "final"):
    a, b2 = runs["V11"]["stage"][st].argmax(1), runs["H41"]["stage"][st].argmax(1)
    rows.append(dict(stage=st, D=float((a != b2).mean()), BA_V11=bas(yp, a), BA_H41=bas(yp, b2), dBA=bas(yp, b2) - bas(yp, a)))
stg = pd.DataFrame(rows)
print("\n== 단계별 (대리 행): D = 1순위 다른 비율, BA = 있는 라벨 recall 평균")
print(stg.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
stg.to_csv(PO / "stages.csv", index=False)


# 보정 표 (LoRA 단독, T=1)
def calib(logits, yy):
    lp = logits - logits.max(1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    p = np.exp(lp)
    return dict(n=len(yy), entropy=float(-(p * lp).sum(1).mean()), maxprob=float(p.max(1).mean()),
                nll=float(-lp[np.arange(len(yy)), yy].mean()), acc=float((p.argmax(1) == yy).mean()), ba=bas(yy, p.argmax(1)))


y_tr, fold, oof = base["y"], base["fold"], base["lora_oof"].astype(np.float64)
cal = []
for k in range(lfolds.shape[0]):
    cal.append(dict(set="대리", model=f"fold {k} 모델", **calib(lfolds[k].astype(np.float64), yp)))
one = pd.DataFrame(cal)
cal.append(dict(set="대리", model="fold 모델 하나 (5개 평균값)", **{c: float(one[c].mean()) for c in one.columns if c not in ("set", "model")}))
cal.append(dict(set="대리", model="fold 평균 로짓 (H41)", **calib(lmean.astype(np.float64), yp)))
cal.append(dict(set="대리", model="full (V11)", **calib(lfull.astype(np.float64), yp)))
for k in range(lfolds.shape[0]):
    m = fold == k
    cal.append(dict(set="OOF", model=f"fold {k} 모델 (자기 검증 행)", **calib(oof[m], y_tr[m])))
cal.append(dict(set="OOF", model="fold 모델 OOF 전체", **calib(oof, y_tr)))
cal = pd.DataFrame(cal)
print("\n== 보정 (LoRA 단독, T=1): entropy = 평균 엔트로피(nat), maxprob = 평균 최대 확률, nll = 정답 음의 로그 우도, acc·ba")
print(cal.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
cal.to_csv(PO / "calibration.csv", index=False)
lf_n = np.linalg.norm(lfull, axis=1).mean()
lm_n = np.linalg.norm(lmean, axis=1).mean()
l1_n = np.mean([np.linalg.norm(lfolds[k], axis=1).mean() for k in range(lfolds.shape[0])])
o_n = np.linalg.norm(oof, axis=1).mean()
print(f"평균 로짓 노름: OOF {o_n:.3f}, 대리 fold 모델 하나 {l1_n:.3f}, fold 평균 {lm_n:.3f}, full {lf_n:.3f}")
agree = np.mean([(lfolds[k].argmax(1) == lmean.argmax(1)).mean() for k in range(lfolds.shape[0])])
print(f"fold 모델 하나 vs fold 평균 1순위 일치 평균 {agree:.4f}, fold 모델 둘씩 일치 평균 "
      f"{np.mean([(lfolds[i].argmax(1) == lfolds[j].argmax(1)).mean() for i in range(5) for j in range(i + 1, 5)]):.4f}, "
      f"full vs fold 하나 일치 평균 {np.mean([(lfolds[k].argmax(1) == lfull.argmax(1)).mean() for k in range(5)]):.4f}")


# 라벨 비율
def spread(p):
    c = np.bincount(p, minlength=K)
    q = c / c.sum()
    kl = float(np.sum(np.where(q > 0, q * np.log(np.where(q > 0, q, 1) * K), 0)))
    return int(c.min()), int(c.max()), kl, c


print("\n== 경로 끝 예측 라벨 수 (대리 행, 정답은 라벨당 150)")
lab_rows = []
for name, p in (("V11", pv), ("H41", ph)):
    mn, mx, kl, c = spread(p)
    print(f"{name}: 최소 {mn} / 최대 {mx}, 균등 대비 KL {kl:.4f}")
    lab_rows.append(c)
rec = pd.DataFrame(dict(label=LABELS, n_true=np.bincount(yp, minlength=K), pred_V11=lab_rows[0], pred_H41=lab_rows[1],
                        recall_V11=[(pv[yp == k] == k).mean() if (yp == k).any() else np.nan for k in range(K)],
                        recall_H41=[(ph[yp == k] == k).mean() if (yp == k).any() else np.nan for k in range(K)]))
rec["d_recall"] = rec.recall_H41 - rec.recall_V11
print(rec.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
rec.to_csv(PO / "per_label.csv", index=False)

# 출처별
src = P.source.str.split("|").str[0].values
print("\n== 출처(origin)별 경로 끝 BA·D")
for s in np.unique(src):
    m = src == s
    print(f"  {s:<24} {m.sum():>5}행 | D {(pv[m] != ph[m]).mean():.4f} | BA V11 {bas(yp[m], pv[m]):.4f} → H41 {bas(yp[m], ph[m]):.4f}")

# 3행
zt = np.load(KO / "h41_test_logits.npz")
d3 = int((zt["lora_full"].argmax(1) != zt["lora_folds"].mean(0).argmax(1)).sum())
s_h = pd.read_parquet(KO / "submission.parquet").set_index("id").model
s_v = pd.read_parquet(ROOT / "out/v11/final_kernel_out/submission.parquet").set_index("id").model
d3s = int((s_h != s_v.reindex(s_h.index)).sum())
print(f"\n== 공개 test 3행: LoRA 단독 1순위 변화 {d3} / 3, 경로 끝(submission) v11 대비 변화 {d3s} / 3")

# 제출 문턱 (design 6.2) 기계 적용
print("\n== 제출 문턱 (design.md 6.2)")
if len(P) < 1000:
    verdict = "ask: 대리 행 < 1,000"
elif D_path < 0.010:
    verdict = f"ask: 정보 문턱 D_path {D_path:.4f} < 1.0%"
elif dBA <= -0.010 and p_pos <= 0.05:
    verdict = f"제출하지 않음: 해 문턱 ΔBA_path {dBA:+.4f} ≤ −0.010 이고 P(Δ>0) {p_pos:.3f} ≤ 0.05 → 기각(대리 test에서 뚜렷이 나쁨)"
else:
    verdict = "제출 1회 (4번)"
print(f"대리 행 {len(P):,} (≥ 1,000), D_path {D_path:.4f} (문턱 0.010), ΔBA_path {dBA:+.4f} (해 문턱 −0.010), P(Δ>0) {p_pos:.3f} (해 문턱 0.05)")
print(f"결과: {verdict}")
pd.Series(dict(n_proxy=len(P), n_prompts=int(P.prompt_key.nunique()), D_path=D_path, D_lora=D_lora, BA_V11=ba_v, BA_H41=ba_h,
               dBA=dBA, ci_lo=lo, ci_hi=hi, p_pos=p_pos, fix=fix, brk=brk, d3_lora=d3, d3_sub=d3s, verdict=verdict)).to_json(
    PO / "summary.json", force_ascii=False, indent=1)
print(f"\n표: {PO}/summary.json, stages.csv, calibration.csv, per_label.csv")
print(f"p0b 끝 [{(time.time() - T0) / 60:.1f}분]")
