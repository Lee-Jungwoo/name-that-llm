"""v18-H2 (가): H11 가중 탐침 커널의 상수(X 슬롯 전체 OOF T_p, 서버 OOF 기대값)를 냅니다 (design.md 가.2).

analysis_v16/H7_ens14b/select_h7.py의 사본입니다. 다른 점은 셋뿐입니다:
  (1) 가중을 E1 로그로 고르지 않고 결과 전 고정 값 하나(4B 0 / H3m2 0 / H9 0.2 / H11 0.8, R25 탐침)로 둠 — 고르기 부분은 지움
  (2) 저장 파일 analysis_v18/H2_probe_w08/h2_w08_config.json, pick.source = "r25_probe_fixed"
  (3) 끝에 v16-H7 설정(h7_config.json)과 구성별로 견줘, 바뀌는 것이 H9·H11 둘 다 쓰는 구성(*_h9_h14)뿐인지 assert
식(구성 여덟의 T_p·기대값 계산)은 select_h7.py와 한 줄도 다르지 않습니다.

사용: OMP_NUM_THREADS=1 .venv/bin/python -I -W ignore analysis_v18/H2_probe_w08/select_w08.py > analysis_v18/H2_probe_w08/logs/select_w08.log
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--h11", default="out/v15/H11/oof.npz:oof", help="H11(14B) OOF 로짓 npz[:키]")
ap.add_argument("--h9", default="out/v15/H9/ntl_lora_v15h9_oof.npz:oof")
ap.add_argument("--w", default="0/0/0.2/0.8", help="v18-H2 (가): 결과 전 고정 가중 4B/H3m2/H9/H11")
ap.add_argument("--e1-log", default="analysis_v15/E1_reader_ensemble/logs/e1_next_4B_H3m2_H9_H11_x.log")
ap.add_argument("--margin", type=float, default=0.001, help="nested가 같은 가중보다 이만큼 넘게 높아야 nested (design.md 3장)")
ap.add_argument("--standin", action="store_true", help="틀 점검: 가짜 H11, E1 로그 대조 없음, 다른 파일 이름으로 저장")
a = ap.parse_args()

XSLOT = "c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet"
RNAMES = ("4B", "H3m2", "H9", "H11")
KNAMES = ("4B", "H3m", "H9", "H14")   # 커널 CFG h3s_mix 키
B3 = json.loads((ROOT / "analysis_v15/H3s_kernel/h3s_b3_config.json").read_text(encoding="utf-8"))
assert B3["standin"] is False and B3["h9"] == a.h9, (B3["standin"], B3["h9"])


def wkey(w):
    return " / ".join(f"{n} {x:.2f}" for n, x in zip(RNAMES, w))


# ---- 가중 (v18-H2 (가): E1 고르기 없음, 결과 전 고정 값 하나)
assert not a.standin, "v18-H2 (가)는 진짜 H11만 씁니다."
W = tuple(float(v) for v in a.w.split("/"))
pick = dict(source="r25_probe_fixed", design="analysis_v18/H2_probe_w08/design.md 가.2", ref_h7_w=[0.0, 0.0, 0.4, 0.6])
assert W == (0.0, 0.0, 0.2, 0.8), W
assert len(W) == 4 and abs(sum(W) - 1) < 1e-6, W
pick["w"] = list(W)
print(f"가중 (결과 전 고정, R25 탐침): {wkey(W)} | v16-H7: {wkey(pick['ref_h7_w'])}")

# ---- 기준 (ntl_eval 기준 재현)
B = E.Base()
y = B.y
T = {k: B.best_t(v) for k, v in B.raw.items()}
L = {k: E.lsm(v, T[k]) for k, v in B.raw.items()}
r0 = B.run(L, E.FIXED)
base = dict(blend=E.wba(y, r0["blend"]), gate=E.wba(y, r0["gate"]), sk=E.wba(y, r0["sk"]))
assert all(abs(base[k] - E.REF[k]) <= 0.0005 for k in base), base
X = E.XSlot(B, XSLOT, "avail")
RAW = {}
for nm, spec in (("H9", a.h9), ("H11", a.h11)):
    _, raw, have, _, src = E.load_cand(f"{nm}={spec}", B)
    assert have.all() and np.isfinite(raw).all(), f"{nm} OOF가 모든 행에 있어야 합니다."
    RAW[nm] = raw
    print(f"{nm} {src}: 단독 OOF BA {E.wba(y, raw.argmax(1)):.4f} (온도 {B.best_t(raw)}) | fold별 " + " / ".join(f"{E.wba(y[b], raw[b].argmax(1)):.4f}" for _, b in B.folds))
t9, t11 = B.best_t(RAW["H9"]), B.best_t(RAW["H11"])
out = dict(w=list(W), names=list(RNAMES), pick=pick, h11=a.h11, h9=a.h9, standin=a.standin, xslot=XSLOT, base={k: round(v, 6) for k, v in base.items()},
           T_4B=T["lora"], T_H9=t9, T_H11=t11, b3_config_md5=__import__("hashlib").md5((ROOT / "analysis_v15/H3s_kernel/h3s_b3_config.json").read_bytes()).hexdigest(), cfgs={})
H3M = {"ii": "H3m2=out/v15/H3/s1042/oof_mean2.npz:oof", "i": "H3m=out/v15/H3/oof.npz:oof"}
for h3, rd in H3M.items():
    name8, raw8, have8, _, _ = E.load_cand(rd, B)
    assert have8.all()
    t8 = B.best_t(raw8)
    for with9 in (True, False):
        tag = f"{h3}_h9_h14" if with9 else f"{h3}_h14"
        w = list(W) if with9 else [W[0], W[1], 0.0, W[3]]
        s = sum(w)
        w = [x / s for x in w]
        nz = [(wi, Li) for wi, Li in zip(w, (L["lora"], E.lsm(raw8, t8), E.lsm(RAW["H9"], t9), E.lsm(RAW["H11"], t11))) if wi]
        Lx = dict(L, lora=nz[0][1] if len(nz) == 1 and nz[0][0] == 1 else E.lsm(sum(wi * Li for wi, Li in nz)))
        r = B.run(Lx, E.FIXED)
        TN, G2, st, nx = X.fit(r["gate_lp"])
        sk = E.sinkhorn_balance(G2, **E.SK).argmax(1)
        stt, _ = X.struct(r["gate_lp"], X.cl18, np.arange(B.n))
        _, Tf = X.h.nested_T(X.h.zvals(stt, X.xs), B.fold, B.y)
        fix, broke = int(((r0["sk"] != y) & (sk == y)).sum()), int(((r0["sk"] == y) & (sk != y)).sum())
        exp = dict(blend=round(E.wba(y, r["blend"]), 6), gate=round(E.wba(y, r["gate"]), 6), sk_nox=round(E.wba(y, r["sk"]), 6),
                   gate_x=round(E.wba(y, G2.argmax(1)), 6), sk=round(E.wba(y, sk), 6))
        out["cfgs"][tag] = dict(reader=rd, T_8B=t8, T_full={k: float(v) for k, v in Tf.items()}, T_nested={k: [float(v) for v in t] for k, t in TN.items()},
                                mix=dict(zip(KNAMES, w)), expect=exp, fix=fix, broke=broke, x_used=int(st["used"]), x_all=int(st["x"]))
        print(f"({tag}) " + " / ".join(f"{n} {x:.3f}" for n, x in zip(("4B", name8, "H9", "H11"), w)) + f" (온도 8B {t8}, H9 {t9}, H11 {t11}) + clean3 X: "
              f"블렌드 {exp['blend']:.6f} / 게이트 뒤 {exp['gate']:.6f} / X 뒤 {exp['gate_x']:.6f} / SK {exp['sk']:.6f} (X 없이 {exp['sk_nox']:.6f}) | "
              f"Δ SK {exp['sk'] - base['sk']:+.4f} | 고침 {fix} / 망침 {broke} | X {st['used']} / {st['x']} | 전체 OOF T {out['cfgs'][tag]['T_full']}")
for tag in ("ii_h9", "i_h9", "ii", "i"):   # 14B를 못 쓸 때 = (b″) 그대로
    c = dict(B3["cfgs"][tag])
    c["mix"] = dict(c["mix"], H14=0.0)
    c["from_b3"] = True
    out["cfgs"][tag] = c
    print(f"({tag}) = (b″) 상수 그대로: 가중 {c['mix']} SK {c['expect']['sk']:.6f}")
# v16-H7 설정과 견줌: 바뀌는 것은 *_h9_h14 둘뿐 (*_h14는 H11 1.0이라 같고, 14B 없는 넷은 (b″) 상수)
H7C = json.loads((ROOT / "analysis_v16/H7_ens14b/h7_config.json").read_text(encoding="utf-8"))
for tag, c in out["cfgs"].items():
    same = all(c[k] == H7C["cfgs"][tag][k] for k in ("mix", "T_full", "expect"))
    print(f"  v16-H7 대비 {tag}: {'같음' if same else '다름'} | 가중 {c['mix']} (H7 {H7C['cfgs'][tag]['mix']}) | SK {c['expect']['sk']} (H7 {H7C['cfgs'][tag]['expect']['sk']})")
    assert same == (not tag.endswith("_h9_h14")), (tag, same)
assert out["T_H9"] == H7C["T_H9"] and out["T_H11"] == H7C["T_H11"] and out["T_4B"] == H7C["T_4B"] and out["b3_config_md5"] == H7C["b3_config_md5"]
dst = HERE / "h2_w08_config.json"
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("저장:", dst.relative_to(ROOT))
print("### SELECT_W08 끝")
