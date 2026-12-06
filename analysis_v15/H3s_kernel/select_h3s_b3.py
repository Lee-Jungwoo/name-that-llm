"""v15-H3s (b″): 4B + H3m2 + H9 판독기 앙상블 커널의 상수(판독기 가중, X 슬롯 전체 OOF T_p, 서버 OOF 기대값)를 냅니다 (design.md 9장).

가중은 S1 지시(msg_16fd72555ab0, msg_fc8064c827d6)대로 `H9=<oof npz:키> bash analysis_v15/E1_reader_ensemble/run_e1.sh next`의 nested 결과에서 가져옵니다:
  X 판 로그(e1_next_4B_H3m2_H9_x.log)의 fold 5개가 고른 가중 가운데 가장 많이 나온 것(같은 수면 OOF 전체 SK가 높은 것). --w로 덮어쓸 수 있음.
구성 넷 (커널이 실행 중에 고름, design.md 9장):
  ii_h9 (기본): 4B / H3m 두 시드 로짓 평균(out/v15/H3/s1042/oof_mean2.npz) / H9 + clean3 X     ← 가중 = 위 nested 값
  i_h9        : 4B / H3m seed 42(out/v15/H3/oof.npz)                 / H9 + clean3 X     ← 같은 가중 (H3m fp16 검증이 못 미칠 때)
  ii, i       : H9을 쓰지 못할 때 = (b′)와 같은 구성·상수 (h3s_b2_config.json 그대로, 가중 0.2 / 0.8)
식은 tools/eval/ntl_eval.py config()와 같습니다: Lx["lora"] = lsm(Σ w_i · L_i) (몫 0인 판독기는 뺌, 몫 1 하나면 그 값 그대로), 게이트 입력도 섞은 값.

사용:
  .venv/bin/python -I -W ignore analysis_v15/H3s_kernel/select_h3s_b3.py --h9 out/v15/H9/ntl_lora_v15h9_oof.npz:oof \
      > analysis_v15/H3s_kernel/logs/select_h3s_b3.log                                   -> analysis_v15/H3s_kernel/h3s_b3_config.json
  틀 점검(가짜 H9, E1 로그 없음): --h9 out/v15/H3/s1042/oof.npz:oof --w 0.2/0.5/0.3 --standin  -> h3s_b3_config_standin.json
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
ap.add_argument("--h9", required=True, help="H9 OOF 로짓 npz[:키]")
ap.add_argument("--w", help="가중 4B/H3m2/H9 덮어쓰기, 예 0.2/0.5/0.3 (주면 E1 로그의 nested 대신 씀). S1 msg_ad5f6b3e12bf: 같은 가중 1/3 고정")
ap.add_argument("--e1-log", default="analysis_v15/E1_reader_ensemble/logs/e1_next_4B_H3m2_H9_x.log")
ap.add_argument("--standin", action="store_true", help="틀 점검: 가짜 H9, E1 로그 대조 없음, 다른 파일 이름으로 저장")
a = ap.parse_args()

XSLOT = "c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet"
RNAMES = ("4B", "H3m2", "H9")
B2 = json.loads((HERE / "h3s_b2_config.json").read_text(encoding="utf-8"))


def wkey(w):
    return " / ".join(f"{n} {x:.2f}" for n, x in zip(RNAMES, w))


# ---- 가중 고르기
pick = dict(source=None, nested=None, full_best=None)
if not a.standin:
    log = (ROOT / a.e1_log).read_text(encoding="utf-8")
    assert "### NTL_EVAL 끝" in log, f"{a.e1_log}가 끝나지 않았습니다."
    assert a.h9.split(":")[0] in log, f"{a.e1_log}의 H9 경로가 --h9 {a.h9}와 다릅니다."
    pat = r"\s*" + r" / ".join(rf"{n} ([0-9.]+)" for n in RNAMES)
    nested = [tuple(float(v) for v in m) for m in re.findall(r"^    fold [0-4]: 고른 가중" + pat, log, flags=re.M)]
    assert len(nested) == 5, f"nested fold 줄 {len(nested)}개 (5개여야 함)"
    full = re.search(r"^  \[OOF 전체 SK 최고 가중 \(고르기 편향 있음, 참고\)\]" + pat + r" \| SK ([0-9.]+)", log, flags=re.M)
    assert full, "OOF 전체 최고 가중 줄이 없습니다."
    full_w = tuple(float(v) for v in full.groups()[:3])
    line_sk = {tuple(float(v) for v in m[:3]): float(m[3]) for m in
               re.findall(r"^  \[판독기 " + pat.replace(r"\s*", "") + r" \+ X 슬롯 c3\] SK ([0-9.]+)", log, flags=re.M)}
    cnt = collections.Counter(nested)
    top = max(cnt.values())
    W = max([w for w, c in cnt.items() if c == top], key=lambda w: line_sk.get(w, -1))
    pick.update(source="e1_nested_mode", nested=[list(w) for w in nested], full_best=list(full_w), full_best_sk=float(full.group(4)), e1_sk_of_pick=line_sk.get(W))
    print(f"E1 nested fold 가중: {[wkey(w) for w in nested]} → 가장 많은 것 {wkey(W)} ({top}/5) | OOF 전체 최고 {wkey(full_w)} SK {full.group(4)}"
          + ("" if W == full_w else "  ※ nested 다수와 OOF 전체 최고가 다름"))
if a.w:
    W = tuple(float(v) for v in a.w.split("/"))
    pick["source"] = "--w"
    if not a.standin:   # E1 로그의 같은 가중 줄(소수 둘째 자리로 찍힘)과 대조
        hit = [s for w, s in line_sk.items() if np.allclose(w, W, atol=0.006)]
        assert len(hit) == 1, f"E1 로그에 --w {a.w}와 같은 가중 줄이 {len(hit)}개"
        pick["e1_sk_of_pick"] = hit[0]
        print(f"--w {wkey(W)} 사용 (E1 로그의 같은 가중 줄 SK {hit[0]})")
assert len(W) == 3 and abs(sum(W) - 1) < 1e-6, W
pick["w"] = list(W)

# ---- 기준 (ntl_eval 기준 재현)
B = E.Base()
y = B.y
T = {k: B.best_t(v) for k, v in B.raw.items()}
L = {k: E.lsm(v, T[k]) for k, v in B.raw.items()}
r0 = B.run(L, E.FIXED)
base = dict(blend=E.wba(y, r0["blend"]), gate=E.wba(y, r0["gate"]), sk=E.wba(y, r0["sk"]))
assert all(abs(base[k] - E.REF[k]) <= 0.0005 for k in base), base
X = E.XSlot(B, XSLOT, "avail")
_, raw9, have9, _, src9 = E.load_cand(f"H9={a.h9}", B)
assert have9.all() and np.isfinite(raw9).all(), "H9 OOF가 모든 행에 있어야 합니다."
t9 = B.best_t(raw9)
z9 = np.load(ROOT / a.h9.split(":")[0])
print(f"H9 {src9}: 단독 OOF BA {E.wba(y, raw9.argmax(1)):.4f} (온도 {t9}) | fold별 " + " / ".join(f"{E.wba(y[b], raw9[b].argmax(1)):.4f}" for _, b in B.folds)
      + f" | npz 키 {z9.files}")
out = dict(w=list(W), names=list(RNAMES), pick=pick, h9=a.h9, standin=a.standin, xslot=XSLOT, base={k: round(v, 6) for k, v in base.items()}, T_4B=T["lora"], T_H9=t9, cfgs={})
H3M = {"ii_h9": "H3m2=out/v15/H3/s1042/oof_mean2.npz:oof", "i_h9": "H3m=out/v15/H3/oof.npz:oof"}
for tag, rd in H3M.items():
    name8, raw8, have8, _, _ = E.load_cand(rd, B)
    assert have8.all()
    t8 = B.best_t(raw8)
    nz = [(wi, Li) for wi, Li in zip(W, (L["lora"], E.lsm(raw8, t8), E.lsm(raw9, t9))) if wi]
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
                            mix=dict(zip(("4B", "H3m", "H9"), W)), expect=exp, fix=fix, broke=broke, x_used=int(st["used"]), x_all=int(st["x"]))
    print(f"({tag}) 4B {W[0]:.2f} / {name8} {W[1]:.2f} (온도 {t8}) / H9 {W[2]:.2f} (온도 {t9}) + clean3 X: 블렌드 {exp['blend']:.6f} / 게이트 뒤 {exp['gate']:.6f} / "
          f"X 뒤 {exp['gate_x']:.6f} / SK {exp['sk']:.6f} (X 없이 {exp['sk_nox']:.6f}) | Δ SK {exp['sk'] - base['sk']:+.4f} | 고침 {fix} / 망침 {broke} | "
          f"X {st['used']} / {st['x']} | 전체 OOF T {out['cfgs'][tag]['T_full']}")
    if tag == "ii_h9" and not a.standin and pick.get("e1_sk_of_pick") is not None:
        assert abs(round(exp["sk"], 4) - pick["e1_sk_of_pick"]) < 1e-9, f"E1 로그의 같은 가중 SK {pick['e1_sk_of_pick']}과 다릅니다: {exp['sk']}"
        print(f"  E1 로그의 같은 가중 줄 SK {pick['e1_sk_of_pick']} = 이 계산")
for tag in ("ii", "i"):   # H9을 못 쓸 때 = (b′) 그대로
    c = B2["cfgs"][tag]
    out["cfgs"][tag] = dict(reader=c["reader"], T_8B=c["T_8B"], T_full=c["T_full"], T_nested=c["T_nested"], mix={"4B": round(1 - B2["w8"], 4), "H3m": B2["w8"], "H9": 0.0},
                            expect=c["expect"], fix=c["fix"], broke=c["broke"], x_used=c["x_used"], x_all=c["x_all"], from_b2=True)
    print(f"({tag}) = (b′) 상수 그대로: SK {c['expect']['sk']:.6f}")
dst = HERE / ("h3s_b3_config_standin.json" if a.standin else "h3s_b3_config.json")
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("저장:", dst.relative_to(ROOT))
print("### SELECT_H3S_B3 끝")
