"""v17-H3: H9 + H6(Mistral) + H11(14B) 판독기 앙상블 커널의 상수(판독기 가중, X 슬롯 전체 OOF T_p, 서버 OOF 기대값)를 냅니다 (design.md 3장).

가중 (결과 전 고정):
  --equal          : R16′ 먼저 push = 같은 가중 1/3 (E1 로그 없이)
  (기본)           : E1 `run_e1.sh one v17h3_H9_H11_H6_x …` 로그(X 판)에서 Snest = nested SK, Seq = 같은 가중 1/3 SK.
                     Snest > Seq + 0.001이면 nested(fold 5개가 고른 가중 가운데 가장 많은 것, 같은 수면 OOF 전체 SK가 높은 것), 아니면 같은 가중 1/3.
                     고른 가중에서 H6 몫이 0이면 멈춤(다시 push하지 않음, design.md 3.1의 4).
  --w a/b/c        : 틀 점검(--standin)에서만.
구성 일곱 (커널이 실행 중에 고름, design.md 3.2): r_h9_mi_h14 (기본, 고른 가중), 못 쓴 판독기를 뺀 여섯 = 그 몫을 빼고 다시 정규화.
식은 tools/eval/ntl_eval.py config()와 같습니다: Lx["lora"] = lsm(Σ w_i · L_i) (몫 0인 판독기는 뺌, 몫 1 하나면 그대로), 게이트 입력도 섞은 값.

사용:
  .venv/bin/python -I -W ignore analysis_v17/H3_ens_mistral/select_h3.py --equal > analysis_v17/H3_ens_mistral/logs/select_h3_eq.log     -> h3_config.json
  .venv/bin/python -I -W ignore analysis_v17/H3_ens_mistral/select_h3.py > analysis_v17/H3_ens_mistral/logs/select_h3.log            -> h3_config.json (E1 뒤)
  틀 점검(가짜 H6): --h6 out/v15/H3/s1042/oof.npz:oof --equal --standin -> h3_config_standin.json
"""
import argparse
import collections
import hashlib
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
ap.add_argument("--h6", default="out/v16/H6/ntl_lora_v16h6_oof.npz:oof", help="H6(Mistral) OOF 로짓 npz[:키]")
ap.add_argument("--h9", default="out/v15/H9/ntl_lora_v15h9_oof.npz:oof")
ap.add_argument("--h11", default="out/v15/H11/oof.npz:oof")
ap.add_argument("--equal", action="store_true", help="같은 가중 1/3 (R16′ 먼저 push, E1 로그 없이)")
ap.add_argument("--w", help="가중 H9/H6/H11 덮어쓰기 (틀 점검용)")
ap.add_argument("--e1-log", default="analysis_v15/E1_reader_ensemble/logs/e1_v17h3_H9_H11_H6_x.log")
ap.add_argument("--margin", type=float, default=0.001, help="nested가 같은 가중보다 이만큼 넘게 높아야 nested (design.md 3.1)")
ap.add_argument("--standin", action="store_true", help="틀 점검: 가짜 H6, 다른 파일 이름으로 저장")
a = ap.parse_args()

XSLOT = "c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet"
RNAMES = ("H9", "H11", "H6")       # E1 로그 순서
KEYS = {"H9": "H9", "H11": "H14", "H6": "MI"}   # 커널 CFG h3s_mix 키
ORDER = ("H9", "H6", "H11")        # 커널 섞는 순서(H9 → MI → H14), w 순서도 이것
EQ = (1 / 3, 1 / 3, 1 / 3)


def wkey(w, names=ORDER):
    return " / ".join(f"{n} {x:.2f}" for n, x in zip(names, w))


pick = dict(source=None)
if a.w:
    assert a.standin, "--w는 틀 점검(--standin)에서만 씁니다 (본 실행은 design.md 3.1 규칙)."
    W = tuple(float(v) for v in a.w.split("/"))
    pick["source"] = "--w"
elif a.equal:
    W = EQ
    pick["source"] = "equal_1/3"
else:
    log = (ROOT / a.e1_log).read_text(encoding="utf-8")
    assert "### NTL_EVAL 끝" in log, f"{a.e1_log}가 끝나지 않았습니다."
    for p in (a.h9, a.h11, a.h6):
        assert p.split(":")[0] in log, f"{a.e1_log}에 {p}가 없습니다."
    assert "X 슬롯 c3" in log, "X 판 로그가 아닙니다."
    pat = r"\s*" + r" / ".join(rf"{n} ([0-9.]+)" for n in RNAMES)
    nested = [tuple(float(v) for v in m) for m in re.findall(r"^    fold [0-4]: 고른 가중" + pat, log, flags=re.M)]
    assert len(nested) == 5, f"nested fold 줄 {len(nested)}개 (5개여야 함)"
    m_n = re.search(r"^  \[nested: fold 밖 SK로 판독기 가중을 고름 \(격자 (\d+)개\)\] SK ([0-9.]+) Δ ([+-][0-9.]+)", log, flags=re.M)
    m_e = re.search(r"^  \[같은 가중 고정 1/3\]" + pat + r" \| SK ([0-9.]+) Δ ([+-][0-9.]+)", log, flags=re.M)
    full = re.search(r"^  \[OOF 전체 SK 최고 가중 \(고르기 편향 있음, 참고\)\]" + pat + r" \| SK ([0-9.]+)", log, flags=re.M)
    assert m_n and m_e and full, "nested·같은 가중·OOF 전체 최고 줄 가운데 없는 것이 있습니다."
    s_nest, s_eq = float(m_n.group(2)), float(m_e.group(4))
    line_sk = {tuple(float(v) for v in m[:3]): float(m[3]) for m in
               re.findall(r"^  \[판독기 " + pat.replace(r"\s*", "") + r" \+ X 슬롯 c3\] SK ([0-9.]+)", log, flags=re.M)}
    cnt = collections.Counter(nested)
    top = max(cnt.values())
    w_mode = max([w for w, c in cnt.items() if c == top], key=lambda w: line_sk.get(w, -1))
    use_nested = s_nest > s_eq + a.margin
    w_e1 = w_mode if use_nested else (1 / 3, 1 / 3, 1 / 3)
    W = tuple(w_e1[RNAMES.index(n)] for n in ORDER)
    pick.update(source="e1_nested_mode" if use_nested else "equal_1/3_rule", nested=[list(w) for w in nested], nested_sk=s_nest, equal_sk=s_eq,
                grid=int(m_n.group(1)), margin=a.margin, nested_mode=list(w_mode), nested_mode_sk=line_sk.get(w_mode),
                full_best=[float(v) for v in full.groups()[:3]], full_best_sk=float(full.group(4)), e1_sk_of_pick=(line_sk.get(w_mode) if use_nested else s_eq), e1_names=list(RNAMES))
    print(f"E1 X 판: nested SK {s_nest:.4f} (격자 {m_n.group(1)}개) / 같은 가중 1/3 SK {s_eq:.4f} → "
          f"{'nested' if use_nested else '같은 가중 1/3'} (규칙: nested > 같은 가중 + {a.margin})")
    print(f"  nested fold 가중(E1 순서 {RNAMES}): {[wkey(w, RNAMES) for w in nested]} → 가장 많은 것 {wkey(w_mode, RNAMES)} ({top}/5, OOF 전체 SK {line_sk.get(w_mode)}) | "
          f"OOF 전체 최고 {wkey(pick['full_best'], RNAMES)} SK {full.group(4)}")
assert len(W) == 3 and abs(sum(W) - 1) < 1e-6, W
pick["w"] = list(W)
if W[ORDER.index("H6")] == 0:
    print(f"고른 가중 {wkey(W)}: H6 몫 0 → v16-H7 구성과 같은 판독기라 다시 push하지 않습니다 (design.md 3.1의 4). h3_config.json을 쓰지 않음.")
    print("### SELECT_H3 끝 (H6 몫 0, 쓰지 않음)")
    sys.exit(0)
assert all(W), f"몫 0인 판독기가 있으면 구성 표를 만들지 않습니다: {W}"

# ---- 기준 (ntl_eval 기준 재현)
B = E.Base()
y = B.y
T = {k: B.best_t(v) for k, v in B.raw.items()}
L = {k: E.lsm(v, T[k]) for k, v in B.raw.items()}
r0 = B.run(L, E.FIXED)
base = dict(blend=E.wba(y, r0["blend"]), gate=E.wba(y, r0["gate"]), sk=E.wba(y, r0["sk"]))
assert all(abs(base[k] - E.REF[k]) <= 0.0005 for k in base), base
X = E.XSlot(B, XSLOT, "avail")
RAW, TT, SRC = {}, {}, {}
for nm, spec in (("H9", a.h9), ("H6", a.h6), ("H11", a.h11)):
    _, raw, have, _, src = E.load_cand(f"{nm}={spec}", B)
    assert have.all() and np.isfinite(raw).all(), f"{nm} OOF가 모든 행에 있어야 합니다."
    RAW[nm], TT[nm], SRC[nm] = raw, B.best_t(raw), src
    print(f"{nm} {src}: 단독 OOF BA {E.wba(y, raw.argmax(1)):.4f} (온도 {TT[nm]}) | fold별 " + " / ".join(f"{E.wba(y[b], raw[b].argmax(1)):.4f}" for _, b in B.folds))
for i, n1 in enumerate(ORDER):
    for n2 in ORDER[i + 1:]:
        p1, p2 = RAW[n1].argmax(1), RAW[n2].argmax(1)
        print(f"  {n1} vs {n2}: 1순위 다름 {(p1 != p2).mean():.4f} | 둘 다 틀림 {((p1 != y) & (p2 != y)).mean():.4f}")
out = dict(w=list(W), names=list(ORDER), pick=pick, h6=a.h6, h9=a.h9, h11=a.h11, standin=a.standin, xslot=XSLOT, base={k: round(v, 6) for k, v in base.items()},
           T={n: TT[n] for n in ORDER}, h6_md5=hashlib.md5((ROOT / a.h6.split(":")[0]).read_bytes()).hexdigest(), cfgs={})
TAGS = {"r_h9_mi_h14": ("H9", "H6", "H11"), "r_h9_h14": ("H9", "H11"), "r_h9_mi": ("H9", "H6"), "r_mi_h14": ("H6", "H11"),
        "r_h9": ("H9",), "r_mi": ("H6",), "r_h14": ("H11",)}
for tag, use in TAGS.items():
    w = [W[j] if n in use else 0.0 for j, n in enumerate(ORDER)]
    s = sum(w)
    w = [x / s for x in w]
    nz = [(wi, E.lsm(RAW[n], TT[n])) for wi, n in zip(w, ORDER) if wi]
    Lx = dict(L, lora=nz[0][1] if len(nz) == 1 and nz[0][0] == 1 else E.lsm(sum(wi * Li for wi, Li in nz)))
    r = B.run(Lx, E.FIXED)
    TN, G2, st, nx = X.fit(r["gate_lp"])
    sk = E.sinkhorn_balance(G2, **E.SK).argmax(1)
    stt, _ = X.struct(r["gate_lp"], X.cl18, np.arange(B.n))
    _, Tf = X.h.nested_T(X.h.zvals(stt, X.xs), B.fold, B.y)
    fix, broke = int(((r0["sk"] != y) & (sk == y)).sum()), int(((r0["sk"] == y) & (sk != y)).sum())
    exp = dict(blend=round(E.wba(y, r["blend"]), 6), gate=round(E.wba(y, r["gate"]), 6), sk_nox=round(E.wba(y, r["sk"]), 6),
               gate_x=round(E.wba(y, G2.argmax(1)), 6), sk=round(E.wba(y, sk), 6))
    mix = {"4B": 0.0, "H3m": 0.0, "H9": w[0], "MI": w[1], "H14": w[2]}
    out["cfgs"][tag] = dict(readers=list(use), T_full={k: float(v) for k, v in Tf.items()}, T_nested={k: [float(v) for v in t] for k, t in TN.items()},
                            mix=mix, expect=exp, fix=fix, broke=broke, x_used=int(st["used"]), x_all=int(st["x"]))
    print(f"({tag}) " + " / ".join(f"{n} {x:.3f}" for n, x in zip(ORDER, w)) + " + clean3 X: "
          f"블렌드 {exp['blend']:.6f} / 게이트 뒤 {exp['gate']:.6f} / X 뒤 {exp['gate_x']:.6f} / SK {exp['sk']:.6f} (X 없이 {exp['sk_nox']:.6f}) | "
          f"Δ SK(대 V11) {exp['sk'] - base['sk']:+.4f} | 고침 {fix} / 망침 {broke} | X {st['used']} / {st['x']} | 전체 OOF T {out['cfgs'][tag]['T_full']}")
    if tag == "r_h9_mi_h14" and pick.get("e1_sk_of_pick") is not None:
        assert abs(round(exp["sk"], 4) - pick["e1_sk_of_pick"]) < 1e-9, f"E1 로그의 고른 가중 줄 SK {pick['e1_sk_of_pick']}과 다릅니다: {exp['sk']}"
        print(f"  E1 로그의 고른 가중 줄 SK {pick['e1_sk_of_pick']} = 이 계산")
dst = HERE / ("h3_config_standin.json" if a.standin else "h3_config.json")
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("저장:", dst.relative_to(ROOT))
print("### SELECT_H3 끝")
