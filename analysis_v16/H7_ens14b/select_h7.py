"""v16-H7: 4B + H3m2 + H9 + H11(14B) 판독기 앙상블 커널의 상수(판독기 가중, X 슬롯 전체 OOF T_p, 서버 OOF 기대값)를 냅니다 (design.md 3장).

가중 고르기 (design.md 3장 2, 결과 전 고정): E1 `run_e1.sh one next_4B_H3m2_H9_H11_x …` 로그(X 판)에서
  Snest = nested SK, Seq = 같은 가중 1/4 SK. Snest > Seq + 0.001이면 nested(fold 5개가 고른 가중 가운데 가장 많은 것, 같은 수면 OOF 전체 SK가 높은 것),
  그 밖에는 같은 가중 1/4.  --w로 덮어쓸 수 있음(틀 점검용).
구성 여덟 (커널이 실행 중에 고름, design.md 3장 4·4장):
  ii_h9_h14 (기본): 4B / H3m 두 시드 평균 / H9 / H11  ← 고른 가중
  i_h9_h14        : 4B / H3m seed 42     / H9 / H11  ← 같은 가중 (H3m fp16 검증이 못 미칠 때)
  ii_h14, i_h14   : H9을 못 쓸 때 — 고른 가중에서 H9 몫을 빼고 다시 정규화
  ii_h9, i_h9, ii, i : 14B를 못 쓸 때 = (b″) 상수 그대로 (analysis_v15/H3s_kernel/h3s_b3_config.json 원문, mix에 H14 0만 더함)
식은 tools/eval/ntl_eval.py config()와 같습니다: Lx["lora"] = lsm(Σ w_i · L_i) (몫 0인 판독기는 뺌), 게이트 입력도 섞은 값.

사용:
  .venv/bin/python -I -W ignore analysis_v16/H7_ens14b/select_h7.py --h11 out/v15/H11/oof.npz:oof > analysis_v16/H7_ens14b/logs/select_h7.log
      -> analysis_v16/H7_ens14b/h7_config.json
  틀 점검(가짜 H11, E1 로그 없음): --h11 out/v15/H3/s1042/oof.npz:oof --w 0.25/0.25/0.25/0.25 --standin -> h7_config_standin.json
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
ap.add_argument("--h11", required=True, help="H11(14B) OOF 로짓 npz[:키]")
ap.add_argument("--h9", default="out/v15/H9/ntl_lora_v15h9_oof.npz:oof")
ap.add_argument("--w", help="가중 4B/H3m2/H9/H11 덮어쓰기 (틀 점검용)")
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


# ---- 가중 고르기
pick = dict(source=None, nested=None, full_best=None)
if not a.standin:
    log = (ROOT / a.e1_log).read_text(encoding="utf-8")
    assert "### NTL_EVAL 끝" in log, f"{a.e1_log}가 끝나지 않았습니다."
    assert a.h11.split(":")[0] in log and a.h9.split(":")[0] in log, f"{a.e1_log}의 H11·H9 경로가 인자와 다릅니다."
    assert "--xslot" in log or "X 슬롯 c3" in log, "X 판 로그가 아닙니다."
    pat = r"\s*" + r" / ".join(rf"{n} ([0-9.]+)" for n in RNAMES)
    nested = [tuple(float(v) for v in m) for m in re.findall(r"^    fold [0-4]: 고른 가중" + pat, log, flags=re.M)]
    assert len(nested) == 5, f"nested fold 줄 {len(nested)}개 (5개여야 함)"
    m_n = re.search(r"^  \[nested: fold 밖 SK로 판독기 가중을 고름 \(격자 (\d+)개\)\] SK ([0-9.]+) Δ ([+-][0-9.]+)", log, flags=re.M)
    m_e = re.search(r"^  \[같은 가중 고정 1/4\]" + pat + r" \| SK ([0-9.]+) Δ ([+-][0-9.]+)", log, flags=re.M)
    full = re.search(r"^  \[OOF 전체 SK 최고 가중 \(고르기 편향 있음, 참고\)\]" + pat + r" \| SK ([0-9.]+)", log, flags=re.M)
    assert m_n and m_e and full, "nested·같은 가중·OOF 전체 최고 줄 가운데 없는 것이 있습니다."
    s_nest, s_eq = float(m_n.group(2)), float(m_e.group(5))
    full_w = tuple(float(v) for v in full.groups()[:4])
    line_sk = {tuple(float(v) for v in m[:4]): float(m[4]) for m in
               re.findall(r"^  \[판독기 " + pat.replace(r"\s*", "") + r" \+ X 슬롯 c3\] SK ([0-9.]+)", log, flags=re.M)}
    cnt = collections.Counter(nested)
    top = max(cnt.values())
    w_mode = max([w for w, c in cnt.items() if c == top], key=lambda w: line_sk.get(w, -1))
    use_nested = s_nest > s_eq + a.margin
    W = w_mode if use_nested else (0.25, 0.25, 0.25, 0.25)
    pick.update(source="e1_nested_mode" if use_nested else "equal_1/4", nested=[list(w) for w in nested], nested_sk=s_nest, equal_sk=s_eq,
                grid=int(m_n.group(1)), margin=a.margin, nested_mode=list(w_mode), nested_mode_sk=line_sk.get(w_mode),
                full_best=list(full_w), full_best_sk=float(full.group(5)), e1_sk_of_pick=(line_sk.get(w_mode) if use_nested else s_eq))
    print(f"E1 X 판: nested SK {s_nest:.4f} (격자 {m_n.group(1)}개) / 같은 가중 1/4 SK {s_eq:.4f} → "
          f"{'nested' if use_nested else '같은 가중 1/4'} (규칙: nested > 같은 가중 + {a.margin})")
    print(f"  nested fold 가중: {[wkey(w) for w in nested]} → 가장 많은 것 {wkey(w_mode)} ({top}/5, OOF 전체 SK {line_sk.get(w_mode)}) | "
          f"OOF 전체 최고 {wkey(full_w)} SK {full.group(5)}")
if a.w:
    W = tuple(float(v) for v in a.w.split("/"))
    pick["source"] = "--w"
    assert a.standin, "--w는 틀 점검(--standin)에서만 씁니다 (본 실행은 design.md 3장 규칙)."
assert len(W) == 4 and abs(sum(W) - 1) < 1e-6, W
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
        if tag == "ii_h9_h14" and not a.standin and pick.get("e1_sk_of_pick") is not None:
            assert abs(round(exp["sk"], 4) - pick["e1_sk_of_pick"]) < 1e-9, f"E1 로그의 같은 가중 SK {pick['e1_sk_of_pick']}과 다릅니다: {exp['sk']}"
            print(f"  E1 로그의 고른 가중 줄 SK {pick['e1_sk_of_pick']} = 이 계산")
for tag in ("ii_h9", "i_h9", "ii", "i"):   # 14B를 못 쓸 때 = (b″) 그대로
    c = dict(B3["cfgs"][tag])
    c["mix"] = dict(c["mix"], H14=0.0)
    c["from_b3"] = True
    out["cfgs"][tag] = c
    print(f"({tag}) = (b″) 상수 그대로: 가중 {c['mix']} SK {c['expect']['sk']:.6f}")
dst = HERE / ("h7_config_standin.json" if a.standin else "h7_config.json")
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("저장:", dst.relative_to(ROOT))
print("### SELECT_H7 끝")
