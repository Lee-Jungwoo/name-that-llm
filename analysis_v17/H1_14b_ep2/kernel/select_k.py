"""v17-H1 커널 (design.md 11장): H9 + (H11) + V17H1 판독기 앙상블 커널의 상수(더할지·바꿀지, 판독기 가중, X 슬롯 전체 OOF T_p, 서버 OOF 기대값)를 냅니다.
v18-H2 select_ll.py의 사본(판독기 H5 → V17H1)에 '더하기(H9 + H11 + V17H1) / 바꾸기(H9 + V17H1)' 고르기를 더한 것입니다. 식은 tools/eval/ntl_eval.py 클래스 그대로.

규칙 (결과 전 고정, design.md 11.2):
  E1 두 판(서버 expq, X 판): add = `run_e1.sh one v17h1_H9_H11_V17_x "H9=…,H11=…,V17=…" x mix`, rep = `run_e1.sh one v17h1_H9_V17_x "H9=…,V17=…" x mix`.
  (1) 판마다 가중: nested SK > 같은 가중 SK + 0.001이면 nested(fold 5개가 고른 가중 가운데 가장 많은 것, 같은 수면 OOF 전체 SK가 높은 것), 아니면 같은 가중.
  (2) 더할지·바꿀지: nested_add > nested_rep + 0.001이면 더하기, 아니면 바꾸기 (14B 하나 더는 숨은 test 약 1.6시간·실패 지점 하나를 더하므로 잡음 안이면 바꾸기).
      더하기에서 고른 가중의 H11 몫이 0이면 바꾸기로(같은 판독기 구성), V17H1 몫이 0이면 멈춤(v18 기준과 같은 판독기라 push 안 함).
  (3) 실패 기준(커널 만들지 않음): V17H1 단독 OOF BA < 0.6376(H11 단독), 또는 nested_add − v18 기준 SK(0.677594) < 0 (S1 msg_2735d1fc3ec6),
      또는 바꾸기를 골랐을 때 nested_rep − v18 기준 SK < 0.
구성 (커널이 실행 중에 고름): 더하기 = r_h9_h14_h17 (기본) + 못 쓴 판독기를 뺀 여섯, 바꾸기 = r_h9_h17 + r_h9 + r_h17 (못 쓴 판독기 몫을 빼고 다시 정규화).

사용:
  .venv/bin/python -I -W ignore analysis_v17/H1_14b_ep2/kernel/select_k.py > analysis_v17/H1_14b_ep2/kernel/logs/select_k.log   -> k_config.json (E1 두 판 뒤)
  틀 점검(가짜 V17H1): --v17 out/v16/H6/ntl_lora_v16h6_oof.npz:oof --w 0.4/0.3/0.3 --mode add --standin -> k_config_standin.json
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
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--v17", default="out/v17/H1/oof.npz:oof", help="V17H1 OOF 로짓 npz[:키] (Colab train_v17h1_run.py 산출, H11 oof.npz와 같은 키)")
ap.add_argument("--h9", default="out/v15/H9/ntl_lora_v15h9_oof.npz:oof")
ap.add_argument("--h11", default="out/v15/H11/oof.npz:oof")
ap.add_argument("--e1-add", default="analysis_v15/E1_reader_ensemble/logs/e1_v17h1_H9_H11_V17_x.log")
ap.add_argument("--e1-rep", default="analysis_v15/E1_reader_ensemble/logs/e1_v17h1_H9_V17_x.log")
ap.add_argument("--margin", type=float, default=0.001, help="nested가 같은 가중보다, 더하기가 바꾸기보다 이만큼 넘게 높아야 함 (design.md 11.2)")
ap.add_argument("--v18-sk", type=float, default=0.677594, help="v18 기준 구성(H9 0.4 / H11 0.6 + X) OOF SK — 실패 기준의 nested 비교")
ap.add_argument("--v17-min", type=float, default=0.6376, help="V17H1 단독 OOF BA 하한 = H11 단독 (design.md 5장)")
ap.add_argument("--w", help="가중 덮어쓰기 (틀 점검용, --mode 순서: add H9/H11/V17H1, replace H9/V17H1)")
ap.add_argument("--mode", choices=("add", "replace"), help="틀 점검용 (본 실행은 규칙이 정함)")
ap.add_argument("--standin", action="store_true", help="틀 점검: 가짜 V17H1, 다른 파일 이름으로 저장")
a = ap.parse_args()

XSLOT = "c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet"
KEYS = {"H9": "H9", "H11": "H14", "V17": "H17"}   # E1 이름 → 커널 CFG h3s_mix 키
ORD = {"add": ("H9", "H11", "V17"), "replace": ("H9", "V17")}   # E1 로그 순서 = 커널 섞는 순서(H9 → H14 → H17)


def wkey(w, names):
    return " / ".join(f"{n} {x:.2f}" for n, x in zip(names, w))


def read_e1(path, names, specs):
    """E1 X 판 로그에서 nested·같은 가중·OOF 전체 최고와 고른 가중(규칙 (1))."""
    log = (ROOT / path).read_text(encoding="utf-8")
    assert "### NTL_EVAL 끝" in log, f"{path}가 끝나지 않았습니다."
    for p in specs:
        assert p.split(":")[0] in log, f"{path}에 {p}가 없습니다."
    assert "X 슬롯 c3" in log, "X 판 로그가 아닙니다."
    pat = r"\s*" + r" / ".join(rf"{n} ([0-9.]+)" for n in names)
    nested = [tuple(float(v) for v in m) for m in re.findall(r"^    fold [0-4]: 고른 가중" + pat, log, flags=re.M)]
    assert len(nested) == 5, f"nested fold 줄 {len(nested)}개 (5개여야 함)"
    m_n = re.search(r"^  \[nested: fold 밖 SK로 판독기 가중을 고름 \(격자 (\d+)개\)\] SK ([0-9.]+) Δ ([+-][0-9.]+)", log, flags=re.M)
    m_e = re.search(r"^  \[같은 가중 고정 1/\d\]" + pat + r" \| SK ([0-9.]+) Δ ([+-][0-9.]+)", log, flags=re.M)
    full = re.search(r"^  \[OOF 전체 SK 최고 가중 \(고르기 편향 있음, 참고\)\]" + pat + r" \| SK ([0-9.]+)", log, flags=re.M)
    assert m_n and m_e and full, f"{path}: nested·같은 가중·OOF 전체 최고 줄 가운데 없는 것이 있습니다."
    n = len(names)
    s_nest, s_eq = float(m_n.group(2)), float(m_e.group(n + 1))
    line_sk = {tuple(float(v) for v in m[:n]): float(m[n]) for m in
               re.findall(r"^  \[판독기 " + pat.replace(r"\s*", "") + r" \+ X 슬롯 c3\] SK ([0-9.]+)", log, flags=re.M)}
    cnt = collections.Counter(nested)
    top = max(cnt.values())
    w_mode = max([w for w, c in cnt.items() if c == top], key=lambda w: line_sk.get(w, -1))
    use_nested = s_nest > s_eq + a.margin
    w = w_mode if use_nested else tuple(1.0 / n for _ in range(n))
    r = dict(names=list(names), nested=[list(x) for x in nested], nested_sk=s_nest, equal_sk=s_eq, grid=int(m_n.group(1)), nested_mode=list(w_mode), nested_mode_sk=line_sk.get(w_mode),
             full_best=[float(v) for v in full.groups()[:n]], full_best_sk=float(full.group(n + 1)), source="e1_nested_mode" if use_nested else "equal_rule", w=list(w),
             e1_sk_of_pick=(line_sk.get(w_mode) if use_nested else s_eq), log=path)
    print(f"E1 {path}: nested SK {s_nest:.4f} (격자 {m_n.group(1)}개) / 같은 가중 SK {s_eq:.4f} → {'nested' if use_nested else '같은 가중'} {wkey(w, names)} (규칙: nested > 같은 가중 + {a.margin}) | "
          f"nested fold 가중 {[wkey(x, names) for x in nested]} → 가장 많은 것 {wkey(w_mode, names)} ({top}/5, OOF 전체 SK {line_sk.get(w_mode)}) | OOF 전체 최고 {wkey(r['full_best'], names)} SK {full.group(n + 1)}")
    return r


# ---- 기준 (ntl_eval 기준 재현) · 판독기 OOF
B = E.Base()
y = B.y
RAW, TT, SRC = {}, {}, {}
for nm, spec in (("H9", a.h9), ("H11", a.h11), ("V17", a.v17)):
    _, raw, have, _, src = E.load_cand(f"{nm}={spec}", B)
    assert have.all() and np.isfinite(raw).all(), f"{nm} OOF가 모든 행에 있어야 합니다."
    RAW[nm], TT[nm], SRC[nm] = raw, B.best_t(raw), src
    print(f"{nm} {src}: 단독 OOF BA {E.wba(y, raw.argmax(1)):.4f} (온도 {TT[nm]}) | fold별 " + " / ".join(f"{E.wba(y[b], raw[b].argmax(1)):.4f}" for _, b in B.folds))
ba17 = E.wba(y, RAW["V17"].argmax(1))
pick = dict(v17_ba=round(ba17, 6))
if a.w:
    assert a.standin and a.mode, "--w는 틀 점검(--standin --mode)에서만 씁니다 (본 실행은 design.md 11.2 규칙)."
    MODE, W = a.mode, tuple(float(v) for v in a.w.split("/"))
    pick.update(source="--w", mode=MODE)
else:
    assert not a.standin and not a.mode
    # ---- 실패 기준 (3) 첫째: V17H1 단독
    if ba17 < a.v17_min:
        print(f"실패 기준: V17H1 단독 OOF BA {ba17:.4f} < {a.v17_min} (H11 단독) → 커널에 넣지 않음, v16-H4를 다시 앞에 (design.md 5장)")
        print("### SELECT_K 끝 (실패 기준, 쓰지 않음)")
        sys.exit(0)
    ra = read_e1(a.e1_add, ORD["add"], (a.h9, a.h11, a.v17))
    rr = read_e1(a.e1_rep, ORD["replace"], (a.h9, a.v17))
    d_add, d_rep = ra["nested_sk"] - a.v18_sk, rr["nested_sk"] - a.v18_sk
    MODE = "add" if ra["nested_sk"] > rr["nested_sk"] + a.margin else "replace"
    why = f"nested 더하기 {ra['nested_sk']:.4f} vs 바꾸기 {rr['nested_sk']:.4f} (+{a.margin} 넘게 높아야 더하기)"
    if MODE == "add" and ra["w"][1] == 0:
        MODE, why = "replace", why + " → 더하기의 고른 가중에서 H11 몫 0이라 바꾸기"
    r = ra if MODE == "add" else rr
    W = tuple(r["w"])
    pick.update(source=r["source"], mode=MODE, why=why, add=ra, rep=rr, nested_add_minus_v18=round(d_add, 6), nested_rep_minus_v18=round(d_rep, 6), e1_sk_of_pick=r["e1_sk_of_pick"])
    print(f"더할지·바꿀지: {why} → {MODE}")
    print(f"실패 기준: nested 더하기 − v18 기준 {a.v18_sk} = {d_add:+.4f} (< 0: {d_add < 0}) | 바꾸기 고름이면 nested 바꾸기 − v18 기준 = {d_rep:+.4f} (< 0: {d_rep < 0})")
    if d_add < 0 or (MODE == "replace" and d_rep < 0):
        print("### SELECT_K 끝 (실패 기준: nested − v18 기준 < 0, 제출 안 함·k_config.json 쓰지 않음)")
        sys.exit(0)
    if W[-1] == 0:
        print(f"고른 가중 {wkey(W, ORD[MODE])}: V17H1 몫 0 → v18 기준과 같은 판독기라 push하지 않습니다. k_config.json을 쓰지 않음.")
        print("### SELECT_K 끝 (V17H1 몫 0, 쓰지 않음)")
        sys.exit(0)
names = ORD[MODE]
assert len(W) == len(names) and abs(sum(W) - 1) < 1e-6 and all(W), (W, names)
pick["w"] = list(W)

r0 = B.run({k: E.lsm(v, B.best_t(v)) for k, v in B.raw.items()}, E.FIXED)
T = {k: B.best_t(v) for k, v in B.raw.items()}
L = {k: E.lsm(v, T[k]) for k, v in B.raw.items()}
base = dict(blend=E.wba(y, r0["blend"]), gate=E.wba(y, r0["gate"]), sk=E.wba(y, r0["sk"]))
assert all(abs(base[k] - E.REF[k]) <= 0.0005 for k in base), base
X = E.XSlot(B, XSLOT, "avail")
for i, n1 in enumerate(names):
    for n2 in names[i + 1:]:
        p1, p2 = RAW[n1].argmax(1), RAW[n2].argmax(1)
        print(f"  {n1} vs {n2}: 1순위 다름 {(p1 != p2).mean():.4f} | 둘 다 틀림 {((p1 != y) & (p2 != y)).mean():.4f}")
out = dict(mode=MODE, w=list(W), names=list(names), pick=pick, v17=a.v17, h9=a.h9, h11=a.h11, standin=a.standin, xslot=XSLOT, base={k: round(v, 6) for k, v in base.items()},
           T={n: TT[n] for n in names}, v17_md5=hashlib.md5((ROOT / a.v17.split(":")[0]).read_bytes()).hexdigest(), cfgs={})
TAGS = ({"r_h9_h14_h17": ("H9", "H11", "V17"), "r_h9_h14": ("H9", "H11"), "r_h9_h17": ("H9", "V17"), "r_h14_h17": ("H11", "V17"),
         "r_h9": ("H9",), "r_h14": ("H11",), "r_h17": ("V17",)} if MODE == "add" else {"r_h9_h17": ("H9", "V17"), "r_h9": ("H9",), "r_h17": ("V17",)})
MAIN = "r_h9_h14_h17" if MODE == "add" else "r_h9_h17"
for tag, use in TAGS.items():
    w = [W[j] if n in use else 0.0 for j, n in enumerate(names)]
    s = sum(w)
    w = [x / s for x in w]
    nz = [(wi, E.lsm(RAW[n], TT[n])) for wi, n in zip(w, names) if wi]
    Lx = dict(L, lora=nz[0][1] if len(nz) == 1 and nz[0][0] == 1 else E.lsm(sum(wi * Li for wi, Li in nz)))
    r = B.run(Lx, E.FIXED)
    TN, G2, st, nx = X.fit(r["gate_lp"])
    sk = E.sinkhorn_balance(G2, **E.SK).argmax(1)
    stt, _ = X.struct(r["gate_lp"], X.cl18, np.arange(B.n))
    _, Tf = X.h.nested_T(X.h.zvals(stt, X.xs), B.fold, B.y)
    fix, broke = int(((r0["sk"] != y) & (sk == y)).sum()), int(((r0["sk"] == y) & (sk != y)).sum())
    exp = dict(blend=round(E.wba(y, r["blend"]), 6), gate=round(E.wba(y, r["gate"]), 6), sk_nox=round(E.wba(y, r["sk"]), 6),
               gate_x=round(E.wba(y, G2.argmax(1)), 6), sk=round(E.wba(y, sk), 6))
    mix = {"4B": 0.0, "H3m": 0.0, "H9": 0.0, "H14": 0.0, "H17": 0.0}
    mix.update({KEYS[n]: wi for n, wi in zip(names, w)})
    out["cfgs"][tag] = dict(readers=list(use), T_full={k: float(v) for k, v in Tf.items()}, T_nested={k: [float(v) for v in t] for k, t in TN.items()},
                            mix=mix, expect=exp, fix=fix, broke=broke, x_used=int(st["used"]), x_all=int(st["x"]))
    print(f"({tag}) " + " / ".join(f"{n} {x:.3f}" for n, x in zip(names, w)) + " + clean3 X: "
          f"블렌드 {exp['blend']:.6f} / 게이트 뒤 {exp['gate']:.6f} / X 뒤 {exp['gate_x']:.6f} / SK {exp['sk']:.6f} (X 없이 {exp['sk_nox']:.6f}) | "
          f"Δ SK(대 V11) {exp['sk'] - base['sk']:+.4f} | 고침 {fix} / 망침 {broke} | X {st['used']} / {st['x']} | 전체 OOF T {out['cfgs'][tag]['T_full']}")
    if tag == MAIN and pick.get("e1_sk_of_pick") is not None:
        assert abs(round(exp["sk"], 4) - pick["e1_sk_of_pick"]) < 1e-9, f"E1 로그의 고른 가중 줄 SK {pick['e1_sk_of_pick']}과 다릅니다: {exp['sk']}"
        print(f"  E1 로그의 고른 가중 줄 SK {pick['e1_sk_of_pick']} = 이 계산")
dst = HERE / ("k_config_standin.json" if a.standin else "k_config.json")
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("저장:", dst.relative_to(ROOT), "| mode", MODE, "| 가중", wkey(W, names))
print("### SELECT_K 끝")
