"""실험 12-H3 추가 보고 (design.md 9장): docs/08 어려운 쌍 8개의 BASE(v11) → META 변화. 참고용, 6장 판정에 쓰지 않음.

H4, OOF 2,699행, 게이트 뒤 점수. BASE = v11 블렌드(lora 0.6 / deb 0.2 / ng 0.2) → 게이트,
META = 0.8 · 블렌드 + 0.2 · M_H4 → 게이트 (M_H4는 h3_eval.py가 저장한 out/v12/H3/meta_oof.npz).
블렌드·게이트는 h1lib.py(import만, h3_eval.py와 같은 계산). 쌍 목록 PAIRS와 지표 pair_stats는
analysis_v12/pair_table/pair_v10_v11.py(feadfb8)에서 옮겨 썼습니다(그 파일은 import하면 맨 위에서 실행되므로 import하지 않음).
재현 점검: BASE 줄이 analysis_v12/pair_table/logs/pair_v10_v11.log의 "v11 게이트 뒤" 값과 같은지 (어긋나면 기록만).

사용: .venv/bin/python -I -W ignore analysis_v12/H3_gbdt_meta/pair_h3.py [--meta-npz out/v12/H3/meta_oof.npz]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_blend_w"))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, load_base, load_deb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--meta-npz", default=str(ROOT / "out/v12/H3/meta_oof.npz"))
ap.add_argument("--allow-quick", action="store_true", help="점검용: QUICK 출력도 받음")
args = ap.parse_args()
DONE = "### H3 쌍 표 끝"
W_MIX = 0.2
L2I = {l: i for i, l in enumerate(LABELS)}
# pair_v10_v11.py에서 옮김
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]
TARGET = [("claude-fable-5", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3")]

D = load_base()
y = D["y"]
bh = Blend(D["ng"], D["lora"], load_deb(DEB_PATHS["H4"], D), y, D["folds"])
mz = np.load(args.meta_npz, allow_pickle=True)
assert (mz["ids"] == D["ids"]).all() and (mz["y"] == y).all() and (args.allow_quick or not bool(mz["quick"])), "meta_oof.npz가 본 실행 출력이 아닙니다."
LP = {"BASE": bh.gate(bh.blend(W_BASE)), "META": bh.gate((1 - W_MIX) * bh.blend(W_BASE) + W_MIX * mz["M_H4"])}
P = {k: v.argmax(1) for k, v in LP.items()}


def pair_stats(k, a, b):
    """pair_v10_v11.py pair_stats와 같음: (상호 오답, A→B, B→A, recall A, recall B, 쌍 AUC)."""
    p, lp = P[k], LP[k]
    ia, ib = L2I[a], L2I[b]
    ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
    ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
    m = np.isin(y, [ia, ib])
    auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
    return ab + ba_, ab, ba_, ra, rb, auc


print(f"== H4 게이트 뒤 OOF ({len(y)}행): BASE(v11) → META (meta: {args.meta_npz}, T_meta {float(mz['T_meta_H4'])}, "
      f"n_k {mz['n_k_H4'].tolist()})")
print(f"전체 BA: BASE {bas(y, P['BASE']):.4f} | META {bas(y, P['META']):.4f}")
print("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
print("|---|---|---|---|---|---|")
S = {}
for a, b in PAIRS:
    s0, s1 = S[(a, b, "BASE")], S[(a, b, "META")] = pair_stats("BASE", a, b), pair_stats("META", a, b)
    print(f"| {a} · {b} | {s0[0]} → {s1[0]} ({s1[0] - s0[0]:+d}) | {s0[1]}/{s0[2]} → {s1[1]}/{s1[2]} | {s0[3]:.3f} → {s1[3]:.3f} | "
          f"{s0[4]:.3f} → {s1[4]:.3f} | {s0[5]:.3f} → {s1[5]:.3f} ({s1[5] - s0[5]:+.3f}) |")
tot0 = sum(S[(a, b, "BASE")][0] for a, b in PAIRS)
tot1 = sum(S[(a, b, "META")][0] for a, b in PAIRS)
w0, w1 = int((P["BASE"] != y).sum()), int((P["META"] != y).sum())
print(f"쌍 8개 상호 오답 합 {tot0} → {tot1} ({tot1 - tot0:+d}) | 전체 오답 {w0} → {w1} ({w1 - w0:+d})")
print("목표 쌍 (S1): 전체 오답 " + f"{w0} → {w1} ({w1 - w0:+d}), 전체 BA {bas(y, P['BASE']):.4f} → {bas(y, P['META']):.4f}; "
      + "; ".join(f"{a} · {b} 상호 오답 {S[(a, b, 'BASE')][0]} → {S[(a, b, 'META')][0]}, 쌍 AUC {S[(a, b, 'BASE')][5]:.3f} → "
                  f"{S[(a, b, 'META')][5]:.3f}" for a, b in TARGET))

# 재현 점검: BASE 줄 vs pair_v10_v11.log "v11 게이트 뒤" (오른쪽 값)
ref_log = ROOT / "analysis_v12/pair_table/logs/pair_v10_v11.log"
txt = ref_log.read_text(encoding="utf-8")
sec = txt.split("== v10 게이트 뒤 → v11 게이트 뒤")[1].split("== v10 test 경로")[0]
mism = []
for a, b in PAIRS:
    line = next(l for l in sec.splitlines() if l.startswith(f"| {a} · {b} |"))
    c = [x.strip() for x in line.strip("|").split("|")]
    ref = (int(c[1].split("→")[1].split("(")[0]), *map(int, c[2].split("→")[1].split("/")),
           float(c[3].split("→")[1]), float(c[4].split("→")[1]), float(c[5].split("→")[1].split("(")[0]))
    s = S[(a, b, "BASE")]
    mine = (s[0], s[1], s[2], round(s[3], 3), round(s[4], 3), round(s[5], 3))
    if mine != ref:
        mism.append((f"{a} · {b}", mine, ref))
mt = re.search(r"쌍 8개 상호 오답 합 \d+ → (\d+) \| 전체 오답 \d+ → (\d+)", sec)
ref_tot = (int(mt.group(1)), int(mt.group(2)))
ok = not mism and ref_tot == (tot0, w0)
print(f"\n재현 점검: BASE 줄 vs {ref_log.relative_to(ROOT)} 'v11 게이트 뒤' (쌍 8개 × 6개 값, 소수 셋째 자리) + 합 {ref_tot} vs "
      f"({tot0}, {w0}) -> {'같음' if ok else '다름 (기록만)'}" + (f" | 다른 줄 {mism}" if mism else ""))
print(DONE)
