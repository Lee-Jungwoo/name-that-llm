"""v15-B3k: 커널에 상수로 넣을 값(8B 몫 w, 전체 OOF T_p, 서버 OOF 기대값)을 정합니다 (design.md 4장).

- w: logs/w_grid.log(`tools/eval/ntl_eval.py ... --w 0.1,...,0.6 --xslot ...`의 출력)의 몫별 "게이트 + Sinkhorn(SK)"가 가장 높은 값. 같으면 작은 w.
- 그 w의 구성을 tools/eval/ntl_eval.py의 클래스(Base, XSlot)로 다시 만들어 로그의 SK와 같은지 확인하고,
  전체 OOF T_p(h22lib.nested_T의 둘째 반환값, 없는 짝 규칙 avail)와 단계별 OOF BA(블렌드, 게이트 뒤, X 슬롯 뒤, SK)를 적습니다.
- 블렌드·게이트·X 슬롯·Sinkhorn을 새로 쓰지 않습니다. 모두 ntl_eval / h22lib 함수 호출입니다.

사용: .venv/bin/python -I -W ignore analysis_v15/B3k_kernel/select_w.py [--cand 이름=npz:키] [--tag savg]
  -> analysis_v15/B3k_kernel/b3k_config.json
"""
import argparse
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
ap.add_argument("--log", default=str(HERE / "logs/w_grid.log"))
ap.add_argument("--cand", default="8Bavg=out/v15/R3/ntl_lora_v15r3_savg_oof.npz:oof")
ap.add_argument("--xslot", default="H22avg=out/v14/H22/s_avg/xenc_scores_avg.parquet")
ap.add_argument("--out", default=str(HERE / "b3k_config.json"))
a = ap.parse_args()

# ---- 1. 로그에서 몫별 SK
txt = Path(a.log).read_text(encoding="utf-8")
sk_by_w = {}
for m in re.finditer(r"\[추가 \S+ w ([0-9.]+) \(lora.*?\n(?:.*\n)*?\s+게이트 \+ Sinkhorn\(SK\) ([0-9.]+) \(기준 ([0-9.]+)\) Δ ([+-][0-9.]+)", txt):
    sk_by_w[float(m[1])] = (float(m[2]), float(m[4]))
assert sk_by_w, "로그에서 몫별 SK를 찾지 못했습니다."
print("몫별 SK (로그, 소수 4자리):", {w: v[0] for w, v in sk_by_w.items()})

# ---- 2. 같은 구성을 ntl_eval 클래스로 다시 계산 (소수 4자리 동률을 가리려고 정확한 값도 봄)
B = E.Base()
y = B.y
T = {k: B.best_t(v) for k, v in B.raw.items()}
L = {k: E.lsm(v, T[k]) for k, v in B.raw.items()}
r0 = B.run(L, E.FIXED)
name, cand, have, cfolds, src = E.load_cand(a.cand, B)
assert have.all()
tc = B.best_t(cand)
Lc = E.lsm(cand, tc)
X = E.XSlot(B, a.xslot, "avail")
rows = {}
for w in sorted(sk_by_w):
    wt = dict(E.FIXED)
    wt["lora"] = round(wt["lora"] - w, 4)
    wt["cand"] = w
    r = B.run(dict(L, cand=Lc), wt)
    TN, G2, st, nx = X.fit(r["gate_lp"])
    sk = E.sinkhorn_balance(G2, **E.SK).argmax(1)
    stt, _ = X.struct(r["gate_lp"], X.cl18, np.arange(B.n))
    _, Tf = X.h.nested_T(X.h.zvals(stt, X.xs), B.fold, B.y)
    rows[w] = dict(blend=E.wba(y, r["blend"]), gate=E.wba(y, r["gate"]), gate_x=E.wba(y, G2.argmax(1)), sk=E.wba(y, sk),
                   T_nested={k: [float(v) for v in t] for k, t in TN.items()}, T_full={k: float(v) for k, v in Tf.items()},
                   x_used=int(st["used"]), x_all=int(st["x"]), need=int(st["need"]), got=int(st["got"]), nx={k: int(v) for k, v in nx.items()},
                   fix=int(((r0["sk"] != y) & (sk == y)).sum()), broke=int(((r0["sk"] == y) & (sk != y)).sum()))
    ok = abs(round(rows[w]["sk"], 4) - sk_by_w[w][0]) < 1e-9
    print(f"  w {w}: 블렌드 {rows[w]['blend']:.4f} 게이트 뒤 {rows[w]['gate']:.4f} X 슬롯 뒤 {rows[w]['gate_x']:.4f} SK {rows[w]['sk']:.6f} "
          f"(로그 {sk_by_w[w][0]:.4f} {'같음' if ok else '다름'}) | 고침 {rows[w]['fix']} / 망침 {rows[w]['broke']} | 전체 OOF T {rows[w]['T_full']}")
    assert ok, "다시 계산한 SK가 로그와 다릅니다."

best = max(sorted(rows), key=lambda w: (round(rows[w]["sk"], 6), -w))
print(f"고른 몫 w = {best} (전체 OOF SK {rows[best]['sk']:.4f}, 기준 {E.wba(y, r0['sk']):.4f}, Δ {rows[best]['sk'] - E.wba(y, r0['sk']):+.4f}; "
      f"OOF로 고른 값이라 낙관적. 판정 값은 nested +0.0100)")
cfg = dict(w=best, cand=a.cand, xslot=a.xslot, T_branch=dict(T, b8=tc), T_full=rows[best]["T_full"], T_nested=rows[best]["T_nested"],
           expect=dict(blend=round(rows[best]["blend"], 6), gate=round(rows[best]["gate"], 6), gate_x=round(rows[best]["gate_x"], 6),
                       sk=round(rows[best]["sk"], 6), fix=rows[best]["fix"], broke=rows[best]["broke"],
                       x_used=rows[best]["x_used"], x_all=rows[best]["x_all"], need=rows[best]["need"], got=rows[best]["got"]),
           base=dict(blend=round(E.wba(y, r0["blend"]), 6), gate=round(E.wba(y, r0["gate"]), 6), sk=round(E.wba(y, r0["sk"]), 6)),
           sk_by_w={str(w): round(rows[w]["sk"], 6) for w in rows}, T_full_by_w={str(w): rows[w]["T_full"] for w in rows})
Path(a.out).write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("저장:", Path(a.out).relative_to(ROOT))
print(json.dumps(cfg, ensure_ascii=False))
print("### SELECT_W 끝")
