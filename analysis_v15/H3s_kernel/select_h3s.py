"""v15-H3s: 두 제출 커널에 상수로 넣을 값(X 슬롯 전체 OOF T_p, 서버 OOF 기대값)을 냅니다 (design.md 3장).

- (a) 교체: lora 자리 ← H3m seed 42 fold 평균 OOF(out/v15/H3/oof.npz = 데이터셋의 ntl_lora_v15h3m_s42_oof.npz) + clean3 X 슬롯
      (R12 s_avg3 짝 점수 표, 없는 짝 규칙 avail). T_p = 그 바탕의 게이트 뒤 값으로 h22lib.nested_T의 전체 OOF 값(B3k select_w.py와 같은 식).
- (b) 더하기: H3m seed 42를 넷째 분기로, 몫 w = H3m 서버 add.log의 nested 몫(0.3, 다섯 fold 모두 0.3), lora 0.6 → 0.3.
- 블렌드·게이트·X 슬롯·Sinkhorn을 새로 쓰지 않습니다. 모두 tools/eval/ntl_eval.py 클래스 호출입니다.

사용: .venv/bin/python -I -W ignore analysis_v15/H3s_kernel/select_h3s.py > analysis_v15/H3s_kernel/logs/select_h3s.log
  -> analysis_v15/H3s_kernel/h3s_config.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

CAND = "H3m_s42=out/v15/H3/oof.npz:oof"
XSLOT = "clean3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet"
W_ADD = 0.3  # analysis_v15/H3m_server/add.log "[nested: fold 밖 SK로 몫을 고름 (0 포함)] … 고른 몫 [0.3, 0.3, 0.3, 0.3, 0.3]"

addlog = (ROOT / "analysis_v15/H3m_server/add.log").read_text(encoding="utf-8")
assert "고른 몫 [0.3, 0.3, 0.3, 0.3, 0.3]" in addlog, "add.log의 nested 몫이 0.3이 아닙니다."

B = E.Base()
y = B.y
T = {k: B.best_t(v) for k, v in B.raw.items()}
L = {k: E.lsm(v, T[k]) for k, v in B.raw.items()}
r0 = B.run(L, E.FIXED)
base = dict(blend=E.wba(y, r0["blend"]), gate=E.wba(y, r0["gate"]), sk=E.wba(y, r0["sk"]))
assert all(abs(base[k] - E.REF[k]) <= 0.0005 for k in base), base
name, cand, have, cfolds, src = E.load_cand(CAND, B)
assert have.all()
tc = B.best_t(cand)
Lc = E.lsm(cand, tc)
print(f"기준 v15 OOF: 블렌드 {base['blend']:.6f} / 게이트 뒤 {base['gate']:.6f} / SK {base['sk']:.6f} | H3m s42 온도 {tc} | "
      f"후보 md5 {hashlib.md5((ROOT / 'out/v15/H3/oof.npz').read_bytes()).hexdigest()}")


def fix_break(sk):
    return int(((r0["sk"] != y) & (sk == y)).sum()), int(((r0["sk"] == y) & (sk != y)).sum())


# ---- (a) 교체 + clean3 X
ra = B.run(dict(L, lora=Lc), E.FIXED)
X = E.XSlot(B, XSLOT, "avail")
TN, G2, st, nx = X.fit(ra["gate_lp"])
ska = E.sinkhorn_balance(G2, **E.SK).argmax(1)
stt, _ = X.struct(ra["gate_lp"], X.cl18, np.arange(B.n))
_, Tf = X.h.nested_T(X.h.zvals(stt, X.xs), B.fold, B.y)
sk_a_nox = E.sinkhorn_balance(ra["gate_lp"], **E.SK).argmax(1)
fa = fix_break(ska)
A = dict(T_full={k: float(v) for k, v in Tf.items()}, T_nested={k: [float(v) for v in t] for k, t in TN.items()},
         expect=dict(blend=round(E.wba(y, ra["blend"]), 6), gate=round(E.wba(y, ra["gate"]), 6), gate_x=round(E.wba(y, G2.argmax(1)), 6),
                     sk=round(E.wba(y, ska), 6), sk_nox=round(E.wba(y, sk_a_nox), 6), fix=fa[0], broke=fa[1],
                     x_used=int(st["used"]), x_all=int(st["x"]), need=int(st["need"]), got=int(st["got"])))
print(f"(a) 교체 + clean3 X: 블렌드 {A['expect']['blend']:.6f} / 게이트 뒤 {A['expect']['gate']:.6f} / X 뒤 {A['expect']['gate_x']:.6f} / "
      f"SK {A['expect']['sk']:.6f} (X 없이 SK {A['expect']['sk_nox']:.6f}) | Δ SK {A['expect']['sk'] - base['sk']:+.4f} | 고침 {fa[0]} / 망침 {fa[1]} | "
      f"X {st['used']} / {st['x']} | 전체 OOF T {A['T_full']} | nested T {A['T_nested']}")

# ---- (b) 더하기 w 0.3
wt = dict(E.FIXED)
wt["lora"] = round(wt["lora"] - W_ADD, 4)
wt["cand"] = W_ADD
rb = B.run(dict(L, cand=Lc), wt)
fb = fix_break(rb["sk"])
Bx = dict(w=W_ADD, weights=wt, expect=dict(blend=round(E.wba(y, rb["blend"]), 6), gate=round(E.wba(y, rb["gate"]), 6), sk=round(E.wba(y, rb["sk"]), 6),
                                          fix=fb[0], broke=fb[1]))
print(f"(b) 더하기 w {W_ADD} {wt}: 블렌드 {Bx['expect']['blend']:.6f} / 게이트 뒤 {Bx['expect']['gate']:.6f} / SK {Bx['expect']['sk']:.6f} | "
      f"Δ SK {Bx['expect']['sk'] - base['sk']:+.4f} | 고침 {fb[0]} / 망침 {fb[1]} (add.log w 0.3 줄: SK 0.6487)")
assert abs(round(Bx["expect"]["sk"], 4) - 0.6487) < 1e-9, "add.log w 0.3 SK와 다릅니다."

cfg = dict(cand=CAND, xslot=XSLOT, T_branch=dict(T, h3m=tc), base={k: round(v, 6) for k, v in base.items()}, a=A, b=Bx)
(HERE / "h3s_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("저장:", (HERE / "h3s_config.json").relative_to(ROOT))
print("### SELECT_H3S 끝")
