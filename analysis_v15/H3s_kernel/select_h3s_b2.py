"""v15-H3s (b′): 판독기 앙상블 커널의 상수(X 슬롯 전체 OOF T_p, 서버 OOF 기대값)를 냅니다 (design.md 8장).

구성은 v15-E1의 `ntl_eval.py --readers 4B=analysis_v10/oof_v10.npz:lora_logits,8B=... --readers-gate mix --xslot c3=...`과 같은 식입니다
(tools/eval/ntl_eval.py config(): Lx["lora"] = lsm(Σ w_i · L_i), L_i = 판독기마다 OOF NLL 최소 온도의 log 확률, 기준 4B는 기준 계산 그대로, 게이트 입력도 섞은 값).
  ii (기본): 4B 0.2 / H3m 두 시드 로짓 평균(out/v15/H3/s1042/oof_mean2.npz) 0.8 + clean3 X  → E1 (iv-ii) OOF 전체 최고 가중 줄 SK 0.6591
  i  (대체): 4B 0.2 / H3m seed 42(out/v15/H3/oof.npz) 0.8 + clean3 X                         → E1 (iv-i) OOF 전체 최고 가중 줄 SK 0.6576
가중 0.2/0.8은 S1 확인(msg_b062e82be312). 블렌드·게이트·X 슬롯·Sinkhorn을 새로 쓰지 않습니다(ntl_eval 클래스 호출).

사용: .venv/bin/python -I -W ignore analysis_v15/H3s_kernel/select_h3s_b2.py > analysis_v15/H3s_kernel/logs/select_h3s_b2.log
  -> analysis_v15/H3s_kernel/h3s_b2_config.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

XSLOT = "c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet"
W8 = 0.8
CFGS = {"ii": dict(reader="H3m2=out/v15/H3/s1042/oof_mean2.npz:oof", e1_sk=0.6591, e1_log="e1_iv_ii.log"),
        "i": dict(reader="H3m=out/v15/H3/oof.npz:oof", e1_sk=0.6576, e1_log="e1_iv_i.log")}

B = E.Base()
y = B.y
T = {k: B.best_t(v) for k, v in B.raw.items()}
L = {k: E.lsm(v, T[k]) for k, v in B.raw.items()}
r0 = B.run(L, E.FIXED)
base = dict(blend=E.wba(y, r0["blend"]), gate=E.wba(y, r0["gate"]), sk=E.wba(y, r0["sk"]))
assert all(abs(base[k] - E.REF[k]) <= 0.0005 for k in base), base
X = E.XSlot(B, XSLOT, "avail")
out = dict(w8=W8, xslot=XSLOT, base={k: round(v, 6) for k, v in base.items()}, T_4B=T["lora"], cfgs={})
for tag, c in CFGS.items():
    log = (ROOT / "analysis_v15/E1_reader_ensemble/logs" / c["e1_log"]).read_text(encoding="utf-8")
    assert "4B 0.20 / " in log and f"SK {c['e1_sk']:.4f}" in log, f"{c['e1_log']}의 OOF 전체 최고 줄이 0.2/0.8, SK {c['e1_sk']}가 아닙니다."
    name, raw, have, _, src = E.load_cand(c["reader"], B)
    assert have.all()
    t8 = B.best_t(raw)
    Lx = dict(L, lora=E.lsm((1 - W8) * L["lora"] + W8 * E.lsm(raw, t8)))
    r = B.run(Lx, E.FIXED)
    TN, G2, st, nx = X.fit(r["gate_lp"])
    sk = E.sinkhorn_balance(G2, **E.SK).argmax(1)
    stt, _ = X.struct(r["gate_lp"], X.cl18, np.arange(B.n))
    _, Tf = X.h.nested_T(X.h.zvals(stt, X.xs), B.fold, B.y)
    fix, broke = int(((r0["sk"] != y) & (sk == y)).sum()), int(((r0["sk"] == y) & (sk != y)).sum())
    exp = dict(blend=round(E.wba(y, r["blend"]), 6), gate=round(E.wba(y, r["gate"]), 6), sk_nox=round(E.wba(y, r["sk"]), 6),
               gate_x=round(E.wba(y, G2.argmax(1)), 6), sk=round(E.wba(y, sk), 6))
    out["cfgs"][tag] = dict(reader=c["reader"], T_8B=t8, T_full={k: float(v) for k, v in Tf.items()}, T_nested={k: [float(v) for v in t] for k, t in TN.items()},
                            expect=exp, fix=fix, broke=broke, x_used=int(st["used"]), x_all=int(st["x"]))
    print(f"({tag}) 4B {1 - W8:.1f} / {name} {W8} (온도 {t8}) + clean3 X: 블렌드 {exp['blend']:.6f} / 게이트 뒤 {exp['gate']:.6f} / X 뒤 {exp['gate_x']:.6f} / "
          f"SK {exp['sk']:.6f} (X 없이 {exp['sk_nox']:.6f}) | Δ SK {exp['sk'] - base['sk']:+.4f} | 고침 {fix} / 망침 {broke} | X {st['used']} / {st['x']} | "
          f"전체 OOF T {out['cfgs'][tag]['T_full']} | E1 로그 SK {c['e1_sk']}")
    assert abs(round(exp["sk"], 4) - c["e1_sk"]) < 1e-9, f"E1 값 {c['e1_sk']}과 다릅니다."
(HERE / "h3s_b2_config.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("저장:", (HERE / "h3s_b2_config.json").relative_to(ROOT))
print("### SELECT_H3S_B2 끝")
