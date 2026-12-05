"""재는 일 v15-R15: analysis_v15/H3n_kernel/make_proxy_saved.py 사본(산출 경로만 out/v15/R15/proxy_ds). 아래는 원문 설명.

v15-H3k: 대리 행(H41 2,700행 + R7 새 3,595행 = 표본 B 6,295행)의 v15 분기 저장 로짓을 한 파일로 모읍니다 (design.md 2장, 6장).

모두 우리 커널(R7·B3k·H41) 출력입니다. 남이 학습한 가중치·로짓은 없습니다. 새로 계산하는 값은 없고 옮겨 담기만 합니다.
  ids, y, part(0 = H41, 1 = 새 행), tier(H41 행은 0)  : R7 r7_proxy.npz의 B 순서
  ng, deb, lora4_folds(5, n, 18)                      : H41 행 = R7 r7_h41_saved.npz, 새 행 = R7 r7_new_logits.npz
  G3 (v15 경로 게이트 뒤 log 확률)                     : R7 r7_proxy.npz B_G3 (배선 확인용)
  clusters_B, pred_v15_B                              : R7 r7_proxy.npz (표본 B 전체일 때)
  clusters_H41, pred_v15_H41                          : B3k b3k_proxy.npz (H41 2,700행만일 때)
  lora4_oof, oof_ids                                  : v15 커널의 4B LoRA OOF 로짓 (v15 경로의 온도·게이트 특화 분류기 입력)
사용: .venv/bin/python -I analysis_v15/R15_h3m_proxy/make_proxy_saved.py > analysis_v15/R15_h3m_proxy/logs/make_proxy_saved.log
  -> out/v15/R15/proxy_ds/h3k_proxy_saved.npz
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v15/R15/proxy_ds"
OUT.mkdir(parents=True, exist_ok=True)
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
P = dict(r7=ROOT / "out/v15/R7/kernel_out/r7_proxy.npz", new=ROOT / "out/v15/R7/kernel_out/r7_new_logits.npz",
         h41=ROOT / "out/v15/R7/proxy/r7_h41_saved.npz", b3k=ROOT / "out/v15/B3k/kernel_out/b3k_proxy.npz",
         oof=ROOT / "out/v15/R7/kernel_out/ntl_lora_v9_oof.npz", oof_h41=ROOT / "out/v14/H41/kernel_out/ntl_lora_v9_oof.npz",
         rep=ROOT / "out/v15/R7/kernel_out/r7_report.json")
for k, p in P.items():
    print(f"입력 {k}: {p.relative_to(ROOT)} md5 {md5(p)}")
rep = json.load(open(P["rep"], encoding="utf-8"))
rc = rep["recheck"]
mx = max(v["maxdiff"] for v in rc.values())
print(f"R7 커널: ok {rep['ok']}, 알림 {rep['notes']}, 저장 로짓 다시 계산 최대 차이 {mx:.2e} ({len(rc)}개 분기), H41 게이트 재현 {rep['h41_gate']}")
assert rep["ok"] is True and not rep["notes"] and mx <= 1e-3 and rep["h41_gate"]["G3_maxdiff"] <= 1e-3, "R7 출력이 유효하지 않습니다 (design.md 6장: H41 2,700행으로 물러남)."
z, n, s, b = np.load(P["r7"]), np.load(P["new"]), np.load(P["h41"]), np.load(P["b3k"])
o, o2 = np.load(P["oof"]), np.load(P["oof_h41"])
LABELS = [str(v) for v in z["labels"]]
assert LABELS == [str(v) for v in s["labels"]] == [str(v) for v in n["labels"]] == [str(v) for v in b["labels"]]
nh = len(s["ids"])
assert (z["B_ids"][:nh] == s["ids"]).all() and (z["B_ids"][nh:] == n["ids"]).all() and (z["B_part"] == np.r_[np.zeros(nh, int), np.ones(len(n["ids"]), int)]).all()
assert (z["B_y"] == np.r_[s["y"], n["y"]]).all() and (b["ids"] == s["ids"]).all() and (b["y"] == s["y"]).all()
assert np.abs(z["B_G3"][:nh] - b["G3"]).max() == 0 and np.abs(s["G3"] - b["G3"]).max() == 0
assert np.array_equal(o["oof"], o2["oof"]) and (o["ids"] == o2["ids"]).all(), "R7 커널과 H41 커널의 4B OOF가 다릅니다."
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
assert (o["ids"] == train.id.astype(str).values).all() and (o["y"] == train.model.map({l: i for i, l in enumerate(LABELS)}).values).all()
h41 = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
new = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
L2I = {l: i for i, l in enumerate(LABELS)}
assert (h41.id.astype(str).values == s["ids"]).all() and (h41.model.map(L2I).values == s["y"]).all()
assert (new.id.astype(str).values == n["ids"]).all() and (new.model.map(L2I).values == n["y"]).all() and (new.tier.values == n["tier"]).all()
assert len(set(z["B_ids"])) == len(z["B_ids"])
cat = lambda k: np.concatenate([s[k], n[k]], axis=1 if k == "lora_folds" else 0).astype(np.float32)
out = dict(ids=z["B_ids"], y=z["B_y"], part=z["B_part"], tier=np.r_[np.zeros(nh, int), n["tier"]], labels=np.array(LABELS),
           ng=cat("ng"), deb=cat("deb"), lora4_folds=cat("lora_folds"), G3=z["B_G3"],
           clusters_B=z["B_clusters"], pred_v15_B=z["B_pred_v15"], clusters_H41=b["clusters"], pred_v15_H41=b["pred_v15"],
           lora4_oof=o["oof"].astype(np.float32), oof_ids=o["ids"])
assert out["lora4_folds"].shape == (5, len(out["ids"]), 18) and all(np.isfinite(out[k]).all() for k in ("ng", "deb", "lora4_folds", "G3", "lora4_oof"))
np.savez(OUT / "h3k_proxy_saved.npz", **out)
ba = lambda p, y: float(np.mean([(p[y == c] == c).mean() for c in range(18)]))
print(f"저장: {(OUT / 'h3k_proxy_saved.npz').relative_to(ROOT)} md5 {md5(OUT / 'h3k_proxy_saved.npz')} | " + ", ".join(f"{k} {v.shape}" for k, v in out.items()))
print(f"표본 B {len(out['ids']):,}행 (H41 {nh:,} + 새 행 {len(n['ids']):,}; 단 {np.bincount(out['tier']).tolist()}) | B1(H41 + 단 1) {int(((out['part'] == 0) | (out['tier'] == 1)).sum()):,}행 | "
      f"v15 경로 BA: B {ba(out['pred_v15_B'], out['y']):.4f}, H41 {ba(out['pred_v15_H41'], s['y']):.4f} | 4B fold 평균 단독 BA(B) {ba(out['lora4_folds'].mean(0).argmax(1), out['y']):.4f}")
print("make_proxy_saved 끝")
