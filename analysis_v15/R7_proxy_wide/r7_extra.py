"""재는 일 v15-R7 덧붙여 보는 값 (설계에 없던 표, 보고만 함. 미리 적은 해석에는 쓰지 않음).

(가) 새 행만의 ① 값과 (나) 안의 새 행 부분 값이 다르게 나온 까닭을 보려고 평가 뒤에 더했습니다.
1. 후처리 전 단계(블렌드 → 게이트의 argmax, 중심화·Sinkhorn 전): 8B 더하기(G4) − v15(G3). 표본 구성에 기대지 않는 값.
2. ① (8B 더하기만 − v15)을 새 행의 출처·단별로 나눈 고침·망침.
bootstrap은 tools/eval/proxy_boot.py의 paired_group_boot만 씁니다.

사용: .venv/bin/python -I analysis_v15/R7_proxy_wide/r7_extra.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
from proxy_boot import paired_group_boot  # noqa: E402

K = 18
KO = ROOT / "out/v15/R7/kernel_out"
z = np.load(KO / "r7_proxy.npz")
rep = json.load(open(KO / "r7_report.json", encoding="utf-8"))
new = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_proxy.parquet")
ov = pd.read_parquet(ROOT / "out/v15/R7/proxy/r7_h41_overlap.parquet")
key = pd.concat([pd.Series(ov.prompt_key.values, index=ov.id.astype(str).values), pd.Series(new.prompt_key.values, index=new.id.astype(str).values)])
new = new.set_index(new.id.astype(str))


def row(name, r):
    return (f"| {name} | {r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p_pos']:.3f} | {r['fix']} / {r['broke']} | {r['diff'] / r['n']:.4f} | "
            f"{r['ba_a']:.4f} → {r['ba_b']:.4f} | {r['n']:,} / {r['n_groups']:,} |")


HEAD = "| 표본 | ΔBA | 95% 구간 | P(Δ > 0) | 고침 / 망침 | f | 대리 BA | 행 / 프롬프트 |\n|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|"
print("== 1. 후처리 전 단계 (게이트 뒤 argmax, 중심화·Sinkhorn 전): 8B 더하기(G4) − v15(G3)\n" + HEAD)
out = {}
for nm, parts in (("A", [("(가) 새 행 3,595", None)]), ("B", [("(나) 합친 6,295", None), ("(나) 중 H41 2,700행", 0), ("(나) 중 새 행", 1)])):
    ids, y, part = z[f"{nm}_ids"].astype(str), z[f"{nm}_y"], z[f"{nm}_part"]
    p3, p4 = z[f"{nm}_G3"].argmax(1), z[f"{nm}_G4"].argmax(1)
    g = key.loc[ids].values
    # 커널이 적은 게이트 단계 BA와 같은 값인지
    assert abs(float(np.mean([(p3[y == k] == k).mean() for k in range(K)])) - rep["sets"][nm]["ba_gate"]["v15"]) < 1e-9
    assert abs(float(np.mean([(p4[y == k] == k).mean() for k in range(K)])) - rep["sets"][nm]["ba_gate"]["b3_noX"]) < 1e-9
    for name, pv in parts:
        m = np.ones(len(y), bool) if pv is None else part == pv
        r = paired_group_boot(y[m], p3[m], p4[m], g[m], K)
        r.pop("deltas")
        out[name] = r
        print(row(name, r))
# (가)의 게이트 단계 값과 (나) 새 행 부분의 값이 같은 행·같은 로짓이라 같아야 함
assert out["(가) 새 행 3,595"]["fix"] == out["(나) 중 새 행"]["fix"] and out["(가) 새 행 3,595"]["broke"] == out["(나) 중 새 행"]["broke"]

print("\n== 2. ① 8B 더하기만 − v15 (전체 경로), 새 행을 단·출처로 나눔: 고침 / 망침 (행 수가 적어 구간은 넓음)")
for nm, title in (("A", "(가) 새 행만으로 계산한 경로"), ("B", "(나) 합친 표본으로 계산한 경로의 새 행 부분")):
    ids, y, part = z[f"{nm}_ids"].astype(str), z[f"{nm}_y"], z[f"{nm}_part"]
    m = part == 1
    ids, y = ids[m], y[m]
    pa, pb = z[f"{nm}_pred_v15"][m], z[f"{nm}_pred_b3_noX"][m]
    df = pd.DataFrame(dict(tier=new.loc[ids].tier.values, src=new.loc[ids].source.str.split("|").str[1].values,
                           fix=(pa != y) & (pb == y), broke=(pa == y) & (pb != y), ok_a=pa == y, ok_b=pb == y))
    print(f"\n{title}\n| 나눔 | 행 | 정확도 v15 → 8B만 | 고침 / 망침 | 순 |\n|---|:-:|:-:|:-:|:-:|")
    for t, d in df.groupby("tier"):
        print(f"| 단 {t} | {len(d):,} | {d.ok_a.mean():.3f} → {d.ok_b.mean():.3f} | {int(d.fix.sum())} / {int(d.broke.sum())} | {int(d.fix.sum()) - int(d.broke.sum()):+d} |")
    top = df.src.value_counts()
    for s in list(top.index[:8]) + ["(그 밖)"]:
        d = df[~df.src.isin(top.index[:8])] if s == "(그 밖)" else df[df.src == s]
        print(f"| {s} | {len(d):,} | {d.ok_a.mean():.3f} → {d.ok_b.mean():.3f} | {int(d.fix.sum())} / {int(d.broke.sum())} | {int(d.fix.sum()) - int(d.broke.sum()):+d} |")
    out[f"split_{nm}"] = dict(fix=int(df.fix.sum()), broke=int(df.broke.sum()))

(ROOT / "out/v15/R7/eval").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "out/v15/R7/eval/r7_extra.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n### R7 extra 끝")
