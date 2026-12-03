"""실험 14-H51 (v14-H22s): 두 시드 교차 인코더 점수 표의 평균 표 s_avg를 만듭니다 (design_H51.md 3장).

s_avg(i, j) = (s_42(i, j) + s_142(i, j)) / 2 (모든 순서쌍). 그러면 c = (s_avg(i, j) − s_avg(j, i)) / 2 = 두 시드 c의 평균입니다.
열·행은 s42 표와 같고(순서도 같음), 점수 열(s, s_s1h, s_gem, s_glm, s_fg53, s_fgfl)만 두 시드 평균입니다.
검증 짝 표(val_scores)도 같은 방식으로 평균 표를 만듭니다(참고용).
참고(판정 무관): 두 파일 s_s1h 최대 차이(학습 전 점수는 시드와 무관해야 함), s의 시드 간 차이·상관.

사용: .venv/bin/python -I -W ignore analysis_v14/H22_pair_xenc/h51_avg.py [--a ...s42.parquet] [--b ...s142.parquet] [--out ...xenc_scores_avg.parquet]
      [--val_a ...] [--val_b ...] [--val_out ...]
      --r7: 재현 점검 R7(design_H51.md 5장). s42 + s142 실행의 산출(out/v14/H22/h51/h22_eval_s42s142.json, sim_runs_s42s142.csv,
            logs/sim_h22_h51_s42s142.log)이 원래 H22 산출(out/v14/H22/h22_eval.json, sim_runs.csv, logs/sim_h22.log)과 같은지(≤ 1e-6) 봅니다.
"""
import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
O = ROOT / "out/v14/H22"
DONE, FAIL = "### H51 평균 표 끝", "### H51 평균 표 실패"
KEYS = ["i", "j", "pair"]
SAME = ["id_i", "id_j", "needed", "true_pair"]
VKEYS = ["pair", "prompt_canon"]

ap = argparse.ArgumentParser()
ap.add_argument("--a", default=str(O / "s42/xenc_scores_s42.parquet"))
ap.add_argument("--b", default=str(O / "s142/xenc_scores_s142.parquet"))
ap.add_argument("--out", default=str(O / "s_avg/xenc_scores_avg.parquet"))
ap.add_argument("--val_a", default=str(O / "s42/val_scores_s42.parquet"))
ap.add_argument("--val_b", default=str(O / "s142/val_scores_s142.parquet"))
ap.add_argument("--val_out", default=str(O / "s_avg/val_scores_avg.parquet"))
ap.add_argument("--r7", action="store_true")
args = ap.parse_args()
H51 = O / "h51"
LOGS = ROOT / "analysis_v14/H22_pair_xenc/logs"
R7_TOL = 1e-6


def log(*a):
    print(*a, flush=True)


def avg_table(pa, pb, keys, same, name):
    a, b = pd.read_parquet(pa), pd.read_parquet(pb)
    log(f"  {name} A: {pa} ({len(a):,}행) | B: {pb} ({len(b):,}행)")
    assert list(a.columns) == list(b.columns), (list(a.columns), list(b.columns))
    assert len(a) == len(b), (len(a), len(b))
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any(), "키 중복"
    num = [c for c in a.columns if c not in keys + same and np.issubdtype(a[c].dtype, np.floating)]
    other = [c for c in a.columns if c not in keys + same + num]
    assert not other, f"모르는 열 {other}"
    m = a[keys + same].merge(b, on=keys, how="left", suffixes=("", "_b"), indicator=True)
    assert (m["_merge"] == "both").all(), f"B에 없는 키 {int((m['_merge'] != 'both').sum())}개"
    for c in same:
        assert (m[c].values == m[c + "_b"].values).all(), f"열 {c}가 두 표에서 다름"
    out = a.copy()
    for c in num:
        va, vb = a[c].values.astype(np.float64), m[c].values.astype(np.float64)
        d = np.abs(va - vb)
        r = np.corrcoef(va, vb)[0, 1] if len(va) > 1 else np.nan
        log(f"    {c:7s} |A − B| 최대 {d.max():.6g}, 평균 {d.mean():.6g}, 상관 {r:.6f} | 부호 같은 비율 {np.mean(np.sign(va) == np.sign(vb)):.4f}")
        out[c] = ((va + vb) / 2).astype(a[c].dtype)
    log(f"  평균한 열: {num} | 그대로 둔 열(두 표 같음 확인): {keys + same}")
    return out


def main():
    t0 = time.time()
    log("== H51 평균 표 (s_avg = (s_42 + s_142) / 2, design_H51.md 3장)")
    out = avg_table(args.a, args.b, KEYS, ["id_i", "id_j", "needed", "true_pair"], "짝 점수 표")
    # 대칭화 점검: c_avg = (c_42 + c_142) / 2
    a, b = pd.read_parquet(args.a), pd.read_parquet(args.b)

    def cmap(df):
        s = dict(zip(zip(df.i, df.j, df.pair), df.s.astype(np.float64)))
        return {k: (v - s[(k[1], k[0], k[2])]) / 2 for k, v in s.items() if (k[1], k[0], k[2]) in s}
    ca, cb, cv = cmap(a), cmap(b), cmap(out)
    dev = max(abs(cv[k] - (ca[k] + cb[k]) / 2) for k in cv)
    log(f"  점검: c_avg(i, j) − (c_42 + c_142) / 2 최대 절대 차이 {dev:.3g} (float32 반올림 정도면 맞음), 대칭 순서쌍 {len(cv):,}개")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    log(f"  저장: {args.out} ({len(out):,}행, 열 {list(out.columns)})")
    if Path(args.val_a).exists() and Path(args.val_b).exists():
        vo = avg_table(args.val_a, args.val_b, VKEYS, [], "검증 짝 표")
        vo.to_parquet(args.val_out, index=False)
        log(f"  저장: {args.val_out} ({len(vo):,}행)")
    else:
        log(f"  검증 짝 표: {args.val_a} 또는 {args.val_b} 없음 -> 건너뜀")
    log(f"\n{DONE} [{time.time() - t0:.1f}초]")


def dbar_from_log(path):
    """sim_h22.log '판정 입력'의 C2 줄에서 Δ̄(6자리)를 읽습니다(마지막 실행분)."""
    v = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.search(r"C2 G2 test 경로 P 6개 Δ̄ .*? ([+−-]\d\.\d+) \(([+−-]\d\.\d{6})\)", line)
        if m:
            v = float(m.group(2).replace("−", "-"))
    return v


def r7():
    t0 = time.time()
    log("== R7 재현 점검 (s42 + s142 실행의 H22 칸 = 원래 H22 결과, design_H51.md 5장, 기준 ≤ 1e-6)")
    ok = True
    e0 = json.loads((O / "h22_eval.json").read_text(encoding="utf-8"))
    e1 = json.loads((H51 / "h22_eval_s42s142.json").read_text(encoding="utf-8"))
    rows = []
    for k in ("SK", "M2"):
        for a in e0[k]:
            rows.append((f"{k}[{a}]", e0[k][a], e1[k].get(a)))
    for c in ("C1", "C4", "C6"):
        for f in ("v", "p", "npos"):
            if f in e0[c]:
                rows.append((f"{c}.{f}", e0[c][f], e1[c][f]))
    for f in ("T_nested", "T_full"):
        for a in e0[f]:
            rows.append((f"{f}[{a}]", json.dumps(e0[f][a], sort_keys=True), json.dumps(e1[f].get(a), sort_keys=True)))
    bad = []
    for name, x, y in rows:
        same = (x == y) if isinstance(x, str) else (y is not None and abs(float(x) - float(y)) <= R7_TOL)
        if not same:
            bad.append((name, x, y))
    ok &= not bad
    log(f"  h22_eval.json vs h51/h22_eval_s42s142.json: 비교 {len(rows)}칸, 다른 칸 {len(bad)}개 -> {'맞음' if not bad else '틀림'}"
        + ("" if not bad else " | " + ", ".join(f"{n} {x} → {y}" for n, x, y in bad[:20])))
    log(f"    SK H22 {e0['SK']['H22']:.6f} → {e1['SK']['H22']:.6f} | C1 Δ {e0['C1']['v']:+.6f} → {e1['C1']['v']:+.6f} | "
        f"C4 Δ {e0['C4']['v']:+.6f} → {e1['C4']['v']:+.6f} | C6 Δ {e0['C6']['v']:+.6f} → {e1['C6']['v']:+.6f}")
    s0 = pd.read_csv(O / "sim_runs.csv")
    s1 = pd.read_csv(H51 / "sim_runs_s42s142.csv")
    cols = [c for c in s0.columns if c in s1.columns and pd.api.types.is_numeric_dtype(s0[c])]
    miss = [c for c in s0.columns if c not in s1.columns]
    k = ["scen", "seed"]
    m = s0.merge(s1, on=k, how="outer", suffixes=("_0", "_1"), indicator=True)
    nrow_bad = int((m["_merge"] != "both").sum())
    mx = max(float(np.nanmax(np.abs(m[c + "_0"].astype(float) - m[c + "_1"].astype(float)))) for c in cols if c not in k)
    okc = nrow_bad == 0 and not miss and mx <= R7_TOL
    ok &= okc
    log(f"  sim_runs.csv ({len(s0)}행) vs h51/sim_runs_s42s142.csv ({len(s1)}행): 한쪽에만 있는 표본 {nrow_bad}개, 원래 열 중 없는 열 {len(miss)}개, "
        f"같은 숫자 열 {len(cols) - 2}개 최대 절대 차이 {mx:.3g} -> {'맞음' if okc else '틀림'} | 새 열: "
        + ", ".join(c for c in s1.columns if c not in s0.columns))
    d0, d1 = dbar_from_log(LOGS / "sim_h22.log"), dbar_from_log(LOGS / "sim_h22_h51_s42s142.log")
    okd = d0 is not None and d1 is not None and abs(d0 - d1) <= R7_TOL and abs(d1 - (-0.000302)) <= R7_TOL
    ok &= okd
    log(f"  G2 P 6개 Δ̄(H22 − V11): sim_h22.log {d0} → sim_h22_h51_s42s142.log {d1} (result.md −0.000302) -> {'맞음' if okd else '틀림'}")
    log(f"  SK H22 {e1['SK']['H22']:.4f} (result.md 0.6498) -> {'맞음' if abs(e1['SK']['H22'] - 0.6498) < 0.00005 else '틀림'}")
    log(f"  R7 -> {'맞음' if ok else '틀림'}")
    if not ok:
        log(FAIL.replace("평균 표", "R7") + ": R7 어긋남")
        sys.exit(2)
    log(f"\n{DONE.replace('평균 표', 'R7')} [{time.time() - t0:.1f}초]")


if __name__ == "__main__":
    try:
        r7() if args.r7 else main()
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
