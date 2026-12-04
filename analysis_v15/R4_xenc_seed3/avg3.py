"""재는 일 v15-R4: 여러 시드 교차 인코더 점수 표의 평균 표를 만듭니다 (design.md 6장). (analysis_v14/H22_pair_xenc/h51_avg.py를 복사해 표 N장용으로 고쳤습니다.)

s_avg3(i, j) = (s_42(i, j) + s_142(i, j) + s_242(i, j)) / 3 (모든 순서쌍). c = (s(i, j) − s(j, i)) / 2가 s에 선형이라 세 시드 c의 평균과 같습니다.
열·행은 첫 표와 같고(순서도 같음), 점수 열(s, s_s1h, s_gem, s_glm, s_fg53, s_fgfl)만 평균입니다.
키(i, j, pair)나 id_i·id_j·needed·true_pair가 표마다 다르면 멈춥니다(순서쌍 목록이 H51과 같은지의 최종 확인).
검증 짝 표(val_scores)도 같은 방식으로 평균 표를 만듭니다(참고용).
참고(판정 무관): 표 사이 s_s1h 최대 차이(학습 전 점수는 시드와 무관해야 함), s의 시드 간 차이·상관·부호 일치.
블렌드·게이트·Sinkhorn·bootstrap은 여기 없습니다(평가는 tools/eval/ntl_eval.py --xslot).

사용: .venv/bin/python -I -W ignore analysis_v15/R4_xenc_seed3/avg3.py            # 기본: s42, s142 (out/v14/H22), s242 (out/v15/R4) -> out/v15/R4/s_avg3/
      avg3.py --tables A.parquet B.parquet [C.parquet …] --out O.parquet [--val_tables … --val_out …] [--no_val]
"""
import argparse
import sys
import time
import traceback
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
H = ROOT / "out/v14/H22"
O = ROOT / "out/v15/R4"
DONE, FAIL = "### R4 평균 표 끝", "### R4 평균 표 실패"
KEYS = ["i", "j", "pair"]
SAME = ["id_i", "id_j", "needed", "true_pair"]
VKEYS = ["pair", "prompt_canon"]

ap = argparse.ArgumentParser()
ap.add_argument("--tables", nargs="+", default=[str(H / "s42/xenc_scores_s42.parquet"), str(H / "s142/xenc_scores_s142.parquet"), str(O / "s242/xenc_scores_s242.parquet")])
ap.add_argument("--out", default=str(O / "s_avg3/xenc_scores_avg3.parquet"))
ap.add_argument("--val_tables", nargs="+", default=[str(H / "s42/val_scores_s42.parquet"), str(H / "s142/val_scores_s142.parquet"), str(O / "s242/val_scores_s242.parquet")])
ap.add_argument("--val_out", default=str(O / "s_avg3/val_scores_avg3.parquet"))
ap.add_argument("--no_val", action="store_true")
args = ap.parse_args()


def log(*a):
    print(*a, flush=True)


def avg_table(paths, keys, same, name):
    tabs = [pd.read_parquet(p) for p in paths]
    a = tabs[0]
    for p, t in zip(paths, tabs):
        log(f"  {name}: {p} ({len(t):,}행)")
        assert list(t.columns) == list(a.columns), (list(a.columns), list(t.columns))
        assert len(t) == len(a), (len(a), len(t))
        assert not t.duplicated(keys).any(), f"키 중복: {p}"
    num = [c for c in a.columns if c not in keys + same and np.issubdtype(a[c].dtype, np.floating)]
    other = [c for c in a.columns if c not in keys + same + num]
    assert not other, f"모르는 열 {other}"
    al = [a]
    for p, t in zip(paths[1:], tabs[1:]):  # 첫 표의 줄 순서로 맞춤
        m = a[keys + same].merge(t, on=keys, how="left", suffixes=("", "_b"), indicator=True)
        assert (m["_merge"] == "both").all(), f"{p}에 없는 키 {int((m['_merge'] != 'both').sum())}개"
        for c in same:
            assert (m[c].values == m[c + "_b"].values).all(), f"열 {c}가 표마다 다름: {p}"
        al.append(m)
    out = a.copy()
    for c in num:
        v = [t[c].values.astype(np.float64) for t in al]
        for (x, vx), (y, vy) in combinations(enumerate(v), 2):
            d = np.abs(vx - vy)
            r = np.corrcoef(vx, vy)[0, 1] if len(vx) > 1 and vx.std() > 0 and vy.std() > 0 else np.nan
            log(f"    {c:7s} 표 {x + 1} − 표 {y + 1}: |차이| 최대 {d.max():.6g}, 평균 {d.mean():.6g}, 상관 {r:.6f} | 부호 같은 비율 {np.mean(np.sign(vx) == np.sign(vy)):.4f}")
        out[c] = np.mean(v, axis=0).astype(a[c].dtype)
    log(f"  평균한 열: {num} | 그대로 둔 열(모든 표에서 같음 확인): {keys + same} | 표 {len(tabs)}장")
    return out, tabs


def main():
    t0 = time.time()
    log(f"== R4 평균 표 (점수 표 {len(args.tables)}장의 행별 단순 평균, design.md 6장)")
    out, tabs = avg_table(args.tables, KEYS, SAME, "짝 점수 표")

    def cmap(df):  # 대칭화 점검: c_avg = 시드별 c의 평균
        s = dict(zip(zip(df.i, df.j, df.pair), df.s.astype(np.float64)))
        return {k: (v - s[(k[1], k[0], k[2])]) / 2 for k, v in s.items() if (k[1], k[0], k[2]) in s}
    cs, cv = [cmap(t) for t in tabs], cmap(out)
    dev = max(abs(cv[k] - np.mean([c[k] for c in cs])) for k in cv)
    log(f"  점검: c_avg(i, j) − 시드별 c의 평균 최대 절대 차이 {dev:.3g} (float32 반올림 정도면 맞음), 대칭 순서쌍 {len(cv):,}개")
    assert dev < 1e-5, dev
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    log(f"  저장: {args.out} ({len(out):,}행, needed {int(out.needed.sum()):,}, 진짜 짝 {int(out.true_pair.sum()):,}, 열 {list(out.columns)})")
    if not args.no_val:
        vo, vt = avg_table(args.val_tables, VKEYS, [], "검증 짝 표")
        for p, t in list(zip(args.val_tables, vt)) + [("평균", vo)]:  # 참고: 검증 짝 대칭화 정확도 (c = (s_ab − s_ba) / 2 > 0)
            c = (t.s_ab.values.astype(np.float64) - t.s_ba.values.astype(np.float64)) / 2
            log(f"    검증 짝 대칭화 정확도 {Path(str(p)).name}: all {np.mean(c > 0):.4f} | " + ", ".join(f"{n} {np.mean(c[t.pair.values == n] > 0):.4f}" for n in ("gem", "glm", "fg53", "fgfl")))
        Path(args.val_out).parent.mkdir(parents=True, exist_ok=True)
        vo.to_parquet(args.val_out, index=False)
        log(f"  저장: {args.val_out} ({len(vo):,}행)")
    log(f"\n{DONE} [{time.time() - t0:.1f}초]")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
