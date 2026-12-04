"""대리 test 행(라벨 있는 풀 행)에서 두 경로의 1순위를 비교하는 프롬프트 단위 paired bootstrap.

`analysis_v14/H41_test_folds/p0b.py`(v14-H41 P0-b)의 계산을 함수로 옮긴 것입니다. 가설 폴더마다 다시 쓰지 않으려고 여기에 둡니다.
- BA = 표본에 있는 라벨의 recall 평균.
- bootstrap: 프롬프트(groups) 단위 복원 추출 n_boot회, 같은 추출을 두 경로에 씀(paired). 95% 구간, P(Δ > 0).
- seed 기본값은 p0b.py와 같은 zlib.crc32(b"h41_p0b").

사용:
  from proxy_boot import paired_group_boot
  r = paired_group_boot(y, pred_a, pred_b, groups, k=18)   # Δ = b − a
  .venv/bin/python -I tools/eval/proxy_boot.py --selftest   # p0b.py의 원문 계산과 같은 값인지 확인
"""
import sys
import zlib
from pathlib import Path

import numpy as np

SEED = zlib.crc32(b"h41_p0b")
N_BOOT = 2000


def bas(y, p, labels=None):
    """있는 라벨의 recall 평균 (balanced accuracy). h41lib.bas와 같음."""
    labs = np.unique(y) if labels is None else labels
    return float(np.mean([(p[y == k] == k).mean() for k in labs]))


def paired_group_boot(y, pred_a, pred_b, groups, k, n_boot=N_BOOT, seed=SEED):
    """Δ = BA(pred_b) − BA(pred_a). 돌려줌: dict(ba_a, ba_b, delta, lo, hi, p_pos, boot_mean, fix, broke, diff, n, n_groups, deltas)."""
    y, pred_a, pred_b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    ukeys, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ukeys))]
    rng = np.random.default_rng(seed)
    oka, okb = (pred_a == y), (pred_b == y)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(ukeys), len(ukeys))])
        yy = y[idx]
        cnt = np.bincount(yy, minlength=k).astype(float)
        have = cnt > 0
        ra = np.bincount(yy, weights=oka[idx], minlength=k)[have] / cnt[have]
        rb = np.bincount(yy, weights=okb[idx], minlength=k)[have] / cnt[have]
        deltas[b] = rb.mean() - ra.mean()
    ba_a, ba_b = bas(y, pred_a), bas(y, pred_b)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    ch = pred_a != pred_b
    return dict(ba_a=ba_a, ba_b=ba_b, delta=ba_b - ba_a, lo=float(lo), hi=float(hi), p_pos=float((deltas > 0).mean()),
                boot_mean=float(deltas.mean()), fix=int((ch & okb & ~oka).sum()), broke=int((ch & oka & ~okb).sum()),
                diff=int(ch.sum()), n=int(len(y)), n_groups=int(len(ukeys)), deltas=deltas)


def selftest():
    """p0b.py의 bootstrap 줄을 원문 그대로 실행한 값과 이 함수의 값이 같은지 (합성 표본)."""
    root = Path(__file__).resolve().parents[2]
    src = (root / "analysis_v14/H41_test_folds/p0b.py").read_text(encoding="utf-8")
    block = src[src.index("# 프롬프트 단위 paired bootstrap"):src.index('print("\\n== 핵심")')]
    rng = np.random.default_rng(7)
    K, n = 18, 1200
    yp = rng.integers(0, K - 1, n)                      # 라벨 하나는 표본에 없음
    grp = np.array([f"p{v}" for v in rng.integers(0, 300, n)])
    pv = np.where(rng.random(n) < 0.55, yp, rng.integers(0, K, n))
    ph = np.where(rng.random(n) < 0.10, yp, pv)
    ns = dict(np=np, zlib=zlib, grp=grp, yp=yp, pv=pv, ph=ph, K=K, N_BOOT=N_BOOT, ba_v=bas(yp, pv), ba_h=bas(yp, ph))
    exec(compile(block, "<p0b bootstrap>", "exec"), ns)
    r = paired_group_boot(yp, pv, ph, grp, K)
    ok = (np.array_equal(r["deltas"], ns["deltas"]) and r["delta"] == ns["dBA"] and r["lo"] == ns["lo"] and r["hi"] == ns["hi"]
          and r["p_pos"] == ns["p_pos"])
    same = paired_group_boot(yp, pv, pv, grp, K, n_boot=200)
    ok &= same["delta"] == 0 and same["p_pos"] == 0 and same["diff"] == 0 and same["lo"] == 0 and same["hi"] == 0
    print(f"p0b.py 원문 대 함수: Δ {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P(Δ > 0) {r['p_pos']:.3f} 고침 {r['fix']} / 망침 {r['broke']} | "
          f"bootstrap {N_BOOT}개 값 같음 {np.array_equal(r['deltas'], ns['deltas'])} | 같은 예측끼리 Δ {same['delta']}")
    print("### PROXY_BOOT SELFTEST", "통과" if ok else "실패")
    return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    print(__doc__)
