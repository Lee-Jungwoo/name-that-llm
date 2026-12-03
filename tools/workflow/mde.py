#!/usr/bin/env python3
"""가설을 들이기 전에 '이 크기의 이득을 우리 검증으로 가릴 수 있는가'를 계산합니다 (표준 라이브러리만).

두 예측(기준 A, 후보 B)이 대부분 같은 답을 낼 때, BA(정확도) 차이의 표본 잡음은
    SD ≈ sqrt(f / N)        f = 둘 중 하나만 맞힌 지문의 비율(고침 + 망침), N = 채점 지문 수
입니다(paired, 두 제출이 같은 지문으로 채점되기 때문). 출처: 공개 노트북 goodpjw2008
'Paired LB Ablations'가 인용한 teddybrown414 "Is your +0.002 real?" (out/v14/H39/pull/).
라벨이 고르게 섞여 있으면 balanced accuracy에도 거의 같은 값입니다(근사).
OOF는 프롬프트 150개 단위로 묶여 있어 실제 구간은 이 값보다 조금 넓습니다(v13-H1: 식 0.0026, bootstrap 0.0028).

사용 예
  # v13-H1: OOF 2,699행에서 고침 30 / 망침 21, Public 약 1,600행(추정), 실제 LB 차이 -0.005
  tools/workflow/mde.py --fix 30 --broke 21 --lb-delta -0.005
  # 예측 파일에서 직접 세기 (.npy: 정수 라벨 배열 세 개)
  tools/workflow/mde.py --pred-a a.npy --pred-b b.npy --y y.npy
  # 가설 카드용: 기대 이득 +0.004짜리를 가릴 확률
  tools/workflow/mde.py --f 0.02 --expect 0.004
"""
import argparse
import math
import sys


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fix", type=int, help="OOF에서 후보가 고친 지문 수 (A 틀림 → B 맞음)")
    ap.add_argument("--broke", type=int, help="OOF에서 후보가 망친 지문 수 (A 맞음 → B 틀림)")
    ap.add_argument("--f", type=float, help="고침 + 망침 비율을 직접 줄 때 (예: 0.02)")
    ap.add_argument("--pred-a"), ap.add_argument("--pred-b"), ap.add_argument("--y")
    ap.add_argument("--n-oof", type=int, default=2699, help="OOF 지문 수 (기본 2699)")
    ap.add_argument("--n-pub", type=int, default=1600,
                    help="Public LB 지문 수 (기본 1600 = 숨은 test 약 4,000행의 약 40%%, 공개 노트북의 추정)")
    ap.add_argument("--run-sd", type=float, default=0.0,
                    help="같은 코드를 다시 냈을 때의 LB 흔들림 SD (우리 커널은 아직 안 잼. 공개 노트북은 0.001~0.003 이동)")
    ap.add_argument("--expect", type=float, help="가설 카드에 적은 기대 이득 (예: 0.004)")
    ap.add_argument("--lb-delta", type=float, help="이미 나온 LB 차이 (후보 - 기준)")
    ap.add_argument("--alpha", type=float, default=0.05, help="한쪽 유의수준 (기본 0.05)")
    ap.add_argument("--power", type=float, default=0.80, help="검출력 (기본 0.80)")
    a = ap.parse_args()

    oof_delta = None
    if a.pred_a:
        import numpy as np  # 예측 파일을 줄 때만 필요
        pa, pb, y = (np.load(p) for p in (a.pred_a, a.pred_b, a.y))
        a.fix = int(((pa != y) & (pb == y)).sum())
        a.broke = int(((pa == y) & (pb != y)).sum())
        a.n_oof = len(y)
        print(f"예측이 다른 지문 {int((pa != pb).sum())}개 / {len(y)}")
    if a.fix is not None and a.broke is not None:
        f = (a.fix + a.broke) / a.n_oof
        oof_delta = (a.fix - a.broke) / a.n_oof
    elif a.f is not None:
        f = a.f
    else:
        ap.error("--fix/--broke, --f, --pred-a/--pred-b/--y 중 하나가 필요합니다")

    # 한쪽 alpha, 검출력 power에 해당하는 z 합 (0.05 / 0.80이면 1.645 + 0.842 = 2.49)
    def zq(p):  # 표준정규 분위수 (이분법)
        lo, hi = -8.0, 8.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if phi(mid) < p else (lo, mid)
        return (lo + hi) / 2
    za, zb = zq(1 - a.alpha), zq(a.power)

    sd_oof = math.sqrt(f / a.n_oof)
    sd_lb = math.sqrt(f / a.n_pub + a.run_sd ** 2)
    print(f"고침 + 망침 비율 f = {f:.4f}" + (f" (고침 {a.fix} / 망침 {a.broke}, OOF 정확도 차이 {oof_delta:+.4f})" if oof_delta is not None else ""))
    print(f"OOF  ({a.n_oof}행): 차이의 SD {sd_oof:.4f}  → 가릴 수 있는 최소 이득 {(za + zb) * sd_oof:+.4f}  (z {za + zb:.2f})")
    print(f"LB   ({a.n_pub}행, 추정): 차이의 SD {sd_lb:.4f}  → 제출 1회로 가릴 수 있는 최소 이득 {(za + zb) * sd_lb:+.4f}"
          + (f"  (재실행 SD {a.run_sd} 포함)" if a.run_sd else ""))
    for k in (2, 4):
        print(f"       제출 {k}회 평균(서로 다른 시드, 표본 잡음이 독립이라고 볼 때의 하한): {(za + zb) * sd_lb / math.sqrt(k):+.4f}")
    if a.expect is not None:
        p_oof = 1 - phi(za - a.expect / sd_oof)
        p_lb = 1 - phi(za - a.expect / sd_lb)
        print(f"기대 이득 {a.expect:+.4f}이 참일 때: OOF에서 유의하게 보일 확률 {p_oof:.2f}, LB 1회에서 {p_lb:.2f}")
        verdict = "가릴 수 있음" if a.expect >= (za + zb) * sd_oof else "OOF로 못 가림 → 단독 가설로 띄우지 않음(묶거나, 더 큰 변화로 다시 세움)"
        print(f"선별 결과: {verdict}")
    if a.lb_delta is not None:
        print(f"나온 LB 차이 {a.lb_delta:+.4f}: '효과 0'에서 {a.lb_delta / sd_lb:+.1f} SD"
              + (f", 'OOF 차이 {oof_delta:+.4f} 그대로'에서 {(a.lb_delta - oof_delta) / sd_lb:+.1f} SD" if oof_delta is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
