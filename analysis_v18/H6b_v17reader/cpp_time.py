"""v18-H6b C″ 시간 규칙 셈 (design 4.2, 추정만). v18-H7 stack_time.py의 시간 모형(PASSES·member_s)을 그대로 쓰고,
뺀 칸을 q14v5(어댑터 6 + gauss용 train 1패스)로, 넣는 칸을 V17H1 fold k(우리 fp16 두 장 실측 0.3219초/행·fold, v16-H7 커밋 실행 검증)로 바꿉니다.
규칙(결과 전): V17H1 fold k 예상 ≤ q14v5 예상 + 0.25시간 — 네 경우(N 4,000·6,000 × 속도 a·b) 모두 통과하는 가장 큰 k(1 ~ 3, R22 상한 3).
사용: .venv/bin/python -I analysis_v18/H6b_v17reader/cpp_time.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_v18/H7_beyond73"))
import stack_time as st  # noqa: E402

S_V17 = 0.3219          # 초/행·fold (H11과 같은 몸통·구조, v16-H7 커밋 실행 검증 실측)
CHECK_ROWS = 540        # h6_h11.py 검증: fold 0 검증 행
MARGIN_H = 0.25


def v17_s(k, n):
    return st.LOAD + CHECK_ROWS * S_V17 + k * (n * S_V17 + 40)


def main():
    print("### v18-H6b C″ 시간 규칙 (추정)")
    ok_k = {1: True, 2: True, 3: True}
    for n in (4000, 6000):
        for tag, speed in (("a: 우리 실측 속도", 1.0), ("b: 공개 경로 2배 빠름", 0.5)):
            q14 = st.member_s(*st.PASSES["q14v5"], n=n, speed=speed)
            print(f"N {n} | {tag} | 뺀 q14v5 {q14 / 3600:.2f} h")
            for k in (1, 2, 3):
                d = (v17_s(k, n) - q14) / 3600
                good = d <= MARGIN_H
                ok_k[k] &= good
                print(f"   V17H1 fold {k}: {v17_s(k, n) / 3600:.2f} h − q14v5 = Stage 1 끝 {d:+.2f} h → 규칙(≤ +{MARGIN_H}h) {'통과' if good else '넘음'}")
    k = max([k for k, g in ok_k.items() if g] or [0])
    # 커널 안 마감: 노트북 시작 + setup 0.15h + V17H1 fold k 최악(N 6,000) + 여유 0.25h
    stop = 0.15 + v17_s(k, 6000) / 3600 + MARGIN_H if k else 0
    print(f"CPP_FOLDS = {k} | CPP_STOP_H = {stop:.2f} (setup 0.15 + V17H1 fold {k} N 6,000 {v17_s(k, 6000) / 3600:.2f} + 0.25)")
    print("### cpp_time 끝")


if __name__ == "__main__":
    main()
