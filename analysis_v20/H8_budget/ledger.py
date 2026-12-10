"""v20-H8 장부 셈: 카드 표 → 네 갈래 × 다섯 주 GPU 합(위 끝·아래 끝), 30h(마지막 주 27h) 넘음·20h 모자람 표시.

시간 근거는 budget_5w.md 2장 카드 표와 같다. 여기서는 더하기·검사만 한다.
실행: python analysis_v20/H8_budget/ledger.py > analysis_v20/H8_budget/logs/ledger.log
"""

# 카드: 이름 -> (T4 아래 끝 h, 위 끝 h, 기대 LB x 확률(추정), 짧은 근거)
CARDS = {
    # 12-12 주 이미 놓인 것 (hypotheses_v20 GPU 줄, 반성 19회 장부 24.9h)
    "native5":   (8.8, 12.8, 0.0015, "H2 next_gpu_card 3장 + H3 1.2: P0 1.7~2.5 + f12·f34 6.8~10.0 + AN8 커밋 0.3"),
    "nativeP0":  (1.7, 2.5, 0.0, "H2 3장 P0 fold 0 (FAIL 갈래에서는 P0만 씀)"),
    "K2s2":      (5.1, 5.1, 0.0004, "T design 10.5 남은 셈 5.1h (stop 8.3h)"),
    "gsqf0":     (0.3, 0.3, 0.0, "H1 req/gsqf0.json <= 0.3h (H7이 12-11에 내면 0)"),
    "K2fin":     (2.49, 2.49, 0.0, "H1 result 68행 K2 끝 2.49h (K2 PASS일 때만 실제로 씀)"),
    "Apfull":    (4.3, 4.3, 0.0007, "H5: trpack-g·f 가드 4.2h(50bf373) + commit_Apfull 0.1h"),
    # 12-19 뒤 후보
    "q8v5P0":    (1.1, 1.6, 0.0, "H3 survey 표 3행: 6어댑터 5.6~8.2h -> 어댑터당 0.93~1.37 + 로드·평가 0.2 (추정)"),
    "q8v5rest":  (5.0, 7.1, 0.0007, "남은 5어댑터 4.7~6.8 + AQ8 커밋 0.3 (추정)"),
    "ll8v5base": (0.45, 0.64, 0.0, "ll8v5 공개 어댑터 train 추론 = 공개 OOF 만들기 (H3 survey 3장 0.12~0.17 s/행 x 13,495, 추정)"),
    "ll8v5P0":   (1.25, 1.75, 0.0, "H3 survey: 6.3~9.3h / 6 + 0.2 (추정)"),
    "ll8v5rest": (5.55, 8.05, 0.0004, "남은 5어댑터 5.25~7.75 + 커밋 0.3 (추정)"),
    "native2P0": (1.7, 2.5, 0.0, "native 한 판 더(추가 행 넓게, 우리 v20h2 fold에서 이어), P0 = H2 P0 셈"),
    "native2rest": (7.1, 10.3, 0.0006, "f12·f34 6.8~10.0 + AN8b 커밋 0.3"),
    "nativebP0": (1.7, 2.5, 0.0, "native P0 FAIL 뒤 출처 상한 판(H2 design 4장 '한 번만 고려'), P0 셈 같음"),
    "nativebrest": (7.1, 10.3, 0.0004, "f12·f34 + 커밋"),
    "deb":       (4.9, 7.5, 0.0003, "H3 survey 3장: 대조 레시피 복제 + 우리 데이터 = 4.6~7.2 + 커밋 0.3"),
    "ATB":       (1.4, 1.4, 0.0002, "H6 third_move 참고 1: 커밋 약 1.4h, R47 예외 있을 때만"),
    "combo":     (0.3, 0.3, 0.0, "두 판 LB 뒤 합친 판 커밋(R48), FAST_COMMIT 0.3h (추정)"),
    "K2b":       (16.1, 16.1, 0.0008, "H1 result: K2b-c P0 13.28 + 끝 2.49 = 15.77 + A-slim 판 커밋 0.3 (K2 PASS일 때만)"),
    "final":     (3.0, 3.0, 0.0, "R56: 최종 2판 커밋·확인 3h"),
}

WEEKS = ["12-12", "12-19", "12-26", "01-02", "01-09"]
CAP = {w: 30.0 for w in WEEKS}
LOW = 20.0

# 네 갈래 배치 (K2 FAIL 본문). 01-09 주 final은 모든 갈래에 먼저 뺌.
PLAN = {
    "A native PASS x H7 PASS": {
        "12-12": ["native5", "K2s2", "gsqf0", "K2fin", "Apfull", "q8v5P0"],
        "12-19": ["q8v5rest", "native2P0", "native2rest", "ll8v5base", "ll8v5P0", "combo"],
        "12-26": ["ll8v5rest", "deb", "combo"],
        "01-02": [],
        "01-09": ["final"],
    },
    "B native PASS x H7 FAIL": {
        "12-12": ["native5", "K2s2", "gsqf0", "K2fin", "Apfull", "native2P0"],
        "12-19": ["native2rest", "deb", "combo"],
        "12-26": [],
        "01-02": [],
        "01-09": ["final"],
    },
    "C native FAIL x H7 PASS": {
        "12-12": ["nativeP0", "K2s2", "gsqf0", "K2fin", "Apfull", "nativebP0", "q8v5P0", "ll8v5base", "ll8v5P0"],
        "12-19": ["q8v5rest", "ll8v5rest", "nativebrest", "combo"],
        "12-26": ["deb", "combo"],
        "01-02": [],
        "01-09": ["final"],
    },
    "D native FAIL x H7 FAIL": {
        "12-12": ["nativeP0", "K2s2", "gsqf0", "K2fin", "Apfull", "nativebP0", "deb"],
        "12-19": ["nativebrest", "combo"],
        "12-26": [],
        "01-02": [],
        "01-09": ["final"],
    },
}

# 각 주 B안(그 주 첫 P0 FAIL 때 들어갈 카드)
BPLAN = {
    "A native PASS x H7 PASS": {"12-12": "Apfull 그대로(이미 칸 안)", "12-19": "q8v5 P0 FAIL -> ll8v5도 멈춤, deb 앞당김", "12-26": "ATB(R47 예외)", "01-02": "-", "01-09": "-"},
    "B native PASS x H7 FAIL": {"12-12": "native2 P0 대신 deb", "12-19": "native2 P0 FAIL -> ATB(R47 예외)", "12-26": "-", "01-02": "-", "01-09": "-"},
    "C native FAIL x H7 PASS": {"12-12": "native-b P0 FAIL -> deb 앞당김", "12-19": "q8v5 P0 FAIL -> deb·ATB", "12-26": "ATB(R47 예외)", "01-02": "-", "01-09": "-"},
    "D native FAIL x H7 FAIL": {"12-12": "native-b P0 FAIL -> ATB(R47 예외)", "12-19": "ATB(R47 예외)", "12-26": "-", "01-02": "-", "01-09": "-"},
}


# 갈래별 기대 고침(추정): native P0 PASS면 native 기대 = +0.005(띠 가운데), 같은 warm-start 방법인
# q8v5·ll8v5 성공 확률 0.3 -> 0.5(x5/3), FAIL이면 0.3 -> 0.15(x1/2), native 기대 0.
E_OVERRIDE = {
    "A native PASS x H7 PASS": {"native5": 0.005, "q8v5rest": 0.0012, "ll8v5rest": 0.00067},
    "B native PASS x H7 FAIL": {"native5": 0.005},
    "C native FAIL x H7 PASS": {"q8v5rest": 0.00035, "ll8v5rest": 0.0002},
    "D native FAIL x H7 FAIL": {},
}


def week_sum(names):
    lo = sum(CARDS[n][0] for n in names)
    hi = sum(CARDS[n][1] for n in names)
    return lo, hi


def main():
    assert all(n in CARDS for p in PLAN.values() for w in p.values() for n in w)
    total_E = {}
    for br, plan in PLAN.items():
        print(f"== {br}")
        seen = set()
        e = 0.0
        for w in WEEKS:
            names = plan[w]
            lo, hi = week_sum(names)
            cap = CAP[w]
            flag = []
            if hi > cap + 1e-9:
                flag.append(f"OVER {hi:.1f}>{cap:.0f}")
            work = hi - (3.0 if "final" in names else 0.0)
            if work < LOW:
                flag.append("SHORT(<20h) -> 그 주 첫 CPU 일 = 카드 조사")
            for n in names:
                if n not in seen and n != "combo":
                    e += E_OVERRIDE[br].get(n, CARDS[n][2])
                seen.add(n)
            print(f"  {w}: {lo:5.2f} ~ {hi:5.2f} h | {', '.join(names) or '(없음)'} | B안: {BPLAN[br][w]} | {'; '.join(flag) or 'OK'}")
        total_E[br] = e
        print(f"  기대 LB 합(추정, 단순 합): +{e:.4f} -> {0.729 + e:.4f}")
    # K2 PASS 덧붙임: K2b 16.1h를 12-19에 넣으면
    print("== K2 PASS 덧붙임 (K2b 16.1h를 12-19 주에)")
    for br, plan in PLAN.items():
        lo, hi = week_sum(plan["12-19"] + ["K2b"])
        print(f"  {br}: 12-19 위 끝 {hi:.2f} h {'(30h 넘음 -> R53 뒤쪽을 12-26으로)' if hi > 30 else '(듦)'}")
    print("== 확률 가중(native P0 PASS 0.3, H7 PASS 0.5, 추정)")
    w = {"A native PASS x H7 PASS": 0.15, "B native PASS x H7 FAIL": 0.15,
         "C native FAIL x H7 PASS": 0.35, "D native FAIL x H7 FAIL": 0.35}
    ev = sum(w[b] * total_E[b] for b in w)
    print(f"  가중 기대 LB 합 +{ev:.4f} -> {0.729 + ev:.4f} (추정)")


if __name__ == "__main__":
    main()
