"""v19-H8 시간 장부(R43): A′(Apack) 채점 실행 4,000행에서 S10·27B·V1 시간과 V1 덮개. CPU, 추정만.

채점 실행 로그는 볼 수 없으므로(커밋은 FAST_COMMIT 짧은 길) 숫자는 아래 출처의 조합입니다.
- 판독기 패스·속도: analysis_v18/H7_beyond73/stack_time.py(PASSES, S14, S8, SDEB, LOAD) 그대로 가져옴.
  속도 a = 우리 실측(H11 14B 0.3152 s/행, H9 8B 환산), 속도 b = 공개 경로 2배 빠름(가정).
- 코드 마감(Apack 셀 8·26, infer.py): RUN_LIMIT_S 7.0h. GSQ는 시작이 4.5h(= 7.0h − 9000 s) 넘으면 건너뜀, 상한 5400 s.
  native Q8은 시작이 6.58h(= 7.0h − 1500 s) 넘으면 건너뜀, fold(5개) 사이마다 7.0h 넘었는지 봄(넘은 fold는 끝까지 돎).
- native fold 시간: Qwen3-Embedding-8B 36층 fp16, 두 장 직렬 나눔(병렬 아님), 512토큰 창 → 8B 18층 0.121 s/행·장 × 2 × 1.2
  = 0.29 s/행(속도 a), b는 그 절반(추정, 실측 없음).
- V1(셀 31·v1_stage.py): left = 8.8h − 시작 − 180 s, fits = 1.1 × (1,964 s + c × 0.031209 s/row × 누적 row), 글당 154 row
  (train 평균 153.9, coverage.md), 40% 상한. c = V1_COST 행 비용 계수(A′ 1.0, ApackDc 0.83).
- S10 끝 기준점 셋: (가) 5.2h — 속도 b 모형(판독기 2.90h + GSQ ≤ 1.5h + native 5 fold 0.83h, 추정),
  (나) 6.7h — V1 payload v1_stage.py 설명 글 "S10 (~6.7 h on 4,000 texts)"(H2 design 13.3이 쓴 값),
  (다) 7.0h + native 넘침 — V22 셀 8 주석 "V1 owns the last ~1.8 h"(native 마감이 묶는 경우), 넘침 0 / 0.17 / 0.33h.
- 27B: smoke 실측(H2 result 1장) 0.645 s/행(첫 배치 뺌), 준비 124 s(설치 16 + 복사 63.5 + 올리기 44.5) + 첫 배치 10.3 s.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis_v18" / "H7_beyond73"))
import stack_time as st  # noqa: E402

N = 4000
ROWS_PER_TEXT = 154.0
V1_FIXED = 638.4 + 1325.7
V1_ROW = 0.01172 + 0.019489
V1_SAFETY, V1_RESERVE, V1_DEADLINE_H, V1_CAP = 1.1, 180.0, 8.8, 0.40
D27_S_ROW, D27_PREP = 0.645, 124.0 + 10.3
TAIL_S = 120.0 + 120.0      # 27B 마감 넘침(배치 하나 + 정리) + V1 점검 셀(셀 33) — 설계 3.2
FLOOR = 0.20
S_NATIVE_A = 0.121 * 2 * 1.2
GSQ_CAP_H, GSQ_START_H, NATIVE_START_H, NATIVE_DL_H = 1.5, 7.0 - 9000 / 3600, 7.0 - 1500 / 3600, 7.0


def v1_need_s(n_texts, c):
    """V1이 n글을 고르려면 V1 시작 때 남아 있어야 할 시간(s, 예비 180 s 포함) — v1_stage.py 고르기 식."""
    return V1_SAFETY * (V1_FIXED + c * V1_ROW * ROWS_PER_TEXT * n_texts) + V1_RESERVE


def v1_texts(window_s, c):
    left = window_s - V1_RESERVE
    n = (left / V1_SAFETY - V1_FIXED) / (c * V1_ROW * ROWS_PER_TEXT)
    return int(max(0, min(math.floor(n), V1_CAP * N)))


def d27_rows(budget_s):
    return int(max(0, (budget_s - D27_PREP) / D27_S_ROW))


def readers(speed):
    t = {k: st.member_s(*v, n=N, speed=speed) / 3600 for k, v in st.PASSES.items()}
    train = {k: v[2] * st.N_TRAIN * {"14": st.S14, "8": st.S8, "deb": st.SDEB}[v[0]] * speed / 3600 for k, v in st.PASSES.items()}
    return t, train


def main():
    print("### v19-H8 시간 장부 (추정, 4,000행)")
    print("\n## 1. 판독기 칸 (Apack 셀 26 MODELS, infer.py l24_predict: 어댑터마다 test 한 번, gauss > 0이면 마지막 어댑터로 train 2,699행 한 번)")
    ta, tra = readers(1.0)
    tb, trb = readers(0.5)
    w = {"q14v5": "w 3.0, twin 0.35, gauss 0.70", "q8v5": "w 2.0, twin 0.35, gauss 0.44", "ll8v5": "w 1.0, twin 0.35",
         "n14b_clean": "w 2.5(어댑터 0.72/0.28), twin 0.35", "q25_14": "w 1.0, twin 0.35", "deb": "w 1.0"}
    for k, v in st.PASSES.items():
        print(f"  {k:11s} test {v[1]} train {v[2]} | a {ta[k]:.2f}h (train {tra[k]:.3f}h) | b {tb[k]:.2f}h (train {trb[k]:.3f}h) | {w[k]}")
    ra, rb = sum(ta.values()) + 0.15, sum(tb.values()) + 0.15
    print(f"  setup 0.15h 포함 판독기 끝: a {ra:.2f}h / b {rb:.2f}h")
    print(f"  ② train 패스(q14v5 + q8v5) 합: a {tra['q14v5'] + tra['q8v5']:.3f}h / b {trb['q14v5'] + trb['q8v5']:.3f}h")
    fa, fb = N * S_NATIVE_A / 3600, N * S_NATIVE_A * 0.5 / 3600
    print(f"  native Q8 fold 하나(추정): a {fa:.2f}h / b {fb:.2f}h, 5 fold a {5 * fa:.2f}h / b {5 * fb:.2f}h")
    print(f"  GSQ-27B: 시작 마감 {GSQ_START_H:.2f}h, 상한 {GSQ_CAP_H}h, 몫 0.0325 | native: 시작 마감 {NATIVE_START_H:.2f}h, fold 사이 마감 {NATIVE_DL_H}h, 몫 0.40")

    def s10_end(r_end, fold_h, gsq_h):
        t = r_end
        g = 0.0
        if t <= GSQ_START_H:
            g = min(gsq_h, GSQ_CAP_H)
            t += g
        nf = 0
        if t <= NATIVE_START_H:
            while nf < 5 and t <= NATIVE_DL_H:
                t += fold_h
                nf += 1
        return t, g, nf

    print("\n## 2. S10 끝(모형, GSQ 시간은 모름 → 0.5h·1.0h 두 값)")
    for tag, r_end, fh in (("a", ra, fa), ("b", rb, fb)):
        for gh in (0.5, 1.0):
            e, g, nf = s10_end(r_end, fh, gh)
            print(f"  속도 {tag}, GSQ {gh}h: GSQ {'돎' if g else '건너뜀'}, native {nf} fold → S10 끝 {e:.2f}h")

    print("\n## 3. V1 필요 시간(고르기 식, 예비 180 s 포함)")
    for c in (1.0, 0.83, 0.714):
        print(f"  c {c}: 20% {v1_need_s(0.20 * N, c) / 3600:.3f}h, 24.5% {v1_need_s(0.245 * N, c) / 3600:.3f}h, 40% {v1_need_s(0.40 * N, c) / 3600:.3f}h")
    print(f"  27B: 4,000행 {(D27_PREP + N * D27_S_ROW) / 3600:.3f}h, V1 20% 뺀 3,200행 {(D27_PREP + 3200 * D27_S_ROW) / 3600:.3f}h, 꼬리 {TAIL_S:.0f} s")

    print("\n## 4. 장부: S10 끝 × c → 27B 행(V1 밖 3,200행 중) / V1 덮개 (V1 바닥 20% 지킴, 27B 먼저)")
    print("  S10끝h  c     | A′ V1 덮개 | 27B 예산h  27B 행  (V1 밖 3,200 대비) | 뒤 V1 덮개 | 27B 0.76h + V1 20% 9h 안?")
    rows_out = []
    for s10 in (5.2, 6.7, 7.0, 7.17, 7.33):
        for c in (1.0, 0.83, 0.714):
            win = (V1_DEADLINE_H - s10) * 3600
            a_cov = v1_texts(win, c) / N
            n_floor = math.ceil(FLOOR * N)
            budget = win - v1_need_s(n_floor, c) - TAIL_S
            r = min(d27_rows(budget), N - n_floor)
            used = (D27_PREP + r * D27_S_ROW + TAIL_S) if r > 0 else 0.0
            cov = v1_texts(win - used, c) / N
            full = budget >= D27_PREP + N * D27_S_ROW
            print(f"  {s10:5.2f}  {c:5.3f} | {a_cov:9.1%} | {max(budget, 0) / 3600:8.2f}  {r:6d}  ({r / (N - n_floor):5.0%})          | {cov:8.1%} | {'예' if full else '아니오'}")
            rows_out.append((s10, c, a_cov, budget, r, cov, full))

    print("\n## 5. 빼기 후보가 V1 창·27B로 옮겨지는가")
    print("  ① pack(V1_COST 행 비용 × c): V1 20%에 드는 시간 c 1.0 → 0.83이면 −0.20h, → 0.714이면 −0.34h. S10 끝이 어디든 27B로 옮겨짐.")
    print(f"  ② train 패스 미리 세기: S10 −{tra['q14v5'] + tra['q8v5']:.2f}h(a) / −{trb['q14v5'] + trb['q8v5']:.2f}h(b). "
          "native가 마감(7.0h)에 묶이면 native fold가 늘 뿐 S10 끝은 그대로(27B로 안 옮겨짐). 묶이지 않을 때만 27B로.")
    print("  ③ GSQ 빼기: GSQ가 돈 경우만(판독기 끝 ≤ 4.5h) 그 시간(≤ 1.5h)이 빠짐. 속도 a면 A에서도 이미 건너뜀(0h). ②와 같이 native 마감에 묶이면 fold만 늚.")

    print("\n## 6. 한 줄")
    by = {(s, c): (r, cov, full) for s, c, _, _, r, cov, full in rows_out}
    for c in (1.0, 0.83):
        r, cov, full = by[(6.7, c)]
        print(f"  S10 6.7h(설명 글) · c {c}: 27B 4,000행 0.76h + V1 20% {v1_need_s(800, c) / 3600:.2f}h = "
              f"{0.76 + v1_need_s(800, c) / 3600:.2f}h > 남은 {V1_DEADLINE_H - 6.7:.2f}h → 안 듦. 탄력 판: 27B {r}행(V1 밖 {r / 3200:.0%}), V1 {cov:.1%}")
    print("### ledger 끝")


if __name__ == "__main__":
    main()
