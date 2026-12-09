"""v20-T: 0.73 위 학습 길 — Kaggle T4x2 시간 셈 (CPU 셈만, 모두 추정).

실행: .venv/bin/python analysis_v20/T_train_path/t_budget.py > analysis_v20/T_train_path/logs/t_budget.log
근거 숫자는 design.md 2장 표의 출처 그대로.
"""

import sys  # noqa: E402

# ---- 기준점 (실측·공개 기록) ----
INF_27B_S_PER_ROW = 0.645      # v19-H2 smoke: 27B NF4, 2xT4, 배치 4, 길이순, 첫 배치 뺌
LOAD_27B_H_MEASURED = (16 + 63.5 + 44.5) / 3600   # smoke: 휠 16s + 샤드 순차 복사 63.5s + 올리기 44.5s
LOAD_27B_H_R8 = 1.2 * 15.1 / 15.0                  # R8″ 보수 셈: 15GB당 1.2h

T4_8B18L_S_PER_ROW = 326.3 * 60 / 44984   # v12-H6: Qwen3-8B 앞 18층 fp16 LoRA(attn), T4 1장, 배치 8, max 384

B200_OFFICIAL_ROWS_PER_S = 2699 * 3 / (7.3 * 60)     # Run 6A final: 공식 3 epoch 7.3분 (B200 bf16)
PRO6000_OFFICIAL_ROWS_PER_S = 2159 * 3 / (16.8 * 60)  # Run 6A-closest: 공식 3 epoch 16.8분
PRO6000_CLOSEST_ROWS_PER_S = 10800 / (20.5 * 60)      # closest-first 1 epoch 20.5분


def est_27b_train():
    """27B NF4 QLoRA 학습 초/행 (2xT4 층 나눔 = 한 번에 한 장만 일함). 세 갈래."""
    # E1: 추론 기준점 x (순전파+역전파 3 + checkpointing 다시 셈 1) x 1.3(무작위 순서 패딩·fp32 LoRA·옵티마이저)
    e1 = INF_27B_S_PER_ROW * 4 * 1.3
    # E2: 8B 18층 T4 학습 기준점 x 비임베딩 파라미터 비(25.5B / 3.48B) x 길이 1.02 x nf4 역양자화 1.25 x ckpt 1.33 x 모든 linear LoRA 1.05
    e2 = T4_8B18L_S_PER_ROW * (25.5 / 3.48) * 1.02 * 1.25 * 1.33 * 1.05
    # E3(아래 끝): B200 / T4 bf16 최고 성능 비 35 그대로 (T4 효율이 같다는 낙관)
    e3 = 35 / B200_OFFICIAL_ROWS_PER_S
    return e1, e2, e3


def main():
    e1, e2, e3 = est_27b_train()
    print("== 기준점 ==")
    print(f"27B NF4 추론 {INF_27B_S_PER_ROW} s/row, 올리기 실측 {LOAD_27B_H_MEASURED:.3f} h, R8 보수 {LOAD_27B_H_R8:.2f} h")
    print(f"8B 18층 T4 학습 {T4_8B18L_S_PER_ROW:.3f} s/row")
    print(f"B200 공식 단계 {B200_OFFICIAL_ROWS_PER_S:.1f} rows/s, PRO6000 공식 {PRO6000_OFFICIAL_ROWS_PER_S:.1f}, closest {PRO6000_CLOSEST_ROWS_PER_S:.1f}")
    print("== 27B NF4 QLoRA 2xT4 학습 s/row (추정) ==")
    print(f"E1 추론x4x1.3 = {e1:.2f}  E2 8B 비례 = {e2:.2f}  E3 B200 최고성능비(낙관 아래 끝) = {e3:.2f}")
    print("토론 764822: 2xT4 양자화 27B 35h (데이터 크기 모름; 3만 행이면 4.2 s/row)")
    lo, mid, hi = 2.6, 4.0, 6.0
    print(f"쓰는 띠: 낮음 {lo} / 가운데 {mid} / 높음 {hi} s/row")

    SESSION_STOP_H = 8.3   # 9h 한도 - 0.3 안전 - 올리기·저장·평가 0.4
    EVAL_FOLD0_H = 540 * INF_27B_S_PER_ROW / 3600

    def plan(name, rows, n_eval=0, extra_h=0.0):
        out = []
        for s in (lo, mid, hi):
            train_h = rows * s / 3600
            sessions = max(1, -(-train_h // SESSION_STOP_H))
            ev = n_eval * EVAL_FOLD0_H
            tot_m = train_h + ev + sessions * LOAD_27B_H_MEASURED + extra_h
            tot_c = train_h + ev + sessions * LOAD_27B_H_R8 + extra_h
            out.append((s, train_h, int(sessions), tot_m, tot_c))
        print(f"-- {name}: 학습 행 {rows}")
        for s, th, ns, tm, tc in out:
            print(f"   {s} s/row: 학습 {th:5.2f} h, 세션 {ns}, 합(실측 올리기) {tm:5.2f} h, 합(R8 보수) {tc:5.2f} h")
        return out

    print("== (가) Kaggle 판 ==")
    plan("K1 closest -> 공식 2,699 1 epoch", 2699)
    plan("K1' closest -> 공식 2,699 2 epoch", 2699 * 2)
    pb = plan("K2 P0: closest -> 새 풀 8,000 + 공식 fold1-4 2,159 1 epoch, fold0 평가 x2", 8000 + 2159, n_eval=2)
    fin = plan("K2 끝: 풀 단계 ckpt -> 공식 2,699 1 epoch", 2699)
    print("-- K2 합 (P0 + 끝)")
    for a, b in zip(pb, fin):
        print(f"   {a[0]} s/row: 실측 {a[3] + b[3]:5.2f} h, R8 보수 {a[4] + b[4]:5.2f} h")
    plan("K2 대조(선택): closest -> 공식 fold1-4 1 epoch", 2159, n_eval=1)
    plan("참고: 27B 풀 단계 재현 250k", 250000)

    # Gemma-4-12B 앞 30/48층, max 384: 활성 비임베딩 약 6.9B (추정)
    g = [T4_8B18L_S_PER_ROW * (6.9 / 3.48) * 1.33 * 1.05 * k for k in (0.8, 1.0, 1.4)]
    print(f"== Gemma-4-12B 30층 T4 학습 s/row (추정): {g[0]:.2f} / {g[1]:.2f} / {g[2]:.2f}")
    for rows, nm in ((20000 + 2699 * 2, "stage1.safetensors -> 새 풀 2만 + 공식 2,699 2 epoch"),
                     (70000 + 2699 * 2, "새 풀 7만 + 공식 2 epoch")):
        print(f"   {nm}: " + ", ".join(f"{rows * s / 3600:.1f} h" for s in g))

    # 우리 14B(V17H1): 앞 27/40층, 1 epoch 230,950행(28,869스텝 x 8). A100 8.36h. T4 = A100의 약 5~10배 느림(L4 5.2배, T4 < L4)
    print("== 14B V17H1 + 풀 1 epoch: T4 " + ", ".join(f"{8.36 * k:.0f} h" for k in (5, 7.5, 10)))

    print("== (다) 유료: A100 12단위/h (R35) ==")
    for h in (13, 18):
        print(f"   A100 {h} h/판 -> {h * 12} 단위")
    # K2 크기 판을 A100에서: PRO6000 실측 8.8 rows/s의 약 1/2.5 (A100 bf16 80GB, 추정)
    a100 = PRO6000_CLOSEST_ROWS_PER_S / 2.5
    rows = 8000 + 2159 + 2699
    print(f"   K2 크기({rows}행)를 A100 80GB bf16에서: {rows / a100 / 3600:.2f} h -> {rows / a100 / 3600 * 12:.0f} 단위 (추정)")

    print("== R43 시간 장부 (4,000행, 9h, 27B 전 행 칸) ==")
    v1_fixed, v1_per = 0.65, 5.3
    s10 = 6.7
    d27 = 4000 * INF_27B_S_PER_ROW / 3600 + LOAD_27B_H_MEASURED
    for cut, pack in ((0.0, 1.0), (0.5, 1.0), (0.17, 1.4), (0.0, 1.4)):
        win = 8.8 - (s10 - cut) - d27
        n = max(0.0, (win - v1_fixed) * 3600 / (v1_per / pack))
        print(f"   S10 -{cut:.2f}h, pack x{pack}: 27B {d27:.2f} h, V1 창 {win:.2f} h -> {n:.0f}글 ({n / 4000:.1%})")
    a_win = 8.8 - s10
    print(f"   A(27B 없음): V1 창 {a_win:.2f} h -> {(a_win - v1_fixed) * 3600 / v1_per:.0f}글 ({(a_win - v1_fixed) * 3600 / v1_per / 4000:.1%})")


def measured(r, load_h, infer_s):
    """K0 실측으로 K2 합 다시 셈 (r = 학습 초/행, load_h = 세션 시작 비용, infer_s = 추론 초/행)."""
    stop = 8.3
    ev = 540 * infer_s / 3600
    curve = 4 * 180 * infer_s / 3600
    print(f"== K0 실측: 학습 {r} s/row, 시작 {load_h:.3f} h, 추론 {infer_s} s/row ==")
    for name, rows, extra in (("K2 P0 (풀 8,000 + 공식 fold1-4 2,159) + 곡선 4번 + fold0 평가", 8000 + 2159, ev + curve),
                              ("K2 끝 (공식 2,699 1 epoch)", 2699, 0.0)):
        th = rows * r / 3600
        ns = max(1, -(-(th + extra) // stop))
        print(f"   {name}: 학습 {th:.2f} h + 평가 {extra:.2f} h, 세션 {int(ns)}, 합 {th + extra + ns * load_h:.2f} h "
              f"(R8 보수 {th + extra + ns * LOAD_27B_H_R8:.2f} h)")
    tot = (8000 + 2159 + 2699) * r / 3600 + ev + curve
    ns_all = max(1, -(-((8000 + 2159) * r / 3600 + ev + curve) // stop)) + 1
    print(f"   K2 합: {tot + ns_all * load_h:.2f} h (R8 보수 {tot + ns_all * LOAD_27B_H_R8:.2f} h), 세션 {int(ns_all)}")
    for cap in (22.0, 30.0):
        n = cap * 3600 / r - 2159 - 2699
        print(f"   {cap:.0f} h 안에 드는 새 풀 N ≈ {max(0, n):,.0f}행 (올리기·평가 빼기 전)")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        measured(float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
    else:
        main()
