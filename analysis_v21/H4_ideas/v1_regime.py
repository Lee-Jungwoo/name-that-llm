"""v21-H4: Av734p20 V1 실효 덮개 모의(추정) — v1_stage.py(payload) 계획 · 다시 계획 · shrink 식 + v19-H7 탐침 노드 실측.

    .venv/bin/python -I analysis_v21/H4_ideas/v1_regime.py > analysis_v21/H4_ideas/logs/v1_regime.log

V1 창 W: A 장부(v20-T design 7.4) 2.10h. 시험 4,000글, 글당 행 154(ledger.py). 상수 = 셀 29 V1_COST(glm689).
노드 셋: (상수) 상수 그대로, (H7) v19-H7 탐침 '없음' 판 실측(고정 = 전체 − Σ계산, 행당 = ready 나눔: 멈춤 포함),
(H7 읽기 C) 멈춤 · 올리기는 고정, 디코드만 행 비례(v19-H7 result 표 (C)와 같은 읽기), (H7+prefetch 가정) 멈춤 없앰(행당 = GPU 사용률 나눔) + 올리기의 50 %를 계산 뒤로 숨김 — 가정이며 실측 아님.
"""
N, RPT, W, RES, CAP = 4000, 154.0, 2.10 * 3600, 180.0, 0.40
C = dict(ff=638.4, rf=0.01172, fg=1325.7, rg=0.019489)
NODES = {
    'constants': dict(ff=638.4, rf=0.01172, fg=1325.7, rg=0.019489),
    'H7 probe node (no pack)': dict(ff=899.4, rf=0.024971, fg=959.0, rg=0.036315),
    'H7 reading C (stalls fixed, decode per row)': dict(ff=899.4 + (726.3 - 0.011700 * 29087), rf=0.011700, fg=959.0 + (1056.3 - 0.023750 * 29087), rg=0.023750),
    'H7 + prefetch (assumed: no stalls, 50% load hidden)': dict(ff=899.4 - 0.5 * 889.7, rf=0.011700, fg=959.0 - 0.5 * 701.9, rg=0.023750),
}


def sim(real, window=W):
    left = window - RES
    n = min(int((left / 1.1 - C['ff'] - C['fg']) / ((C['rf'] + C['rg']) * RPT)), int(CAP * N))
    t_f = real['ff'] + real['rf'] * RPT * n            # Flash reads all planned texts (shrink only on its own budget)
    left_g = left - t_f
    m = min(n, int((left_g / 1.1 - C['fg']) / (C['rg'] * RPT)))      # GLM-5.3 re-plan with the constants
    m_real = min(m, int((left_g - real['fg']) / (real['rg'] * RPT)))  # shrink to what really fits
    return n, t_f, m, max(0, m_real)


for w_h in (2.10, 1.80, 2.40):
    print(f'\n== V1 window {w_h:.2f} h')
    for k, r in NODES.items():
        n, tf, m, mr = sim(r, w_h * 3600)
        print(f'  {k:52s} plan {n:4d} ({n / N:.3f})  Flash {tf:6.0f} s  GLM-5.3 replan {m:4d}  effective {mr:4d} ({mr / N:.3f})')
