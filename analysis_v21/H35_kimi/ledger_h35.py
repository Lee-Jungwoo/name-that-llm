"""v21-H35 R43 시간 장부: Av734p20 9h 안에 Kimi INT3 단계를 넣으면 V1 덮개가 얼마나 깎이나 (CPU 셈, 결과 전).

    .venv/bin/python analysis_v21/H35_kimi/ledger_h35.py [--pass_s 1800] > analysis_v21/H35_kimi/logs/ledger.log

근거 숫자(모두 커밋된 기록):
- V1 창 2.10h에 계획 987글(0.247), 1.80h에 782글(0.196) — v21-H4 result 1.6(실효 = 계획, 상수 그대로 노드). 두 점 직선으로 창 → 글 수.
- 덮개 → BA Δ 곡선: v21-H4 result 1.5 (나) A 근사 + SK 열(0 −0.0474, 0.05 −0.0352, 0.10 −0.0192, 0.15 −0.0092, 0.20 −0.0026, 0.246 0).
- Kimi 단계: kimi_stage 한 패스(가중치 1.19 TB 한 번 훑기, 토큰 ≤ 140k) = pass_s(공개 설정 1,800 s; 글 2,400 s), + 준비 120 s(추정),
  probe만(층 0 ~ 69) = pass_s × 70/93. 후보 = A top-3에 kimi: A_w 20.3 %(547/2,699) · 공개 카드 11 % → 시험 4,000글 440 ~ 811글
  (A_w 후보 평균 115단어 → 약 150토큰, 811글 ≈ 122k 토큰 → 한 패스). 행당 1 s는 공개 sec_per_row(패스 안 계산 몫, 추정).
- GLM 기준: GLM-5.3 int4 user-prefix 우도가 같은 행에 필요. A의 V1은 IQ3 · 160토큰 · 빈 user 턴 · GLM 질량 위 행만이라 못 씀
  → 별도 glm_stage 한 번(405 GB, 660 MB/s면 약 615 s + 행당 1 s, 추정) 또는 v21-H36(GLM int4로 V1 바꾸기)이 같은 패스에서 냄.
"""
import argparse
import numpy as np

CURVE = [(0.0, -0.0474), (0.05, -0.0352), (0.10, -0.0192), (0.15, -0.0092), (0.20, -0.0026), (0.246, 0.0), (0.30, 0.0004), (0.40, 0.0015)]
N_TEST, W0, R0, W1, R1 = 4000, 2.10, 987, 1.80, 782
SLOPE = (R0 - R1) / (W0 - W1)


def rows(win):
    return max(0.0, R0 + (win - W0) * SLOPE)


def dba(cover):
    x, yv = zip(*CURVE)
    return float(np.interp(cover, x, yv))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pass_s', type=float, default=1800.0); a = ap.parse_args()
    P = a.pass_s; SETUP = 120.0
    print(f'V1 창 → 글: {SLOPE:.0f} 글/h, 2.10h {rows(2.10):.0f}글 (0.247), 0으로 가는 창 {W0 - R0 / SLOPE:.2f}h; Kimi 패스 {P:.0f} s')
    print('| 판 | Kimi 단계 | GLM 기준 | 들어가는 시간 | V1 창 | V1 글 | 덮개 | 덮개 Δ(곡선) | R43(≥ 20 %) |')
    print('|---|---|---|---|---|---|---|---|---|')
    out = []
    for nk, frac in ((440, '11 %'), (811, 'A_w 20.3 %')):
        for name, kimi_s, glm_s, note in (
                ('L1 전체 우도 + GLM 따로', SETUP + P + nk * 1.0, 615 + nk * 1.0, 'glm_stage 따로'),
                ('L2 전체 우도, GLM 기준 없음', SETUP + P + nk * 1.0, 0.0, '없음(공개 AUC 0.56)'),
                ('L3 L69 probe만', SETUP + P * 70 / 93, 0.0, '필요 없음')):
            h = (kimi_s + glm_s) / 3600; win = W0 - h; r = rows(win); cov = r / N_TEST; d = dba(cov)
            out.append((name, nk, h, cov, d))
            print(f'| {name} (후보 {nk}글, {frac}) | {kimi_s:.0f} s | {note} {glm_s:.0f} s | {h:.2f}h | {win:.2f}h | {r:.0f} | {cov:.3f} | {d:+.4f} | {"OK" if cov >= 0.20 else "**안 됨**"} |')
    free_h = (R0 - 0.20 * N_TEST) / SLOPE
    print(f'덮개 20 %를 지키며 V1에서 뺄 수 있는 시간: {free_h:.3f}h = {free_h * 3600:.0f} s (창 {W0 - free_h:.2f}h까지) — Kimi 한 패스 {P:.0f} s보다 짧음: {free_h * 3600 < P}')
    print('L4 v21-H36(GLM int4 V1) 위: H36이 V1을 덮개 ≥ 0.247로 지키며 X h를 비우면, Kimi(L1에서 GLM 따로 몫 빼고 후보 행을 H36 GLM 패스에 더함, 행당 1 s) '
          f'= {(SETUP + P + 811) / 3600:.2f}h + GLM 행 {811 / 3600:.2f}h ≤ X 일 때만 덮개 손실 0. X는 H36 결과로 정함.')
    # 덧붙임(결과 전, S1 06:2x): B안 = v21-H36 INT4 V1 + Kimi. H36 장부(result.md 3장): V1 1.564h = 5,630 s, 덮개 0.3272(1,326글),
    # GLM INT4 한 패스 1,450 s(184k 토큰) + Flash IQ3 512토큰 1.25 × (638.4 + 0.01172 × Σ토큰), 남는 시간 약 0.54h.
    # Flash 글당 = 1.25 × 0.01172 × (139 + 29 prefix) ≈ 2.46 s → V1(c) = 5,630 − 2.46 × 4,000 × (0.3272 − c). 창 7,560 s(2.10h).
    WIN, T36, C36, PER = 7560.0, 5630.0, 0.3272, 1.25 * 0.01172 * (139 + 29)
    def c_for(k_s):
        return C36 - max(0.0, k_s - (WIN - T36)) / (PER * N_TEST)
    print(f'\nB안 (H36 INT4 V1 위, 남는 {WIN - T36:.0f} s, Flash 글당 {PER:.2f} s): 덮개는 H36 곡선(0.243 +0.0067 · 0.3272 +0.0071 vs IQ3-A@0.243)로, 0.243 아래는 H4 곡선 모양으로 셈')
    print('| B판 | Kimi 몫 | GLM 기준 몫 | 합 | INT4 V1 덮개 | R43 |')
    print('|---|---|---|---|---|---|')
    for nk in (440, 811):
        for name, k_s, g_s in (('B1 Kimi 전체 + GLM 기준(H36 GLM 패스에 후보 행 더함, 1.09 s/행)', SETUP + P + nk, 1.09 * nk),
                               ('B1′ 같음, GLM 둘째 패스 1,450 s', SETUP + P + nk, 1450.0),
                               ('B2 L69 probe만', SETUP + P * 70 / 93, 0.0),
                               ('B3 Kimi 전체, GLM 기준 없음', SETUP + P + nk, 0.0)):
            c = c_for(k_s + g_s)
            print(f'| {name} (후보 {nk}) | {k_s:.0f} s | {g_s:.0f} s | {k_s + g_s:.0f} s | {c:.3f} | {"OK" if c >= 0.20 else "**안 됨**"} |')
    print('B안 입력 수: H36 판 53(죽은 입력 ≥ 3 빼기 전) + Kimi 8 instance = 61 → 죽은 입력 ≥ 11개를 빼야 50.')
    # 덧붙임 2(결과 전, S1 06:5x, R1 2차 0650 카드 ③ · ④):
    # ③ Flash도 INT4 스트림(rameshln/ntl-glm53-flash-int4-store 172GB, MIT): Flash 4,035 s → 600 ~ 800 s(카드 추정, 우리 실측 아님).
    #    V1 = 5,630 − 4,035 + T_flash(덮개 0.3272 그대로). ④ Moonlight-16B-A3B(MIT) NF4 한 장 기준 LM: 올리기 약 200 s(추정) + 행당 0.2 s(카드 추정),
    #    후보 행만(M) 또는 4,000행 전부(M-all, 후보 고르기에도 씀) — GLM 기준 대신.
    print('\nB안+③(Flash INT4) · ④(Moonlight 기준): 덮개는 0.3272에서 Flash 글당 몫으로 깎음')
    print('| 판 | Kimi 몫 | 기준 몫 | 합 | 남는 시간(H36 / H36+③ 600 · 800 s) | INT4 V1 덮개(H36 / +③ 600 / +③ 800) | R43 |')
    print('|---|---|---|---|---|---|---|')
    for nk in (440, 811):
        for name, k_s, g_s in (('B1 Kimi + GLM 기준(GLM 패스에 더함)', SETUP + P + nk, 1.09 * nk),
                               ('B1′ Kimi + GLM 둘째 패스', SETUP + P + nk, 1450.0),
                               ('M Kimi + Moonlight 기준(후보 행만)', SETUP + P + nk, 200 + 0.2 * nk),
                               ('M-all Kimi + Moonlight 4,000행', SETUP + P + nk, 200 + 0.2 * N_TEST)):
            tot = k_s + g_s; cs = []; lefts = []
            for tf in (None, 600.0, 800.0):
                v1 = T36 if tf is None else T36 - 4035 + tf
                per = PER if tf is None else tf / (C36 * N_TEST)
                left = WIN - v1; lefts.append(left)
                cs.append(C36 - max(0.0, tot - left) / (per * N_TEST))
            ok = ['OK' if c >= 0.20 else '안 됨' for c in cs]
            print(f'| {name} (후보 {nk}) | {k_s:.0f} s | {g_s:.0f} s | {tot:.0f} s | {lefts[0]:.0f} / {lefts[1]:.0f} / {lefts[2]:.0f} s | '
                  f'{max(cs[0], 0):.3f} / {max(cs[1], 0):.3f} / {max(cs[2], 0):.3f} | {" / ".join(ok)} |')
    print('③ 입력: + Flash INT4 3 − Flash IQ3 조각 1 = +2 → 63; ④ +1. Moonlight 신호는 H35 P0에 없음(train Moonlight 특징 따로 필요).')
    # 덧붙임 3(결과 전, S1 07:1x, R1 agy 0652 R1B-01): B안 = GLM+Flash 둘 다 INT4(V1 2.10h → 0.60h = 2,160 s, 덮개 0.3272 가정, 글당 2,160/1,326 s)
    # + Kimi + q38r 늦은 칸(v21-H37 design: P0 상한 올리기 + 1,000행 ≤ 0.44h = 1,584 s로 셈, 추정).
    V1C, Q38 = 2160.0, 1584.0; perc = V1C / (C36 * N_TEST)
    print(f'\nB안 최종 꼴 "GLM+Flash INT4 + Kimi (+ q38r)": V1 {V1C:.0f} s, 남는 {WIN - V1C:.0f} s, q38r {Q38:.0f} s, V1 글당 {perc:.2f} s')
    print('| 판 | Kimi+기준 몫 | + q38r | 합 | 덮개 | R43 |')
    print('|---|---|---|---|---|---|')
    for nk in (440, 811):
        for name, k_s, g_s in (('B1 Kimi + GLM 기준(GLM 패스에 더함)', SETUP + P + nk, 1.09 * nk), ('B1′ GLM 둘째 패스', SETUP + P + nk, 1450.0),
                               ('M Moonlight 후보만', SETUP + P + nk, 200 + 0.2 * nk), ('B2 probe만', SETUP + P * 70 / 93, 0.0)):
            for q in (0.0, Q38):
                tot = k_s + g_s + q; c = C36 - max(0.0, tot - (WIN - V1C)) / (perc * N_TEST)
                print(f'| {name} (후보 {nk}){" + q38r" if q else ""} | {k_s + g_s:.0f} s | {q:.0f} s | {tot:.0f} s | {max(c, 0):.3f} | {"OK" if c >= 0.20 else "안 됨"} |')
    print('LEDGER_DONE')


if __name__ == '__main__':
    main()
