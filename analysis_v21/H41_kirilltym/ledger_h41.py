"""v21-H41 9h ledger: kirilltym V27 stage gates (author constants) against our node's S10 time (estimates, no GPU run).

Author constants (read from the notebook files): RUN_LIMIT_S 7.0 h (native deadline), gsq start <= 4.5 h, V1_DEADLINE_H 8.8,
paired_reader STREAM_PLAN 1450 s + FIT_RESERVE 145 s + Flash 1.25 x (638.4 + 0.01172 x sum(n + 29)), TOKEN_LIMIT 184,000,
GLM_POSITIONS_FOR_KIMI 20,000; kimi_apply: seconds = 9 h - 1800 - now, needs >= 3000 (probe) / 4000 (full), stop <= 5000 s;
CLM deadline 9 h - 300 - 600, needs 20 min; duel_apply: seconds = 9 h - 600 - now, needs >= 780, uses <= 1800.
Our inputs (estimates): S10 = 6.7 h (v21-H11 from A's V1 cover 0.243 on the fast node, v21-H8), test ~4,053 rows,
mean read tokens per row ~ 138.6 (H36: 183,796 tokens over ~1,326 rows), Kimi pass 1,800-2,400 s (H35 R76 A8),
CLM 0.25-0.40 h (load 3 min + 0.6 s/text/card, est.), APEX CPU 0.03 h.

    python3 -I analysis_v21/H41_kirilltym/ledger_h41.py
"""
H = 3600.0
TOK_ROW = 183_796 / 1_326          # mean tokens per V1 row (H36 ledger)


def v1_seconds(glm_tokens_main):
    rows = glm_tokens_main / TOK_ROW
    flash = 1.25 * (638.4 + 0.01172 * (glm_tokens_main + 29 * rows))
    return 1450 + 145 + flash


def run(s10_h, kimi_s=2100, clm_h=0.33, apex_h=0.03, kimi_reserve=True):
    t = s10_h * H
    main_tok = 184_000 - (20_000 if kimi_reserve else 0)
    v1 = v1_seconds(main_tok)
    v1_end = min(t + v1, 8.8 * H)
    t = v1_end + apex_h * H
    kimi_left = 9 * H - 1800 - t
    kimi = "full" if kimi_left >= 4000 else ("probe" if kimi_left >= 3000 else "skip")
    if kimi != "skip":
        t += min(kimi_s if kimi == "full" else 0.6 * kimi_s, 5000, kimi_left)
    clm_dead = 9 * H - 900
    clm = "run" if clm_dead - t >= 1200 else "skip"
    if clm == "run":
        t = min(t + clm_h * H, clm_dead)
    atlas_left = 9 * H - 600 - t
    atlas = "run" if atlas_left >= 780 else "skip"
    if atlas == "run":
        t += min(1800, atlas_left)
    return dict(s10_h=s10_h, v1_h=round(v1 / H, 3), v1_end_h=round(v1_end / H, 2), kimi_left_s=int(kimi_left), kimi=kimi,
                clm=clm, atlas=atlas, atlas_left_s=int(atlas_left), end_h=round(t / H, 2))


def main():
    print(f"V1 (INT4 1450 + fit 145 + Flash 512): with Kimi reserve {v1_seconds(164_000):.0f} s = {v1_seconds(164_000)/H:.3f} h, "
          f"without {v1_seconds(184_000):.0f} s = {v1_seconds(184_000)/H:.3f} h")
    for s10 in (5.5, 5.75, 5.9, 6.0, 6.17, 6.3, 6.5, 6.7, 7.0):
        print(run(s10))
    # break-even S10 for each Kimi mode (apex 0.03 h)
    v1 = v1_seconds(164_000) / H
    print(f"Kimi probe needs S10 <= {9 - 0.5 - 3000 / H - 0.03 - v1:.2f} h; full needs S10 <= {9 - 0.5 - 4000 / H - 0.03 - v1:.2f} h (our S10 est. 6.7 h)")
    print("CLM range 0.25 / 0.40 h at S10 6.7:", run(6.7, clm_h=0.25), run(6.7, clm_h=0.40))
    # V31: no Kimi / ATLAS stage, no Kimi GLM reserve; after V1 + APEX only the GPT class LM (deadline 9 h - 15 min, needs 20 min)
    for s10 in (6.7, 7.0):
        t = s10 + v1_seconds(184_000) / H + 0.03
        print(f"V31 at S10 {s10} h: V1 {v1_seconds(184_000) / H:.3f} h ends {t - 0.03:.2f} h, CLM window {(9 - 0.25 - t) * 60:.0f} min (needs 20)")


if __name__ == "__main__":
    main()
