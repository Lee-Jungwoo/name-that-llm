"""실험 14-H40 P0 (design.md 3.3, 4.1~4.4, 5장 R1·R2(SK)·R4·R5·R6·R7). CPU만.

1. 입력: h24lib.load_all() (v11 G, BL, bh(분기 온도 적용 log-softmax), y, fold, train). SK = sinkhorn_balance(G) (묶음 없음, 2,699행).
2. 재현 점검: R1(v11 M1/게이트 뒤/SK), R7(1.3 미리 센 값), R5(노트북 코드에서 다시 뽑은 규칙·표지·상수, 다르면 기록하고 노트북 값),
   R6(V31 블록 exec 참조 구현 = h40lib BAY_WA λ1, T_full, SK lp), R2(SK: 모든 후보 ZERO면 군 예측 = BASE, INV ε 1·BAY λ 0이면 lp′ = lp),
   R4(fold f의 y를 섞어도(seed 100 + f) T_f·T_{f,g}·고른 c_f가 같음, SEL·INV·BAY).
3. P0-0 표(4.1) → out/v14/H40/p00_counts.csv, P0-1 분기별 위반(4.2), n-gram 벡터라이저 설정 확인.
4. 3.3 nested 선택 → out/v14/H40/sel.json (fold별 후보 22개 BA_in·Δ_in·고른 값, c_full, c_full 금지 칸 표).
5. 4.3 SK 표(군 7개), 건드리는 행, 오탐률, 라벨별 recall Δ, 바뀐 행 상위 10.
6. 4.4 표지 비율 train / 대리 / 풀 → rates.csv, r_core, 바깥 오탐률, H41 대리 로짓 참고값(있을 때만).
판정 숫자는 out/v14/H40/p0.json. --selftest는 2번(R1·R2·R4·R5·R6·R7)만 하고 끝냅니다(파일은 out/v14/H40/selftest/).

사용: .venv/bin/python -I -W ignore analysis_v14/H40_typo/h40_p0.py [--selftest]
"""
import argparse
import ast
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h40lib import (ARMS, CANDS, G5_ALLOWED, GROUPS, I_APOS, K, L2I, LABELS, M_CORE, M_SETS, MARK_NAMES, MARKS_WA, NB_R1,  # noqa: E402
                    NB_WA, NM, OUT, PRECOUNT, R1_RULES, R1_SPACED_OK, ROOT, SINKHORN, V31_CONST, ZERO, Selector, Table, Universe,
                    apply_one, apply_rows, arm_lps, bas, cfam, cname, fold_tables, load_all, marker_matrix, sinkhorn_balance)

ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
SELF = args.selftest
SUB = OUT / "selftest" if SELF else OUT
DONE, FAIL = "### H40 P0 끝", "### H40 P0 실패"
T0 = time.time()
TOL = 0.0005
R1_REF = dict(M1=0.6342, gate=0.6420, SK=0.6446)
PROXY = ROOT / "out/v14/H41/proxy/h41_proxy.parquet"
POOL = ROOT / "data/open-pool/ntl_open_pool.parquet"
NB_V10 = ROOT / "name_that_llm_v10.ipynb"


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def fail(msg):
    log(f"{FAIL}: {msg}")
    sys.exit(2)


def nb_cells(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


# ---------------------------------------------------------------- R5: 노트북 코드에서 다시 뽑기
def extract_nb():
    """반환: dict(r1_spaced, r1_curly_chars, r1_no_curly, r1_no_gemini, audit_spaced_ok, guards [(표지, 허용 집합)], marks [37], const {}, v31_src)."""
    r1 = nb_cells(NB_R1)
    c33, c8 = r1[33], r1[8]
    ns = dict(np=np, labels=list(LABELS))
    for nm in ("_SPACED_ALLOWED", "_SPACED_FORBIDDEN", "_NO_CURLY", "_NO_GEMINI"):
        line = next(l.strip() for l in c33.splitlines() if l.strip().startswith(nm + " ="))
        exec(line, ns)
    curly = ast.literal_eval(re.search(r"_has_curly = any\(c in _t for c in (\(.*?\))\)", c33).group(1))
    spaced = ast.literal_eval(re.search(r"_has_spaced = (.*?) in _t", c33).group(1))
    em = ast.literal_eval(re.search(r"_has_em = (.*?) in _t", c33).group(1))
    audit_ok = ast.literal_eval(re.search(r"_spaced_ok = (\{.*?\})", c8).group(1))
    wa = nb_cells(NB_WA)[4]
    g0 = wa.index("GUARDS = [")
    g1 = wa.index("tot = sum(LP.values())", g0)
    gns = dict(LABELS=list(LABELS))
    exec(wa[g0:g1], gns)
    v0 = wa.index("    _marks = [")
    v1 = wa.index("    _safe_logits = _raw + _gate[:, None] * _evidence", v0)
    v31 = "\n".join(l[4:] for l in wa[v0:v1 + len("    _safe_logits = _raw + _gate[:, None] * _evidence")].splitlines())
    mns = {}
    exec(next(l for l in v31.splitlines() if l.startswith("_marks = [")), mns)

    def num(pat):
        m = re.search(pat, v31)
        return tuple(float(x) for x in m.groups()) if m else None
    const = dict(kappa=num(r"_kappa = ([\d.]+)"), rate=num(r"_rate = np\.clip\(_rate, ([\d.]+), ([\d.]+)\)"),
                 fw=num(r"_fw = np\.clip\(_fw, ([\d.]+), ([\d.]+)\)"), ev_mult=num(r"np\.clip\(([\d.]+) \* _evidence"),
                 ev_clip=num(r"-([\d.]+), ([\d.]+)\)\n_raw"), conf=num(r"\(([\d.]+) - _margin\) / ([\d.]+)"),
                 len=num(r"/ ([\d.]+)\), ([\d.]+), 1\.0\)\n_active"), cov=num(r"\+ 1\.0\) / ([\d.]+)\), ([\d.]+), 1\.0\)"))
    return dict(r1_spaced_str=spaced, r1_em_str=em, r1_curly_chars=curly, r1_spaced=set(ns["_SPACED_ALLOWED"]),
                r1_no_curly=np.asarray(ns["_NO_CURLY"]), r1_no_gemini=np.asarray(ns["_NO_GEMINI"]), audit_spaced_ok=set(audit_ok),
                guards=[(m, set(a)) for m, a in gns["GUARDS"]], marks=list(mns["_marks"]), const=const, v31_src=v31)


def r6_reference(v31_src, train_text, train_y, test_text, raw):
    """V31 블록(노트북 코드 그대로)을 exec한 참조 구현. 반환 _safe_logits."""
    import scipy.special as _v38sp
    ns = dict(np=np, re=re, _v38sp=_v38sp, LABELS=list(LABELS), y=np.asarray(train_y),
              train=pd.DataFrame(dict(text=train_text)), test=pd.DataFrame(dict(text=test_text)), _v38_before_hard=raw.copy())
    exec(compile(v31_src, "<V31 블록>", "exec"), ns)
    return ns["_safe_logits"]


def main():
    log(f"== 0. 입력 {el()}{' — SELFTEST (R1·R2·R4·R5·R6·R7만)' if SELF else ''}")
    X = load_all()
    G, BL, y, fold, train, bh = X["G"], X["BL"], X["y"], X["fold"], X["train"], X["bh"]
    PROMPT = train.prompt_id.values
    TEXT = train.text.fillna("").astype(str).values
    N = len(y)
    U = Universe(TEXT, "train")
    T, TI, TF = fold_tables(U.X, y, fold)
    TL = [T[f] for f in range(5)]
    SK = sinkhorn_balance(G, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"])
    ALL = np.arange(N)
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(PROMPT))}개 | 표지 {NM}개 | 후보 {len(CANDS)}개 | 군 {ARMS}")
    log(f"  분기 온도 (bh.T): {bh.T}")

    prompts = np.unique(PROMPT)
    rows_of = {p: np.where(PROMPT == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)]
    folds = [np.where(fold == k)[0] for k in range(5)]

    def paired(pb, pa):  # h31_eval.py paired와 같음 (h19_eval.py·h29_p0.py와 같은 함수)
        d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT])
        fd = [bas(y[b], pb[b]) - bas(y[b], pa[b]) for b in folds]
        ch = pb != pa
        oka = pa == y
        return dict(v=bas(y, pb) - bas(y, pa), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                    p=float(np.mean(d > 0)), fd=[float(x) for x in fd], npos=int(sum(x > 0 for x in fd)),
                    chg=int(ch.sum()), fix=int((ch & (pb == y) & ~oka).sum()), brk=int((ch & oka & (pb != y)).sum()))

    # ------------------------------------------------------------ 1. 재현 점검
    log(f"\n== 1. 재현 점검 (design 5장) {el()}")
    r1v = dict(M1=bas(y, BL.argmax(1)), gate=bas(y, G.argmax(1)), SK=bas(y, SK.argmax(1)))
    r1 = all(abs(r1v[k] - v) <= TOL for k, v in R1_REF.items())
    log(f"  R1 v11 M1 / 게이트 뒤 / SK: {r1v['M1']:.4f} / {r1v['gate']:.4f} / {r1v['SK']:.4f} "
        f"(기대 {R1_REF['M1']} / {R1_REF['gate']} / {R1_REF['SK']} ± {TOL}) -> {'맞음' if r1 else '틀림'}")

    # R7
    got7 = []
    for m, want in PRECOUNT:
        cnt = int(U.X[:, I_APOS].sum()) if m == "'" else int(U.X[:, MARKS_WA.index(m)].sum())
        got7.append((m, cnt, want))
    r7 = all(g == w for _, g, w in got7)
    log("  R7 train 전체 표지 행 수 (1.3): " + ", ".join(f"{m!r} {g}{'' if g == w else f' (기대 {w})'}" for m, g, w in got7)
        + f" -> {'맞음' if r7 else '틀림'}")

    # R5
    E = extract_nb()
    r5_items = []
    r5_items.append(("R1 spaced 표지", E["r1_spaced_str"] == ' — '))
    r5_items.append(("R1 em 표지", E["r1_em_str"] == '—'))
    r5_items.append(("R1 curly 문자", tuple(E["r1_curly_chars"]) == ('’', '‘', '“', '”')))
    r5_items.append(("R1 spaced 허용 4", E["r1_spaced"] == R1_SPACED_OK))
    r5_items.append(("R1 셀 8 감사 spaced 허용", E["audit_spaced_ok"] == R1_SPACED_OK))
    r5_items.append(("R1 curly 금지(claude·glm)", np.array_equal(E["r1_no_curly"], R1_RULES[1][2])))
    r5_items.append(("R1 em 금지(gemini)", np.array_equal(E["r1_no_gemini"], R1_RULES[2][2])))
    r5_items.append(("GUARDS 5개 (표지·허용 집합)", [(m, a) for m, a in E["guards"]] == [(m, a) for m, a in G5_ALLOWED]))
    r5_items.append(("V31 표지 37개", E["marks"] == MARKS_WA))
    c = E["const"]
    want_c = dict(kappa=(V31_CONST["kappa"],), rate=(V31_CONST["rate_lo"], V31_CONST["rate_hi"]), fw=(V31_CONST["fw_lo"], V31_CONST["fw_hi"]),
                  ev_mult=(V31_CONST["ev_mult"],), ev_clip=(V31_CONST["ev_clip"], V31_CONST["ev_clip"]), conf=(V31_CONST["conf"], V31_CONST["conf"]),
                  len=(V31_CONST["len_div"], V31_CONST["len_lo"]), cov=(V31_CONST["cov_div"], V31_CONST["cov_lo"]))
    for k, w in want_c.items():
        r5_items.append((f"V31 상수 {k} {c[k]}", c[k] == w))
    r5 = all(v for _, v in r5_items)
    log("  R5 1.2 규칙 옮김 (노트북 코드에서 다시 뽑음): " + "; ".join(f"{n} {'같음' if v else '다름'}" for n, v in r5_items)
        + f" -> {'같음' if r5 else '다름 (기록하고 노트북 값을 씀)'}")
    if not r5:
        log("  R5 다름 내용: " + json.dumps(dict(guards=[(m, sorted(a)) for m, a in E["guards"]], marks=E["marks"], const=E["const"]),
                                         ensure_ascii=False))
        fail("R5 다름: h40lib 상수가 노트북과 달라 노트북 값으로 고친 뒤 다시 실행해야 함")

    # R6
    ref = r6_reference(E["v31_src"], TEXT, y, TEXT, SK)
    mine = apply_one(("BAY_WA", 1.0), SK, U, ALL, TF)
    r6d = float(np.abs(ref - mine).max())
    r6 = r6d <= 1e-9
    log(f"  R6 BAY_WA(λ1, T_full, SK lp 2,699행) vs 노트북 V31 블록 exec: max|lp′ 차이| {r6d:.3g} (기준 ≤ 1e-9), "
        f"바뀐 argmax 다른 지문 {int((ref.argmax(1) != mine.argmax(1)).sum())}개 | 참조의 pre→post 바뀐 지문 "
        f"{int((ref.argmax(1) != SK.argmax(1)).sum())}개 -> {'맞음' if r6 else '틀림'}")

    # R2 (SK)
    zp = {g: [ZERO] * 5 for g in GROUPS}
    L0 = arm_lps(SK, G, ALL, U, ALL, fold, TL, zp, selftest=True)
    nz = {a: int((L0[a].argmax(1) != SK.argmax(1)).sum()) for a in ARMS}
    dv = {a: float(np.abs(L0[a] - SK).max()) for a in ARMS}
    inv1 = max(float(np.abs(apply_rows([("INV", c[1], c[2], 1.0)] * 5, SK, U, ALL, fold, TL) - SK).max()) for c in CANDS if c[0] == "INV")
    bay0 = max(float(np.abs(apply_rows([(k, 0.0)] * 5, SK, U, ALL, fold, TL) - SK).max()) for k in ("BAY_WA", "BAY_L"))
    r2 = all(v == 0 for v in nz.values()) and max(dv.values()) <= 1e-12 and inv1 <= 1e-12 and bay0 <= 1e-12
    log(f"  R2 (SK 경로) 모든 c = ZERO, WA1 λ0, INV_R1fix ε1: 군별 BASE와 다른 지문 {nz} | max|lp′ − lp| "
        + ", ".join(f"{a} {v:.3g}" for a, v in dv.items()) + f" | INV 12개 ε 1: max|lp′ − lp| {inv1:.3g} | BAY_WA·BAY_L λ 0: {bay0:.3g} "
        f"(기준 0개, ≤ 1e-12) -> {'맞음' if r2 else '틀림'}")

    # 선택 + R4
    sel = Selector(SK, y, fold, U, T, TI)
    picks, tabs, c_full, ba_full = sel.select()
    r4_rows = []
    for f in range(5):
        yp = y.copy()
        r = np.where(fold == f)[0]
        yp[r] = np.random.default_rng(100 + f).permutation(y[r])
        Tp, TIp, _ = fold_tables(U.X, yp, fold)
        same_t = Tp[f].same(T[f]) and all(TIp[(f, g)].same(TI[(f, g)]) for g in range(5) if g != f)
        selp = Selector(SK, yp, fold, U, Tp, TIp)
        bap = selp.ba_in(f)
        same_c = all(Selector.pick(bap, g) == picks[g][f] for g in GROUPS)
        moved = int((yp[r] != y[r]).sum())
        r4_rows.append((f, moved, same_t, same_c, float(np.abs(bap - tabs[f]).max())))
    r4 = all(a and b for _, _, a, b, _ in r4_rows)
    log("  R4 누수 (fold f의 y를 섞음, seed 100 + f): " + "; ".join(
        f"f{f}: 섞인 행 {mv}, T_f·T_(f,g) 같음 {st}, c_f(SEL·INV·BAY) 같음 {sc}, BA_in 최대 차이 {d:.3g}" for f, mv, st, sc, d in r4_rows)
        + f" -> {'맞음' if r4 else '틀림'}")
    log(f"  재현 점검 요약: R1 {tf(r1)}, R2(SK) {tf(r2)}, R4 {tf(r4)}, R5 {tf(r5)}, R6 {tf(r6)}, R7 {tf(r7)}")
    if not (r1 and r2 and r4 and r6 and r7):
        fail(f"재현 점검 어긋남 (R1 {tf(r1)}, R2 {tf(r2)}, R4 {tf(r4)}, R6 {tf(r6)}, R7 {tf(r7)})")
    RCHK = dict(R1=r1v, R2_SK=dict(nz=nz, inv1=inv1, bay0=bay0), R4=r4_rows, R5=r5, R6=r6d, R7=got7)
    if SELF:
        SUB.mkdir(parents=True, exist_ok=True)
        log(f"{DONE} {el()}")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    # ------------------------------------------------------------ 2. P0-0 표 (4.1)
    log(f"\n== 2. P0-0 표 (design 4.1): 표지 40개 × 18라벨 출현 행 수 (train 전체) {el()}")
    TFc = TF.c
    dfc = pd.DataFrame(TFc, columns=LABELS)
    dfc.insert(0, "marker", MARK_NAMES)
    dfc["total"] = TFc.sum(1)
    dfc["zero_cells"] = (TFc == 0).sum(1)
    dfc["zero_cells_emin5"] = TF.forb(5).sum(1)
    dfc["zero_cells_emin0"] = TF.forb(0).sum(1)
    for f in range(5):
        dfc[f"zero_T{f}"] = (T[f].c == 0).sum(1)
    zf = np.stack([T[f].c == 0 for f in range(5)])          # (5, 40, 18)
    varies = zf.any(0) & ~zf.all(0)
    dfc["zero_varies_by_fold"] = varies.sum(1)
    nrow = pd.DataFrame([["n_k"] + list(TF.n) + [TF.N] + [""] * (len(dfc.columns) - K - 2)], columns=dfc.columns)
    pd.concat([dfc, nrow], ignore_index=True).to_csv(OUT / "p00_counts.csv", index=False)
    log(f"  표: {OUT / 'p00_counts.csv'}")
    log(f"  라벨별 n_k: " + ", ".join(f"{LABELS[k]} {TF.n[k]}" for k in range(K)))
    log("  | 표지 | 합계 | 0인 칸 | e_min 5 금지 칸 | e_min 0 금지 칸 | fold마다 달라지는 0인 칸 | 0인 라벨 (e_min 5 금지면 *) |")
    for m in range(NM):
        zl = [f"{LABELS[k]}{'*' if TF.forb(5)[m, k] else ''}" for k in range(K) if TFc[m, k] == 0]
        log(f"  | {MARK_NAMES[m]} | {TFc[m].sum()} | {(TFc[m] == 0).sum()} | {TF.forb(5)[m].sum()} | {TF.forb(0)[m].sum()} | "
            f"{varies[m].sum()} | {', '.join(zl) if len(zl) < 18 else '(모두)'} |")
    log(f"  합계: 0인 칸 {(TFc == 0).sum()} / {NM * K}, e_min 5 금지 칸 {TF.forb(5).sum()}, e_min 0 금지 칸 {TF.forb(0).sum()} | "
        f"fold 표 T_0..T_4 0인 칸 " + " / ".join(str(int((T[f].c == 0).sum())) for f in range(5))
        + f", e_min 5 금지 칸 " + " / ".join(str(int(T[f].forb(5).sum())) for f in range(5))
        + f" | fold마다 달라지는 0인 칸 {int(varies.sum())}개")
    # 규칙 감사
    log("  규칙 감사 (train 전체, 표지가 있는데 라벨이 금지 집합인 행; R1 셀 8 _audit 정의 + GUARDS):")
    audit = {}
    lab = np.asarray(train.model.values)
    for nm, j, forb in R1_RULES:
        has = U.X[:, j]
        v = int((has & forb[y]).sum())
        audit[f"R1 {nm}"] = (int(has.sum()), v)
        log(f"    R1 {nm}: 표지 있는 행 {int(has.sum())}, 위반 {v}")
    has_em, has_cu = U.X[:, R1_RULES[2][1]], U.X[:, R1_RULES[1][1]]
    log(f"    (R1 셀 8 참고) Em-dash + Curly overlap {int((has_em & has_cu).sum())}")
    for m, allowed in G5_ALLOWED:
        has = U.X[:, MARKS_WA.index(m)]
        v = int((has & ~np.isin(lab, list(allowed))).sum())
        audit[f"GUARD {m!r}"] = (int(has.sum()), v)
        log(f"    GUARD {m!r} (허용 {len(allowed)}): 표지 있는 행 {int(has.sum())}, 위반 {v}")

    # ------------------------------------------------------------ 3. P0-1 (4.2)
    log(f"\n== 3. P0-1 분기별 위반 (design 4.2): 규칙 2개(fold 표), 걸린 행 = F_i가 비지 않음 {el()}")
    SC = dict(ngram=bh.L["ng"], LoRA=bh.L["lora"], DeBERTa_H4=bh.L["deb"], BL=BL, G=G, SK=SK)
    from h40lib import sp_softmax
    P01 = {}
    for M, e in (("M_R1", 0), ("M_ALL", 5)):
        F = np.zeros((N, K), bool)
        for f in range(5):
            r = folds[f]
            F[r] = U.F(T[f], M, e, r)
        hit = F.any(1)
        full = F.all(1)
        yin = F[ALL, y]
        log(f"  [INV({M}, e_min {e})] 걸린 행 {int(hit.sum())} / {N} ({hit.mean():.4f}), 그중 18라벨 전부 금지 {int(full.sum())}, "
            f"참 라벨이 금지인 행(규칙 오탐) {int((hit & yin).sum())} ({(hit & yin).sum() / max(hit.sum(), 1):.4f})")
        log("    | 점수 | 위반 수 (argmax ∈ F) | 그중 참 라벨도 F | 금지 질량 평균 | 걸린 행 정확도 |")
        P01[f"{M}_e{e}"] = dict(hit=int(hit.sum()), full=int(full.sum()), fp=int((hit & yin).sum()), scores={})
        for sn, S in SC.items():
            am = S.argmax(1)
            viol = hit & F[ALL, am]
            vf = viol & yin
            mass = float((sp_softmax(S[hit], axis=1) * F[hit]).sum(1).mean()) if hit.any() else float("nan")
            acc = float((am[hit] == y[hit]).mean()) if hit.any() else float("nan")
            P01[f"{M}_e{e}"]["scores"][sn] = dict(viol=int(viol.sum()), viol_fp=int(vf.sum()), mass=mass, acc=acc)
            log(f"    | {sn} | {int(viol.sum())} | {int(vf.sum())} | {mass:.4f} | {acc:.4f} |")
    # n-gram 벡터라이저 설정
    log("  n-gram 벡터라이저 (v10 노트북 셀 16, v8 n-gram): 적합된 벡터라이저가 없어 같은 설정으로 train 전체(2,699행)에 맞춰 확인")
    c16 = nb_cells(NB_V10)[16]
    tree = ast.parse(c16)
    keep = [n for n in tree.body if (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("FUNCTION_WORDS", "VIEWS"))
            or (isinstance(n, ast.FunctionDef) and n.name in ("to_shape", "to_function"))]
    vns = dict(re=re)
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<cell16>", "exec"), vns)
    common_kw = re.search(r"TfidfVectorizer\((lowercase=False, sublinear_tf=True, min_df=2, dtype=np\.float32), \*\*opts\)", c16)
    log(f"    공통 인자 (MultiViewVectorizer): {common_kw.group(1) if common_kw else '찾지 못함'} | 문체 블록 27개에 —, ' — ', –, ’, ', “+”, \" 100단어당 개수 포함 (stylo_feats)")
    from sklearn.feature_extraction.text import TfidfVectorizer
    CH = [' — ', '—', '’', '“', '"', '–']
    NGV = {}
    for name, fn, opts, w in vns["VIEWS"]:
        v = TfidfVectorizer(lowercase=False, sublinear_tf=True, min_df=2, dtype=np.float32, **opts)
        docs = [fn(t) for t in TEXT] if fn else list(TEXT)
        v.fit(docs)
        voc = list(v.vocabulary_)
        cnts = {ch: sum(ch in f for f in voc) for ch in CH}
        NGV[name] = cnts
        log(f"    view {name}: analyzer {v.analyzer}, ngram_range {v.ngram_range}, lowercase {v.lowercase}, strip_accents {v.strip_accents}, "
            f"token_pattern {v.token_pattern if v.analyzer == 'word' else '(char: 쓰지 않음)'!r}, max_features {v.max_features}, 가중 {w} | "
            f"어휘 {len(voc)} | 문자를 포함한 n-gram 수: " + ", ".join(f"{ch!r} {n}" for ch, n in cnts.items()))
    log("    살아남는가 (어떤 view든 그 문자를 포함한 n-gram이 있음): " + ", ".join(
        f"{ch!r} {'예' if any(NGV[v][ch] > 0 for v in NGV) else '아니오'}" for ch in CH))

    # ------------------------------------------------------------ 4. 선택 (3.3)
    log(f"\n== 4. nested 선택 (design 3.3): 안쪽 BA_in(c) = 안쪽 4 fold(T_(f,g))의 SK 예측 이어 붙인 BA, Δ_in = BA_in(c) − BA_in(ZERO) {el()}")
    log("  | 후보 | " + " | ".join(f"f{f} BA_in (Δ_in)" for f in range(5)) + " | 전체 OOF BA (Δ) |")
    for i, cd in enumerate(CANDS):
        log(f"  | {i:2d} {cname(cd)} | " + " | ".join(f"{tabs[f][i]:.4f} ({tabs[f][i] - tabs[f][0]:+.4f})" for f in range(5))
            + f" | {ba_full[i]:.4f} ({ba_full[i] - ba_full[0]:+.4f}) |")
    for g in GROUPS:
        log(f"  {g} c_f: " + " / ".join(f"f{f} {cname(CANDS[i])}" for f, i in enumerate(picks[g])))
    log(f"  c_full (5 fold OOF 전체, fold f 행은 T_f, SEL 규칙): {cname(CANDS[c_full])} (Δ {ba_full[c_full] - ba_full[0]:+.4f})")
    cf = CANDS[c_full]
    forb_cells = []
    if cf[0] == "INV":
        fb = TF.forb(cf[2])
        for m in M_SETS[cf[1]]:
            for k in range(K):
                if fb[m, k]:
                    forb_cells.append((MARK_NAMES[m], LABELS[k], float(TF.c[m].sum() / TF.N * TF.n[k])))
        log(f"  c_full 금지 칸 (T_full, {cf[1]}, e_min {cf[2]}) {len(forb_cells)}개: " + "; ".join(f"{m} × {l} (E {e:.1f})" for m, l, e in forb_cells))
    else:
        log(f"  c_full이 {cname(cf)}라 금지 칸 없음")
    sel_js = dict(cands=[cname(c) for c in CANDS], picks=picks, c_full=int(c_full), c_full_name=cname(cf),
                  ba_in={str(f): [float(x) for x in tabs[f]] for f in range(5)},
                  d_in={str(f): [float(x - tabs[f][0]) for x in tabs[f]] for f in range(5)},
                  ba_full=[float(x) for x in ba_full], forb_cells_full=forb_cells)
    (OUT / "sel.json").write_text(json.dumps(sel_js, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  저장: {OUT / 'sel.json'}")

    # ------------------------------------------------------------ 5. SK 표 (4.3)
    PICKS = {g: [tuple(CANDS[i]) for i in picks[g]] for g in GROUPS}
    info = {}
    LS = arm_lps(SK, G, ALL, U, ALL, fold, TL, PICKS, info=info)
    assert np.abs(LS["BASE"] - SK).max() == 0
    PR = {a: LS[a].argmax(1) for a in ARMS}
    log(f"\n== 5. SK 표 (design 4.3): 묶음 없음, 2,699행. Δ = 군 − BASE, 프롬프트 150개 paired bootstrap 1,000회 seed 0 {el()}")
    log("  | 군 | SK BA | Δ [95%] | P(Δ>0) | fold별 Δ | Δ>0 fold | 바뀜 / 고침 / 망침 |")
    SKT = {}
    for a in ARMS:
        q = paired(PR[a], PR["BASE"])
        q["sk"] = bas(y, PR[a])
        SKT[a] = q
        if a == "BASE":
            log(f"  | {a} | {q['sk']:.4f} | — | — | — | — | — |")
        else:
            log(f"  | {a} | {q['sk']:.4f} | {q['v']:+.4f} ({q['v']:+.6f}) [{q['lo']:+.4f}, {q['hi']:+.4f}] | {q['p']:.3f} | "
                + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | {q['npos']}/5 | {q['chg']} / {q['fix']} / {q['brk']} |")
    log("  건드리는 행 (F_i가 비지 않은 행 = 걸린 행, 바뀐 행 = argmax가 BASE와 다름; |더한 값|은 금지 칸 밖, 행·라벨 전체 평균·최대):")
    for a in ARMS[1:]:
        F, add = info[a]["F"], info[a].get("add", np.zeros((N, K)))
        nb_ = np.abs(np.where(F, 0.0, add))
        ch = PR[a] != PR["BASE"]
        log(f"    {a}: 걸린 행 {int(F.any(1).sum())} ({F.any(1).mean():.4f}), 바뀐 행 {int(ch.sum())} ({ch.mean():.4f}), "
            f"|더한 값| 평균 {nb_.mean():.4g}, 최대 {nb_.max():.4g}")
    # 오탐률
    log("  오탐률 (INV 계열을 쓴 fold의 걸린 행 중 참 라벨 ∈ F_i):")
    FPR = {}
    for a in ("SEL", "INV"):
        cs = PICKS[a]
        tot_hit, tot_fp = 0, 0
        per_m = {}
        for f in range(5):
            if cs[f][0] != "INV":
                continue
            r = folds[f]
            F = info[a]["F"][r]
            hit = F.any(1)
            tot_hit += int(hit.sum())
            tot_fp += int((hit & F[np.arange(len(r)), y[r]]).sum())
            fb = T[f].forb(cs[f][2])
            for m in M_SETS[cs[f][1]]:
                xm = U.X[r, m] & fb[m].any()
                pm = per_m.setdefault(m, [0, 0])
                pm[0] += int(xm.sum())
                pm[1] += int((xm & fb[m][y[r]]).sum())
        FPR[a] = dict(hit=tot_hit, fp=tot_fp, rate=(tot_fp / tot_hit if tot_hit else None))
        if tot_hit == 0 and all(c[0] != "INV" for c in cs):
            log(f"    {a}: INV 계열을 쓴 fold 없음")
            continue
        log(f"    {a}: 걸린 행 {tot_hit}, 참 라벨 금지 {tot_fp} ({(tot_fp / tot_hit) if tot_hit else float('nan'):.4f}) | 표지별 (금지 칸이 있는 표지가 있는 행, 그중 참 라벨 금지): "
            + ", ".join(f"{MARK_NAMES[m]} {v[1]}/{v[0]}" for m, v in per_m.items() if v[0] > 0))
    # 라벨별 recall, 바뀐 행 상위 10
    rB = np.array([(PR["BASE"][y == k] == k).mean() for k in range(K)])
    rS = np.array([(PR["SEL"][y == k] == k).mean() for k in range(K)])
    log("  라벨별 recall Δ(SEL − BASE): " + ", ".join(f"{LABELS[k]} {rS[k] - rB[k]:+.4f}" for k in range(K)))
    ch = PR["SEL"] != PR["BASE"]
    cnt = pd.Series(list(zip(y[ch], PR["BASE"][ch], PR["SEL"][ch]))).value_counts().head(10)
    log("  바뀐 행 (정답, BASE → SEL) 상위 10: " + ("; ".join(
        f"({LABELS[t]}, {LABELS[o]} → {LABELS[n]}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cnt.items())
        if len(cnt) else "없음"))

    # ------------------------------------------------------------ 6. 표지 비율 (4.4)
    log(f"\n== 6. 표지 비율 train / 대리 test / 풀 (design 4.4) {el()}")
    P = pd.read_parquet(PROXY, columns=["id", "text", "model", "prompt_key"])
    P["text"] = P.text.fillna("").astype(str)
    UP = Universe(P.text.values, "proxy")
    yP = P.model.map(L2I)
    assert yP.notna().all(), "대리 test에 모르는 라벨"
    yP = yP.values.astype(int)
    log(f"  대리 test {PROXY.relative_to(ROOT)}: {len(P)}행, 라벨 {len(np.unique(yP))}개 {el()}")
    PL = pd.read_parquet(POOL, columns=["text", "model"])
    n_pool_all = len(PL)
    PL = PL[PL.model.isin(LABELS)].reset_index(drop=True)
    XL = marker_matrix(PL.text.fillna("").astype(str).values)
    yL = PL.model.map(L2I).values.astype(int)
    log(f"  풀 {POOL.relative_to(ROOT)}: {n_pool_all}행 중 18라벨 {len(PL)}행 {el()}")
    del PL
    DS = dict(train=(U.X, y), proxy=(UP.X, yP), pool=(XL, yL))
    rows = []
    for dn, (Xd, yd) in DS.items():
        for m in range(NM):
            rows.append(dict(marker=MARK_NAMES[m], dataset=dn, label="ALL", n=len(yd), hit=int(Xd[:, m].sum()), rate=float(Xd[:, m].mean())))
            for k in range(K):
                mk = yd == k
                rows.append(dict(marker=MARK_NAMES[m], dataset=dn, label=LABELS[k], n=int(mk.sum()), hit=int(Xd[mk, m].sum()),
                                 rate=float(Xd[mk, m].mean()) if mk.any() else float("nan")))
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT / "rates.csv", index=False)
    log(f"  표: {OUT / 'rates.csv'}")
    log("  | 표지 | train | 대리 | 풀 | 대리/train |")
    for m in range(NM):
        rt, rp, rl = (float(DS[d][0][:, m].mean()) for d in ("train", "proxy", "pool"))
        log(f"  | {MARK_NAMES[m]} | {rt:.4f} | {rp:.4f} | {rl:.4f} | {rp / rt if rt > 0 else float('nan'):.2f} |")
    RC = {d: float(DS[d][0][:, M_CORE].any(1).mean()) for d in DS}
    log(f"  r_core (M_G5 ∪ M_R1 = {[MARK_NAMES[m] for m in M_CORE]} 중 하나라도 있는 행 비율): train {RC['train']:.4f}, 대리 {RC['proxy']:.4f}, "
        f"풀 {RC['pool']:.4f}")
    log("  r_core 라벨별 (train / 대리 / 풀): " + ", ".join(
        f"{LABELS[k]} " + "/".join(f"{DS[d][0][DS[d][1] == k][:, M_CORE].any(1).mean():.2f}" for d in DS) for k in range(K)))

    # 바깥 오탐률
    cfg_fp = [cf] if cf[0] == "INV" else [("INV", "M_R1", 0, 0.0), ("INV", "M_ALL", 5, 0.0)]
    log(f"  바깥 오탐률 (T_full 금지 칸을 대리·풀에 적용; 설정 {[cname(c) for c in cfg_fp]}{' = c_full' if cf[0] == 'INV' else ' (c_full이 INV 계열이 아님)'}):")
    OFP = {}
    for c in cfg_fp:
        fb = TF.forb(c[2])
        idx = M_SETS[c[1]]
        for dn in ("proxy", "pool"):
            Xd, yd = DS[dn]
            F = (Xd[:, idx].astype(np.int64) @ fb[idx].astype(np.int64)) > 0
            hit, full = F.any(1), F.all(1)
            yin = F[np.arange(len(yd)), yd]
            app = hit & ~full
            OFP[(cname(c), dn)] = dict(hit_rate=float(hit.mean()), fp=float((hit & yin).sum() / max(hit.sum(), 1)),
                                       hit=int(hit.sum()), full=int(full.sum()), app_rate=float(app.mean()),
                                       fp_app=float((app & yin).sum() / max(app.sum(), 1)))
            o = OFP[(cname(c), dn)]
            cells = []
            for m in idx:
                for k in range(K):
                    if fb[m, k]:
                        nk = int((Xd[:, m] & (yd == k)).sum())
                        if nk:
                            cells.append((nk, MARK_NAMES[m], LABELS[k], nk / max(int((yd == k).sum()), 1)))
            cells.sort(key=lambda t: -t[0])
            log(f"    [{cname(c)}] {dn}: 걸린 행 {o['hit']} / {len(yd)} ({o['hit_rate']:.4f}), 그중 참 라벨 금지 {o['fp']:.4f} | "
                f"18라벨 전부 금지 {o['full']} | (전부 금지 뺀 적용 행 {o['app_rate']:.4f}, 참 라벨 금지 {o['fp_app']:.4f})")
            log(f"      깨지는 칸 상위 10 (표지 × 라벨, 행 수, 그 라벨 행 중 비율): " + "; ".join(
                f"{m} × {l} {n} ({r:.3f})" for n, m, l, r in cells[:10]) if cells else "      깨지는 칸 없음")

    # H41 대리 로짓 참고
    PXR = None
    # 커널 실제 대리 로짓만 (H41 spec_S3 download_dir = out/v14/H41/kernel_out). out/v14/H41/check/ 아래는 셀 점검용 가짜 로짓이라 쓰지 않음
    cands = [p for p in (ROOT / "out/v14/H41/kernel_out/h41_proxy_logits.npz",) if p.exists()]
    if not cands:
        log("  H41 대리 로짓 참고값: 없음 (out/v14/H41/kernel_out/h41_proxy_logits.npz 없음; H41 result.md 없음)")
    else:
        try:
            sys.path.insert(0, str(ROOT / "analysis_v14/H41_test_folds"))
            import contextlib
            import io
            from h41lib import load_base as h41_load_base, run_path
            z = np.load(cands[0])
            assert list(z["ids"]) == P.id.astype(str).tolist()
            test = P[["id", "text"]].copy()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ns, _ = run_path(h41_load_base(), test, z["ng"].astype(np.float64), z["lora_full"], z["deb"], OUT / "h41_work")
            lp = ns["final_lp"]
            lp2 = apply_one(cf, lp, UP, np.arange(len(P)), TF)
            pa, pb = lp.argmax(1), lp2.argmax(1)
            chg = pa != pb
            PXR = dict(path=str(cands[0]), ba=bas(yP, pa), ba2=bas(yP, pb), chg=int(chg.sum()),
                       fix=int((chg & (pb == yP) & (pa != yP)).sum()), brk=int((chg & (pa == yP) & (pb != yP)).sum()))
            log(f"  H41 대리 로짓 참고값 ({cands[0].relative_to(ROOT)}, V11 대리 경로 lp에 c_full {cname(cf)}, T_full): 대리 BA "
                f"{PXR['ba']:.4f} → {PXR['ba2']:.4f} (Δ {PXR['ba2'] - PXR['ba']:+.4f}), 바뀜 {PXR['chg']}, 고침 {PXR['fix']} / 망침 {PXR['brk']}")
        except Exception as e:  # noqa: BLE001  (참고값이라 실패해도 계속)
            log(f"  H41 대리 로짓 참고값: 계산 실패 ({type(e).__name__}: {e}) — 없음으로 둠")

    p0 = dict(R=RCHK, picks=picks, c_full=int(c_full), c_full_name=cname(cf), c_full_fam=cfam(cf),
              SK={a: {k: v for k, v in q.items()} for a, q in SKT.items()}, FPR=FPR, P01=P01, ngram_vocab=NGV, audit=audit,
              r_core=RC, outer_fp={f"{k[0]}|{k[1]}": v for k, v in OFP.items()}, outer_fp_cfg=[cname(c) for c in cfg_fp], proxy_ref=PXR)
    (OUT / "p0.json").write_text(json.dumps(p0, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                 encoding="utf-8")
    log(f"\n  저장: {OUT / 'p0.json'}")
    log(f"{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
