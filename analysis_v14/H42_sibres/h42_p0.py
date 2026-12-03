"""실험 14-H42 P0 (design.md 3.4·3.5, 5.1~5.3, 6장 R1·R1d·R2(SK)·R4·R4b·R5a·R5b·R5c·R6). CPU만.

1. 입력: h24lib.load_all() (v11 G, GC4(D4P), BL, y, fold, train), 공개 특징 52개(pngy_residual.features), M_f·M_{f,g}·M_full, v4 lora_oof.
2. 재현 점검: R1(v11 M1/게이트 뒤/SK), R1d(D4P 게이트 뒤/SK, Δ_SK), R5a(노트북 코드에서 다시 뽑은 상수·md5, 다르면 기록하고 노트북 값),
   P0-0 md5 표(공개 노트북의 pngy_residual 셀)와 다른 판 diff 요약, R5b(공개 Residual 클래스 그대로 = h42lib RES s 0.10 네 회사 M_full),
   R5c(셀 33 SO 블록 참조 구현 = h42lib SO 뒤 argmax), R2(SK: 모든 c = ZERO면 군 = BASE, s 0·SO 없음·켠 회사 없음이면 z′ = z),
   R6(후보 211개·고정 군의 회사 질량 보존), R4(fold f의 y를 섞어도(seed 100 + f) M_f·M_{f,g}의 q와 고른 c_f(SEL·RA·RB)가 같음),
   R4b(학습 행과 적용 행의 prompt_id 교집합 0).
3. 5.2 잔차 모델 단독(회사 안 정확도, 형제 쌍 AUC, 오답 겹침, 건드리는 행).
4. 3.4 nested 선택(게이트 위치 G: SEL·RA·RB, END 위치, GC4 위: SEL_D), c_full, 3.5 SELP → out/v14/H42/sel.json.
5. 5.3 SK 표(군 11개), 형제 쌍별 고침/망침(27쌍 + 회사 밖) → pairs.csv, 형제 쌍 안 정확도 Δ, 라벨별 recall Δ, 회사 안 정확도 Δ, R6(군).
판정 숫자는 out/v14/H42/p0.json. --selftest는 2번(R1·R1d·R2·R4·R4b·R5a·R5b·R5c·R6)만 하고 끝냅니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H42_sibres/h42_p0.py [--selftest]
"""
import argparse
import ast
import difflib
import glob
import hashlib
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
from h42lib import (ARMS, CANDS, COMP_OF, COMPS, END_FIXED, FAM, FAMNAME, GATE_W, GROUPS, I_PUB_A, I_PUB_B4, K, L2I, LAB,  # noqa: E402
                    LABELS, LR_KW, NB_R1, OUT, PAIRS, PR, PUB_S, PULL, REF, ROOT, SK, SO_CLIP, SO_K, SO_PUB_COMPS, SO_THR,
                    SPEC_PUB_A, SPEC_PUB_B, SPEC_SOV4, TARGET_PAIRS, ZERO, Models, Selector, arm_lps, bas, cname, load_all,
                    load_v4, mass_dev, pair_name, pair_of, res, res_gate, selp_inner, so, stage, text_features)

ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
SELF = args.selftest
SUB = OUT / "selftest" if SELF else OUT
DONE, FAIL = "### H42 P0 끝", "### H42 P0 실패"
T0 = time.time()
TOL = 0.0005
R1_REF = dict(M1=0.6342, gate=0.6420, SK=0.6446)
R1D_REF = dict(gate=0.6457, SK=0.6468, d=0.0022, p=0.807, npos=4)
MD5_REF = "942063f7"
H11 = dict(style=dict(gpt=0.385, gemini=0.447, claude=0.453, glm=0.580), gate=dict(gpt=0.705, gemini=0.700, claude=0.784, glm=0.587))
TABLE_MARKERS = (",", ".", ";", ":", "!", "?", "—", "–", "’", "“", "”", "'", '"', "(", ")", "[", "]", "*", "", "**", " - ", "  ")
TABLE_FUNCS = ("the", "and", "but", "which", "however", "therefore", "moreover", "because", "perhaps", "might", "would", "could",
               "should", "also", "although", "overall", "finally", "we", "you", "i")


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


# ---------------------------------------------------------------- R5c 참조: 셀 33 SO 블록을 함수로 (식은 노트북 그대로)
def so_reference(refined_lp, delta, labels):
    refined_preds = np.asarray(labels)[refined_lp.argmax(1)]
    adjusted = refined_lp.copy()
    for prefix in ('claude-', 'gpt-', 'gemini-'):
        group = np.flatnonzero([l.startswith(prefix) for l in labels])
        within = delta[:, group]
        adjusted[:, group] += .55*np.clip(within-within.mean(axis=1, keepdims=True), -3., 3.)
    win = refined_lp.argmax(1)
    other = adjusted.argmax(1)
    family = np.asarray([l.split('-')[0] for l in labels])
    top = np.sort(refined_lp, axis=1)
    keep = (family[win] == family[other]) & ((top[:, -1]-top[:, -2]) < .8)
    refined_preds[keep] = np.asarray(labels)[other[keep]]
    return refined_preds, keep


def p00_table():
    """공개 노트북의 %%writefile pngy_residual 셀 md5 표와 942063f7과 다른 판 diff 요약."""
    rows, ref_src = [], None
    nbs = sorted(glob.glob(str(PULL / "*/*.ipynb")))
    for p in nbs:
        for i, s in enumerate(nb_cells(p)):
            if s.startswith("%%writefile pngy_residual"):
                md = hashlib.md5(s.encode()).hexdigest()[:8]
                rows.append(dict(nb=Path(p).parent.name, cell=i, md5=md, src=s))
                if md == MD5_REF and ref_src is None:
                    ref_src = s
    return nbs, rows, ref_src


def top_names(src):
    body = src.split("\n", 1)[1]
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return None
    out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.append(n.name)
        elif isinstance(n, ast.Assign):
            out += [t.id for t in n.targets if isinstance(t, ast.Name)]
    return out


def main():
    log(f"== 0. 입력 {el()}{' — SELFTEST (R1·R1d·R2·R4·R4b·R5a·R5b·R5c·R6만)' if SELF else ''}")
    X = load_all()
    G, GC4, BL, y, fold, train = X["G"], X["GC4"], X["BL"], X["y"], X["fold"], X["train"]
    PROMPT = train.prompt_id.values
    TEXT = train.text.fillna("").astype(str).values
    N = len(y)
    ALL = np.arange(N)
    XF = text_features(TEXT)
    M = Models(XF, y, fold)
    V4 = load_v4(y, fold)
    SKG = SK(G)
    log(f"  OOF {N}행, 라벨 {K}개, 프롬프트 {len(np.unique(PROMPT))}개 | 특징 {XF.shape[1]}개 | 후보 {len(CANDS)}개 | 군 {ARMS} | "
        f"모델 M_f 5, M_(f,g) 20, M_full 1 {el()}")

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

    def qline(q):
        return (f"{q['v']:+.4f} ({q['v']:+.6f}) [{q['lo']:+.4f}, {q['hi']:+.4f}] P(Δ>0) {q['p']:.3f} | fold별 "
                + " / ".join(f"{x:+.4f}" for x in q["fd"]) + f" | Δ>0 fold {q['npos']}/5 | 바뀜 {q['chg']}, 고침 {q['fix']} / 망침 {q['brk']}")

    # ------------------------------------------------------------ 1. 재현 점검
    log(f"\n== 1. 재현 점검 (design 6장) {el()}")
    r1v = dict(M1=bas(y, BL.argmax(1)), gate=bas(y, G.argmax(1)), SK=bas(y, SKG.argmax(1)))
    r1 = all(abs(r1v[k] - v) <= TOL for k, v in R1_REF.items())
    log(f"  R1 v11 M1 / 게이트 뒤 / SK: {r1v['M1']:.4f} / {r1v['gate']:.4f} / {r1v['SK']:.4f} "
        f"(기대 {R1_REF['M1']} / {R1_REF['gate']} / {R1_REF['SK']} ± {TOL}) -> {'맞음' if r1 else '틀림'}")
    SKD = SK(GC4)
    qd = paired(SKD.argmax(1), SKG.argmax(1))
    r1dv = dict(gate=bas(y, GC4.argmax(1)), SK=bas(y, SKD.argmax(1)))
    r1d = (abs(r1dv["gate"] - R1D_REF["gate"]) <= TOL and abs(r1dv["SK"] - R1D_REF["SK"]) <= TOL and abs(qd["v"] - R1D_REF["d"]) <= TOL
           and abs(qd["p"] - R1D_REF["p"]) <= 0.01 and qd["npos"] == R1D_REF["npos"])
    log(f"  R1d D4P(GC4) 게이트 뒤 / SK: {r1dv['gate']:.4f} / {r1dv['SK']:.4f}, Δ_SK(D4P − V11) {qd['v']:+.4f} P {qd['p']:.3f} "
        f"{qd['npos']}/5 (기대 0.6457 / 0.6468, +0.0022 P 0.807 4/5; ± {TOL}, P ± 0.01) -> {'맞음' if r1d else '틀림'}")

    # R5a + P0-0
    cells = nb_cells(NB_R1)
    c9, c33 = cells[9], cells[33]
    md9 = hashlib.md5(c9.encode()).hexdigest()
    body = c9.split("\n", 1)[1]
    mine_body = (HERE / "pngy_residual.py").read_text(encoding="utf-8").split("\n", 1)[1]
    ns = {}
    exec(compile(body, "<셀 9>", "exec"), ns)
    r5 = []
    r5.append(("셀 9 md5 앞 8자리 " + md9[:8], md9[:8] == MD5_REF))
    r5.append(("pngy_residual.py 본문 = 셀 9 본문(바이트)", mine_body == body))
    r5.append(("표지 22개 (1.2 표)", tuple(ns["MARKERS"]) == TABLE_MARKERS))
    r5.append(("기능어 20개 (1.2 표)", tuple(ns["FUNCTIONS"]) == TABLE_FUNCS))
    r5.append(("단어 정규식", ns["WORDS"].pattern == r"[A-Za-z]+(?:['’][A-Za-z]+)?"))
    nfeat = ns["features"](["Hello, world — it’s a test."]).shape[1]
    r5.append((f"특징 수 {nfeat} (= 모양 10 + 표지 22 + 기능어 20)", nfeat == 52))
    lr = re.search(r"LogisticRegression\(\s*C=([\d.]+), max_iter=(\d+), class_weight=\"(\w+)\", random_state=(\d+)\)", body)
    lr_got = dict(C=float(lr.group(1)), max_iter=int(lr.group(2)), class_weight=lr.group(3), random_state=int(lr.group(4))) if lr else None
    r5.append((f"LR 상수 {lr_got}", lr_got == LR_KW))
    gw = re.findall(r"np\.clip\(\(([\d.]+) - \(top\[:, 1\] - top\[:, 0\]\)\) / ([\d.]+), 0, 1\)", body)
    r5.append((f"refine 근소 문턱 {gw}", gw == [(str(GATE_W), str(GATE_W))]))
    st = re.search(r"def refine\(log_probability, evidence, families, strength=([\d.]+)\)", body)
    r5.append((f"refine 기본 세기 {st.group(1) if st else None}", st is not None and float(st.group(1)) == PUB_S))
    fam = re.search(r"for f in (\(.*?\))\]", body)
    r5.append((f"회사 접두어 {fam.group(1) if fam else None}", fam is not None and set(ast.literal_eval(fam.group(1))) == set(COMPS)))
    m33 = re.search(r"adjusted\[:, group\] \+= ([\d.]+)\*np\.clip\(within-within\.mean\(axis=1,keepdims=True\),(-?[\d.]+),(-?[\d.]+)\)", c33)
    so_got = (float(m33.group(1)), float(m33.group(2)), float(m33.group(3))) if m33 else None
    r5.append((f"셀 33 SO k·clip {so_got}", so_got == (SO_K, -SO_CLIP, SO_CLIP)))
    thr = re.search(r"\(\(top\[:,-1\]-top\[:,-2\]\)<([\d.]+)\)", c33)
    r5.append((f"셀 33 문턱 {thr.group(1) if thr else None}", thr is not None and float(thr.group(1)) == SO_THR))
    pre = re.search(r"for prefix in (\(.*?\)):", c33)
    pre_got = tuple(p.rstrip("-") for p in ast.literal_eval(pre.group(1))) if pre else None
    r5.append((f"셀 33 SO 회사 {pre_got}", pre_got is not None and set(pre_got) == set(SO_PUB_COMPS)))
    r5a = all(v for _, v in r5)
    log("  R5a 1.2 표 옮김 (노트북 코드에서 다시 뽑음): " + "; ".join(f"{n} {'같음' if v else '다름'}" for n, v in r5)
        + f" -> {'같음' if r5a else '다름 (기록하고 노트북 값을 씀)'}")
    if md9[:8] != MD5_REF or mine_body != body:
        fail("셀 9 md5 또는 pngy_residual.py 본문이 다름 (2장: 다르면 멈춤)")

    nbs, P00, ref_src = p00_table()
    log(f"  P0-0 공개 노트북 {len(nbs)}개 중 %%writefile pngy_residual 셀이 있는 노트북 {len(P00)}개:")
    log("  | 노트북 | 셀 | md5 앞 8자리 |")
    for r in P00:
        log(f"  | {r['nb']} | {r['cell']} | {r['md5']}{' (기준)' if r['md5'] == MD5_REF else ''} |")
    cnt = pd.Series([r["md5"] for r in P00]).value_counts()
    log("  판별 수: " + ", ".join(f"{k} {v}개" for k, v in cnt.items()))
    ref_names = top_names(ref_src)
    diffs = []
    for md in [k for k in cnt.index if k != MD5_REF]:
        r = next(x for x in P00 if x["md5"] == md)
        a, b = ref_src.splitlines(), r["src"].splitlines()
        dl = list(difflib.unified_diff(a, b, lineterm="", n=0))
        add = [l for l in dl if l.startswith("+") and not l.startswith("+++")]
        rem = [l for l in dl if l.startswith("-") and not l.startswith("---")]
        nm = top_names(r["src"])
        new_names = [n for n in (nm or []) if n not in ref_names]
        gone = [n for n in ref_names if nm is not None and n not in nm]
        ref_lines_kept = sum(1 for l in a if l in set(b))
        diffs.append(dict(md5=md, nb=r["nb"], add=len(add), rem=len(rem), new=new_names, gone=gone, kept=ref_lines_kept, ref_lines=len(a)))
        log(f"  diff {md} ({r['nb']} 셀 {r['cell']}) vs {MD5_REF}: 더한 줄 {len(add)}, 뺀 줄 {len(rem)}, 기준 줄 {ref_lines_kept}/{len(a)}개가 그대로 있음 | "
            f"새 최상위 이름 {new_names} | 없어진 이름 {gone}")
        for l in rem[:8]:
            log(f"      - {l[1:][:150]}")
        for l in add[:8]:
            log(f"      + {l[1:][:150]}")

    # R5b
    lab_s = sorted(LABELS)
    perm = [L2I[l] for l in lab_s]           # sorted 열 j = 우리 열 perm[j]
    inv = [lab_s.index(l) for l in LABELS]   # 우리 열 k = sorted 열 inv[k]
    pub = ns["Residual"](lab_s).fit(train.text.fillna("").astype(str), train.model)
    z_pub = pub.predict_log_probability(G[:, perm], train.text.fillna("").astype(str))[:, inv]
    z_mine = res(G, M.q_full, PUB_S, COMPS)
    r5bd = float(np.abs(z_pub - z_mine).max())
    r5b = r5bd <= 1e-9
    log(f"  R5b 공개 Residual(sorted labels).fit(train 전체).predict_log_probability(G) vs h42lib RES(s 0.10, 네 회사, M_full): "
        f"max|z′ 차이| {r5bd:.3g} (기준 ≤ 1e-9), argmax 다른 지문 {int((z_pub.argmax(1) != z_mine.argmax(1)).sum())} | "
        f"RES로 argmax가 바뀐 지문 {int((z_mine.argmax(1) != G.argmax(1)).sum())} -> {'맞음' if r5b else '틀림'}")
    # R5c
    lq = np.log(M.q_full)
    ref_preds, keep_ref = so_reference(z_pub[:, perm], lq[:, perm], lab_s)
    inf = {}
    z_so = so(z_pub, lq, SO_K, SO_PUB_COMPS, info=inf)
    mine_preds = LAB[z_so.argmax(1)]
    nd5c = int((ref_preds != mine_preds).sum())
    r5c = nd5c == 0
    log(f"  R5c 셀 33 SO 블록 참조(refined_preds) vs h42lib SO(k 0.55, claude·gpt·gemini, δ = log q) 뒤 argmax: 다른 지문 {nd5c} "
        f"(기준 0) | 참조 keep {int(keep_ref.sum())}행(win = other 포함), 답이 바뀐 지문 {int((ref_preds != LAB[z_pub.argmax(1)]).sum())}, "
        f"h42lib keep(other ≠ win) {inf['keep']} -> {'맞음' if r5c else '틀림'}")

    # R2 (SK)
    zp = {g: [ZERO] * 5 for g in ("SEL", "RA", "RB", "END", "SEL_D")}
    zp["SELP_E"] = [set() for _ in range(5)]
    L0 = arm_lps(G, GC4, M.q_oof, V4, fold, ALL, zp, selftest=True)
    R2REF = {a: ("BASE_D" if a in ("BASE_D", "SEL_D") else "BASE") for a in ARMS}
    nz = {a: int((L0[a].argmax(1) != L0[R2REF[a]].argmax(1)).sum()) for a in ARMS}
    dv = {a: float(np.abs(L0[a] - L0[R2REF[a]]).max()) for a in ARMS}
    q = M.q_oof
    lq_oof = np.log(q)
    z_checks = {"RES s 0 (네 회사)": res(G, q, 0.0, COMPS), "RES 켠 회사 없음 (s 0.3)": res(G, q, 0.3, ()),
                "SO k 0 (네 회사)": so(G, lq_oof, 0.0, COMPS), "SO 켠 회사 없음 (k 0.55)": so(G, lq_oof, 0.55, ()),
                "단계 s 0·SO 없음": stage(dict(s=0.0, rc=COMPS, k=0.0, sc=COMPS, d="logq"), G, q),
                "단계 켠 회사 없음": stage(dict(s=0.5, rc=(), k=1.0, sc=(), d="logq"), G, q)}
    zd = {k: float(np.abs(v - G).max()) for k, v in z_checks.items()}
    r2 = all(v == 0 for v in nz.values()) and max(dv.values()) <= 1e-12 and max(zd.values()) <= 1e-12
    log(f"  R2 (SK 경로) 모든 c = ZERO, PUB·SOV4 ZERO: 군별 기준(BASE 또는 BASE_D)과 다른 지문 {nz} | max|lp′ − lp| "
        + ", ".join(f"{a} {v:.3g}" for a, v in dv.items()) + " | " + ", ".join(f"{k} {v:.3g}" for k, v in zd.items())
        + f" (기준 0개, ≤ 1e-12) -> {'맞음' if r2 else '틀림'}")

    # R6 (후보 211개 + 고정 군, G와 Sinkhorn(G) 위)
    r6m, r6o = 0.0, 0.0
    for c in CANDS:
        for z in (G, SKG):
            a_, b_ = mass_dev(z, stage(c, z, q))
            r6m, r6o = max(r6m, a_), max(r6o, b_)
    for sp in END_FIXED.values():
        a_, b_ = mass_dev(SKG, stage(sp, SKG, q, V4))
        r6m, r6o = max(r6m, a_), max(r6o, b_)
    r6 = r6m <= 1e-9 and r6o <= 1e-9
    log(f"  R6 질량 보존 (후보 211개 × G·Sinkhorn(G), PUB_a·PUB_b·SOV4 × Sinkhorn(G), q_oof): 회사별 logsumexp 차이 최대 {r6m:.3g}, "
        f"qwen·kimi 열 차이 최대 {r6o:.3g} (기준 ≤ 1e-9) -> {'맞음' if r6 else '틀림'}")

    # R4b
    r4b_rows = []
    for f in range(5):
        tr = set(PROMPT[fold != f])
        r4b_rows.append((f"M_{f}", len(tr & set(PROMPT[fold == f]))))
        for g in range(5):
            if g != f:
                tr = set(PROMPT[(fold != f) & (fold != g)])
                r4b_rows.append((f"M_({f},{g})", len(tr & set(PROMPT[fold == g]))))
    r4b = all(n == 0 for _, n in r4b_rows) and len(r4b_rows) == 25
    log(f"  R4b 학습 행과 적용 행 prompt_id 교집합 (M_f 5개, M_(f,g) 20개 = {len(r4b_rows)}개): 최대 {max(n for _, n in r4b_rows)} (기준 0) "
        f"-> {'맞음' if r4b else '틀림'}")

    # 선택 (게이트 위치 G) + R4
    log(f"  nested 선택 (게이트 위치, G) {el()}")
    selG = Selector(G, y, fold, M, "gate")
    picks, tabs, c_full, ba_full = selG.select()
    log(f"  선택 끝 {el()}: SEL c_f " + " / ".join(cname(CANDS[i]) for i in picks["SEL"]))
    r4_rows = []
    for f in range(5):
        yp = y.copy()
        r = folds[f]
        yp[r] = np.random.default_rng(100 + f).permutation(y[r])
        Mp = Models(XF, yp, fold, only_f=f, full=False)
        same_q = (np.array_equal(Mp.Mf[f].q(XF), M.Mf[f].q(XF)) and np.array_equal(Mp.q_in[f], M.q_in[f])
                  and all(np.array_equal(Mp.Mfg[(f, g)].q(XF), M.Mfg[(f, g)].q(XF)) for g in range(5) if g != f))
        bap = Selector(G, yp, fold, Mp, "gate").ba_in(f, yp)
        from h42lib import pick
        same_c = all(pick(bap, g) == picks[g][f] for g in ("SEL", "RA", "RB"))
        r4_rows.append((f, int((yp[r] != y[r]).sum()), same_q, same_c, float(np.abs(bap - tabs[f]).max())))
    r4 = all(a and b for _, _, a, b, _ in r4_rows)
    log("  R4 누수 (fold f의 y를 섞음, seed 100 + f): " + "; ".join(
        f"f{f}: 섞인 행 {mv}, M_f·M_(f,g) q 같음 {sq}, c_f(SEL·RA·RB) 같음 {sc}, BA_in 최대 차이 {d:.3g}" for f, mv, sq, sc, d in r4_rows)
        + f" -> {'맞음' if r4 else '틀림'}")
    log(f"  재현 점검 요약: R1 {tf(r1)}, R1d {tf(r1d)}, R2(SK) {tf(r2)}, R4 {tf(r4)}, R4b {tf(r4b)}, R5a {tf(r5a)}, R5b {tf(r5b)}, "
        f"R5c {tf(r5c)}, R6 {tf(r6)}")
    if not (r1 and r1d and r2 and r4 and r4b and r5b and r5c and r6):
        fail(f"재현 점검 어긋남 (R1 {tf(r1)}, R1d {tf(r1d)}, R2 {tf(r2)}, R4 {tf(r4)}, R4b {tf(r4b)}, R5b {tf(r5b)}, R5c {tf(r5c)}, R6 {tf(r6)})")
    RCHK = dict(R1=r1v, R1d=dict(**r1dv, d=qd["v"], p=qd["p"], npos=qd["npos"]), R2_SK=dict(nz=nz, dv=dv, z=zd), R4=r4_rows,
                R4b=max(n for _, n in r4b_rows), R5a=dict(ok=r5a, items=[(n, bool(v)) for n, v in r5]), R5b=r5bd, R5c=nd5c,
                R6=dict(mass=r6m, other=r6o))
    if SELF:
        SUB.mkdir(parents=True, exist_ok=True)
        log(f"{DONE} {el()}")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    # ------------------------------------------------------------ 2. 5.2 잔차 모델 단독
    log(f"\n== 2. 잔차 모델 단독 (design 5.2, 판정 안 함) {el()}")
    from sklearn.metrics import roc_auc_score

    def comp_acc(S):
        out = {}
        for c in COMPS:
            m = np.isin(y, FAM[c])
            out[c] = float((FAM[c][S[m][:, FAM[c]].argmax(1)] == y[m]).mean())
        return out
    CA = dict(q_oof=comp_acc(q), G=comp_acc(G), BL=comp_acc(BL), SK=comp_acc(SKG), q_full_insample=comp_acc(M.q_full))
    log("  회사 안 정확도 (정답이 회사 F인 행에서 F 열 argmax가 맞는 비율):")
    log("  | 회사 | 행 수 | q_oof (H42 문체 52개 LR, fold 밖) | G (게이트 뒤) | BL (블렌드) | SK | v12-H11 문체 27개 LR | v12-H11 게이트 | (참고) q M_full 학습 행 그대로 |")
    for c in COMPS:
        log(f"  | {c} | {int(np.isin(y, FAM[c]).sum())} | {CA['q_oof'][c]:.3f} | {CA['G'][c]:.3f} | {CA['BL'][c]:.3f} | {CA['SK'][c]:.3f} | "
            f"{H11['style'][c]:.3f} | {H11['gate'][c]:.3f} | {CA['q_full_insample'][c]:.3f} |")
    AUC = {}
    log("  형제 쌍 AUC (정답이 A 또는 B인 행, 점수 log q_A − log q_B, 양성 = A; G는 G_A − G_B):")
    for a, b in TARGET_PAIRS:
        ia, ib = L2I[a], L2I[b]
        m = np.isin(y, [ia, ib])
        yy = (y[m] == ia).astype(int)
        AUC[f"{a}|{b}"] = dict(n=int(m.sum()), q=float(roc_auc_score(yy, lq_oof[m, ia] - lq_oof[m, ib])),
                               G=float(roc_auc_score(yy, G[m, ia] - G[m, ib])), SK=float(roc_auc_score(yy, SKG[m, ia] - SKG[m, ib])))
        v = AUC[f"{a}|{b}"]
        log(f"    {a} · {b}: 행 {v['n']} | q {v['q']:.3f} | G {v['G']:.3f} | SK {v['SK']:.3f}")
    pS = SKG.argmax(1)
    wrong = pS != y
    same = wrong & (COMP_OF[pS] >= 0) & (COMP_OF[pS] == COMP_OF[y])
    q_ok = np.zeros(N, bool)
    for c in COMPS:
        m = np.isin(y, FAM[c])
        q_ok[m] = FAM[c][q[m][:, FAM[c]].argmax(1)] == y[m]
    OV = dict(wrong=int(wrong.sum()), within=int(same.sum()), q_right=int((same & q_ok).sum()))
    OV["rate"] = OV["q_right"] / max(OV["within"], 1)
    per_c = {c: (int((same & np.isin(y, FAM[c])).sum()), int((same & q_ok & np.isin(y, FAM[c])).sum())) for c in COMPS}
    log(f"  오답 겹침: SK 오답 {OV['wrong']}행 중 회사 안 오답(예측·정답 같은 회사) {OV['within']}행, 그중 q 회사 안 argmax = 정답 "
        f"{OV['q_right']}행 ({OV['rate']:.3f}) | 회사별 " + ", ".join(f"{c} {a}행 중 {b}" for c, (a, b) in per_c.items()))
    gs = res_gate(G, PUB_S, COMPS)
    gany = np.zeros(N, bool)
    gown = np.zeros(N, bool)
    pG = G.argmax(1)
    for ci, c in enumerate(COMPS):
        gany |= gs[c] > 0
        gown |= (COMP_OF[pG] == ci) & (gs[c] > 0)
    zt = res(G, q, PUB_S, COMPS)
    wchg = np.zeros(N, bool)
    for c in COMPS:
        wchg |= G[:, FAM[c]].argmax(1) != zt[:, FAM[c]].argmax(1)
    TOUCH = dict(gany=float(gany.mean()), gown=float(gown.mean()), gown_n=int(gown.sum()), wchg=int(wchg.sum()),
                 wchg_own=int(sum(1 for i in range(N) if COMP_OF[pG[i]] >= 0 and
                                  G[i, FAM[COMPS[COMP_OF[pG[i]]]]].argmax() != zt[i, FAM[COMPS[COMP_OF[pG[i]]]]].argmax())),
                 gchg=int((zt.argmax(1) != pG).sum()), gmean=float(np.mean([gs[c].mean() for c in COMPS])))
    log(f"  건드리는 행 (s 0.10, 네 회사, q_oof, G 위, Sinkhorn 전): 어느 회사든 g > 0인 행 {TOUCH['gany']:.4f}, 1순위 회사에서 g > 0인 행 "
        f"{TOUCH['gown_n']} ({TOUCH['gown']:.4f}) | 회사 안 argmax가 바뀐 행 (어느 회사든) {TOUCH['wchg']}, 1순위 회사 안 argmax가 바뀐 행 "
        f"{TOUCH['wchg_own']}, 18라벨 argmax가 바뀐 행 {TOUCH['gchg']} | g 평균(회사 평균) {TOUCH['gmean']:.4f}")

    # ------------------------------------------------------------ 3. 선택
    log(f"\n== 3. nested 선택 (design 3.4): BA_in(c) = 안쪽 4 fold(fold g 행 M_(f,g), fold f 행 M_f) 단계 → Sinkhorn(2,699행) 이어 붙인 BA, "
        f"Δ_in = BA_in(c) − BA_in(ZERO) {el()}")
    selE = Selector(G, y, fold, M, "end")
    pkE, tabE, cfE, bfE = selE.select(("SEL",))
    log(f"  END 위치 선택 끝 {el()}")
    selD = Selector(GC4, y, fold, M, "gate")
    pkD, tabD, cfD, bfD = selD.select(("SEL",))
    log(f"  GC4 위 선택 끝 {el()}")
    POS = {"게이트 위치 (G)": (tabs, ba_full), "END 위치 (Sinkhorn(G) 뒤)": (tabE, bfE), "D4P 위 (GC4)": (tabD, bfD)}
    for pn, (tb, bf) in POS.items():
        log(f"  [{pn}] fold별 상위 10 (Δ_in 큰 순, 동률이면 순서 앞) + ZERO, 공개 값(A s0.1 네 회사), 공개 값 + SO 0.55(B s0.1 k0.55 네 회사):")
        for f in range(5):
            d = tb[f] - tb[f][0]
            order = sorted(range(len(CANDS)), key=lambda i: (-round(d[i], 12), i))[:10]
            log(f"    f{f} ZERO BA_in {tb[f][0]:.4f} | 공개 {d[I_PUB_A]:+.4f} | 공개+SO {d[I_PUB_B4]:+.4f} | 상위: "
                + "; ".join(f"{cname(CANDS[i])} {d[i]:+.4f}" for i in order))
        d = bf - bf[0]
        order = sorted(range(len(CANDS)), key=lambda i: (-round(d[i], 12), i))[:10]
        log(f"    전체 OOF (행마다 M_fold) ZERO {bf[0]:.4f} | 공개 {d[I_PUB_A]:+.4f} | 공개+SO {d[I_PUB_B4]:+.4f} | 상위: "
            + "; ".join(f"{cname(CANDS[i])} {d[i]:+.4f}" for i in order))
        npos = [int(((tb[f] - tb[f][0]) > 1e-12).sum()) for f in range(5)]
        log(f"    Δ_in > 0 후보 수 fold별: {npos}")
    PICKI = dict(picks)
    PICKI["END"], PICKI["SEL_D"] = pkE["SEL"], pkD["SEL"]
    for g in ("SEL", "RA", "RB", "END", "SEL_D"):
        log(f"  {g:5s} c_f: " + " / ".join(f"f{f} {cname(CANDS[i])}" for f, i in enumerate(PICKI[g])))
    log(f"  c_full (5 fold OOF 전체, 행마다 M_fold, 게이트 위치, SEL 규칙): {cname(CANDS[c_full])} (Δ {ba_full[c_full] - ba_full[0]:+.4f}) | "
        f"참고 END {cname(CANDS[cfE])}, D4P 위 {cname(CANDS[cfD])}")
    # SELP
    log(f"  SELP (3.5, SEL c_f에서 시작, 안쪽 탐욕 제거) {el()}")
    SELP_OFF = {}
    for f in range(5):
        off, hist = selp_inner(G, y, fold, M, CANDS[picks["SEL"][f]], f, log=log)
        SELP_OFF[f] = off
        log(f"    f{f} ({cname(CANDS[picks['SEL'][f]])}): 끈 쌍 {len(off)}개 " + (", ".join(pair_name(p) for p in off) if off else "없음")
            + (f" | BA_in(E 27) {hist[0][1]:.4f} → {hist[-1][1]:.4f}" if hist else ""))
    sel_js = dict(cands=[cname(c) for c in CANDS], picks=PICKI, c_full=int(c_full), c_full_name=cname(CANDS[c_full]),
                  c_full_end=int(cfE), c_full_d=int(cfD),
                  ba_in={pos: {str(f): [float(x) for x in tb[f]] for f in range(5)} for pos, (tb, _) in
                         zip(("gate", "end", "gate_D"), POS.values())},
                  ba_full={pos: [float(x) for x in bf] for pos, (_, bf) in zip(("gate", "end", "gate_D"), POS.values())},
                  selp_off={str(f): [list(p) for p in SELP_OFF[f]] for f in range(5)})
    (OUT / "sel.json").write_text(json.dumps(sel_js, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  저장: {OUT / 'sel.json'}")

    # ------------------------------------------------------------ 4. SK 표
    from h42lib import load_picks
    PICKS, _ = load_picks(OUT / "sel.json")
    info = {}
    LS = arm_lps(G, GC4, q, V4, fold, ALL, PICKS, info=info)
    assert np.abs(LS["BASE"] - SKG).max() == 0 and np.abs(LS["BASE_D"] - SKD).max() == 0
    PRD = {a: LS[a].argmax(1) for a in ARMS}
    log(f"\n== 4. SK 표 (design 5.3): 묶음 없음, 2,699행. Δ = 군 − 기준(SEL_D는 BASE_D, 나머지 BASE), 프롬프트 150개 paired bootstrap "
        f"1,000회 seed 0 {el()}")
    log("  | 군 | 기준 | SK BA | Δ [95%] | P(Δ>0) | fold별 Δ | Δ>0 fold | 바뀜 / 고침 / 망침 |")
    SKT = {}
    for a in ARMS:
        if a == "BASE":
            SKT[a] = dict(sk=bas(y, PRD[a]))
            log(f"  | {a} | — | {SKT[a]['sk']:.4f} | — | — | — | — | — |")
            continue
        qq = paired(PRD[a], PRD[REF[a]])
        qq["sk"] = bas(y, PRD[a])
        SKT[a] = qq
        log(f"  | {a} | {REF[a]} | {qq['sk']:.4f} | {qq['v']:+.4f} ({qq['v']:+.6f}) [{qq['lo']:+.4f}, {qq['hi']:+.4f}] | {qq['p']:.3f} | "
            + " / ".join(f"{x:+.4f}" for x in qq["fd"]) + f" | {qq['npos']}/5 | {qq['chg']} / {qq['fix']} / {qq['brk']} |")
    qbd = paired(PRD["BASE_D"], PRD["BASE"])
    log(f"  (참고) BASE_D − BASE: {qline(qbd)}")
    log(f"  [SEL − BASE] {qline(SKT['SEL'])}")
    log(f"  [SEL_D − BASE_D] {qline(SKT['SEL_D'])}")
    # R6 (군)
    r6a = {a: mass_dev(*info[a]) for a in info}
    r6ok = all(m <= 1e-9 and o <= 1e-9 for m, o in r6a.values())
    log("  R6 (군별, 단계 전 vs 뒤 모든 행): " + ", ".join(f"{a} {m:.3g}/{o:.3g}" for a, (m, o) in r6a.items())
        + f" (회사 logsumexp/qwen·kimi, 기준 ≤ 1e-9) -> {'맞음' if r6ok else '틀림'}")
    if not r6ok:
        fail("R6 (군) 어긋남")
    # 형제 쌍별 고침/망침
    PAIR_ARMS = ("SEL", "RA", "RB", "SELP", "PUB_a", "PUB_b")
    prow = []
    log("  형제 쌍별 바뀜/고침/망침 (바뀐 행을 (기준 예측, 군 예측) 쌍으로; 같은 회사면 형제 쌍, 아니면 회사 밖). 0이 아닌 쌍만:")
    for a in ARMS[1:]:
        pb, pa = PRD[a], PRD[REF[a]]
        ch = np.where(pb != pa)[0]
        tab = {p: [0, 0, 0] for p in PAIRS}
        tab["회사 밖"] = [0, 0, 0]
        for i in ch:
            p = pair_of(pa[i], pb[i])
            k_ = p if p is not None else "회사 밖"
            tab[k_][0] += 1
            tab[k_][1] += int(pb[i] == y[i])
            tab[k_][2] += int(pa[i] == y[i])
        for k_, v in tab.items():
            prow.append(dict(arm=a, pair=pair_name(k_) if k_ != "회사 밖" else k_, chg=v[0], fix=v[1], brk=v[2]))
        if a in PAIR_ARMS:
            nzp = [(k_, v) for k_, v in tab.items() if v[0] > 0]
            log(f"    [{a}] " + ("; ".join(f"{pair_name(k_) if k_ != '회사 밖' else k_} {v[0]}/{v[1]}/{v[2]}" for k_, v in nzp) if nzp else "바뀐 행 없음"))
    pdf = pd.DataFrame(prow)
    pdf.to_csv(OUT / "pairs.csv", index=False)
    log(f"  표: {OUT / 'pairs.csv'} ({len(pdf)}행 = 군 {len(ARMS) - 1} × (27쌍 + 회사 밖))")
    sp = pdf[(pdf.arm == "SEL") & (pdf.pair != "회사 밖")]
    worst = sp.sort_values(["brk", "chg"], ascending=False).iloc[0] if len(sp) else None
    WORST = dict(pair=worst["pair"], chg=int(worst["chg"]), fix=int(worst["fix"]), brk=int(worst["brk"])) if worst is not None else None
    log(f"  SEL 형제 쌍 중 망침이 가장 많은 쌍: {WORST}")
    # 쌍 안 정확도 Δ
    log("  형제 쌍 안 정확도 Δ (정답이 A 또는 B인 행, sign(lp_A − lp_B) 맞음 비율, SK 경로 최종 점수; 군 − 기준):")
    PACC = {}

    def pacc(lp, ia, ib):
        m = np.isin(y, [ia, ib])
        return float(((lp[m, ia] > lp[m, ib]) == (y[m] == ia)).mean())
    for a_, b_ in TARGET_PAIRS:
        ia, ib = L2I[a_], L2I[b_]
        base = pacc(LS["BASE"], ia, ib)
        PACC[f"{a_}|{b_}"] = {a: pacc(LS[a], ia, ib) - pacc(LS[REF[a]], ia, ib) for a in ARMS[1:]}
        PACC[f"{a_}|{b_}"]["BASE"] = base
        log(f"    {a_} · {b_}: BASE {base:.4f} | " + ", ".join(f"{a} {PACC[f'{a_}|{b_}'][a]:+.4f}" for a in ARMS[1:]))
    rB = np.array([(PRD["BASE"][y == k] == k).mean() for k in range(K)])
    rS = np.array([(PRD["SEL"][y == k] == k).mean() for k in range(K)])
    log("  라벨별 recall Δ(SEL − BASE): " + ", ".join(f"{LABELS[k]} {rS[k] - rB[k]:+.4f}" for k in range(K)))
    caB, caS = comp_acc(LS["BASE"]), comp_acc(LS["SEL"])
    log("  회사 안 정확도 (SK 최종 점수) BASE → SEL (Δ): " + ", ".join(f"{c} {caB[c]:.4f} → {caS[c]:.4f} ({caS[c] - caB[c]:+.4f})" for c in COMPS))
    chg = PRD["SEL"] != PRD["BASE"]
    cntc = pd.Series(list(zip(y[chg], PRD["BASE"][chg], PRD["SEL"][chg]))).value_counts().head(10)
    log("  SEL 바뀐 행 (정답, BASE → SEL) 상위 10: " + ("; ".join(
        f"({LABELS[t]}, {LABELS[o]} → {LABELS[n]}) {c}{' 고침' if n == t else ' 망침' if o == t else ''}" for (t, o, n), c in cntc.items())
        if len(cntc) else "없음"))

    p0 = dict(R=RCHK, picks=PICKI, c_full=int(c_full), c_full_name=cname(CANDS[c_full]), selp_off=sel_js["selp_off"],
              SK={a: v for a, v in SKT.items()}, BASE_D_vs_BASE=qbd, CA=CA, AUC=AUC, overlap=OV, touch=TOUCH, pair_acc=PACC,
              worst_pair_SEL=WORST, comp_acc_sel=dict(BASE=caB, SEL=caS), P00=[dict(nb=r["nb"], cell=r["cell"], md5=r["md5"]) for r in P00],
              P00_diffs=diffs, R6_arms={a: list(v) for a, v in r6a.items()})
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
