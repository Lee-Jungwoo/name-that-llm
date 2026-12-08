"""회사(기업) 내부 혼동 분석을 v15·v16·v17·v18(+ v19 참고)까지 늘립니다. docs/06(v4·v7·v8·v11)과 같은 정의·같은 OOF 2,699개.

  v4·v7·v8·v11: analysis_confusion/plot_confusion.py와 같은 입력·같은 셀(v4_pred, nb_pred를 불러 씀. 그 파일의 __main__은
                실행하지 않으므로 analysis_confusion/figures/는 건드리지 않음). SK용으로 게이트 뒤 log 확률이 필요해
                nb_pred와 같은 본문의 nb_lp를 이 파일에 두었습니다.
  v15: v11 + LoRA test 로짓 fold 5개 평균(test 경로만 바뀜) → OOF는 v11과 같음. tools/eval/ntl_eval.py의 기준 구성(Base)을 씀.
  v16~v19: ntl_eval.py의 함수(Base, load_cand, lsm, XSlot, sinkhorn_balance)를 불러, 제출 커널이 쓴 고정 가중의 판독기 앙상블
           (LoRA 자리 = 판독기 log 확률 가중 평균, 게이트 입력 mix) + clean3 X 슬롯을 계산. ntl_eval.py는 고치지 않음.
           ntl_eval.py는 SK 예측만 저장하므로 게이트 뒤·X 뒤(Sinkhorn 전) 예측은 이 파일에서 같은 함수로 다시 만듭니다.

단계 이름
  pre = Sinkhorn 전 argmax. v4는 블렌드, v7·v8·v11·v15는 회사 게이트 뒤, v16~v19는 게이트 뒤 + X 슬롯 재분배 뒤.
  sk  = 위 log 확률에 Sinkhorn(rho 0.35, 10회, damping 0.5)을 적용한 argmax(v16 이후 판정 값).

구간: ntl_eval.Base의 프롬프트 150개 복원 추출 1,000회(seed 0)를 행 가중치로 쓴 paired bootstrap 95% 구간.

사용: .venv/bin/python -I -W ignore analysis_confusion_v18/confusion_v18.py > analysis_confusion_v18/run.log
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools/eval"))
sys.path.insert(0, str(ROOT / "analysis_confusion"))
import ntl_eval as NE          # noqa: E402
import plot_confusion as PC    # noqa: E402  (__main__ 블록은 실행되지 않음)

T0 = time.time()
LABELS = NE.LABELS
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
ORG_ORDER = ["GPT", "Gemini", "Claude", "GLM", "Qwen", "Kimi"]           # docs/06 표 순서
ORG_OF = np.array([next(n for n, pre in PC.ORGS if l.startswith(pre)) for l in LABELS])
MULTI = ["GPT", "Gemini", "Claude", "GLM"]
FIG = HERE / "figures"

READERS = {
    "4B": "4B=analysis_v10/oof_v10.npz:lora_logits",
    "H3m2": "H3m2=out/v15/H3/s1042/oof_mean2.npz:oof",
    "H9": "H9=out/v15/H9/ntl_lora_v15h9_oof.npz:oof",
    "H11": "H11=out/v15/H11/oof.npz:oof",
    "V17H1": "V17=out/v17/H1/oof.npz:oof",
}
XSPEC = "c3=out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet"
# 제출 커널의 OOF 점검 줄의 '기대'(= 서버 값). 커널 로그: out/v15/H3s/kernel_out_b2·b3, out/v16/H7/kernel_out, out/v17/H1/kernel_out_k3
KREF = {
    "v16": dict(blend=0.652023, gate=0.652028, sk_nox=0.653134, gate_x=0.658320, sk=0.659055),
    "v17": dict(blend=0.647194, gate=0.652386, sk_nox=0.652759, gate_x=0.660902, sk=0.661646),
    "v18": dict(blend=0.669443, gate=0.669821, sk_nox=0.670562, gate_x=0.675001, sk=0.677594),
    "v19": dict(blend=0.682038, gate=0.685374, sk_nox=0.684631, gate_x=0.692036, sk=0.690186),
}
KERNEL_GOT = {"v16": 0.659055, "v17": 0.662016, "v18": 0.677964, "v19": 0.690186}   # 커널 안 OOF SK(커널이 게이트 LR을 다시 학습한 값)
LB = {"v4": 0.545, "v7": 0.556, "v8": 0.563, "v11": 0.610, "v15": 0.615, "v16": 0.619, "v17": 0.621, "v18": 0.655, "v19": 0.659}


def log(*a):
    print(*a, flush=True)


def nb_lp(v, y, fold, labels, oof_path=None):
    """plot_confusion.nb_pred와 같은 본문. 블렌드 예측과 게이트 뒤 log 확률(eval_lp)을 돌려줍니다(노트북 셀 출력은 버림)."""
    import pandas as pd
    d = np.load(oof_path or ROOT / f"analysis_v{v}/oof_v{v}.npz", allow_pickle=True)
    assert (d["y"] == y).all()
    os.environ.update(NTL_WORK=tempfile.mkdtemp(), NTL_CFG="{}", MPLBACKEND="Agg")
    nb = json.load(open(ROOT / f"name_that_llm_v{v}.ipynb"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    find = lambda key: next(s for s in code if key in s)  # noqa: E731
    g = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(find("T0 = time.time()"), g)
        assert g["LABELS"] == labels
        g.update(y=y, oof_ng=d["ng_logits"], lora_oof=d["lora_logits"], deb_oof=d["deb_logits"],
                 train=pd.DataFrame({"id": d["ids"]}), test=pd.DataFrame({"id": d["ids"][:3]}))
        g["cv_folds"] = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(g["CFG"]["n_folds"])]
        g["holdout_idx"] = g["cv_folds"][0][1]
        g.update(ng_test=d["ng_logits"][:3], lora_test=d["lora_logits"][:3], deb_test=d["deb_logits"][:3])
        exec(find("def log_softmax_np"), g)
        blend = g["eval_lp"].argmax(1)
        exec(find("FAMILIES = "), g)
    return blend, np.asarray(g["eval_lp"], dtype=np.float64)


# ---------------------------------------------------------------- 지표 (점 값 + bootstrap 1,000개)
class Metrics:
    def __init__(self, B):
        self.B, self.y = B, B.y
        self.W = B.boot_counts[:, B.pidx].astype(np.float64)   # (1000, 2699) 행 가중치 = 그 행 프롬프트가 뽑힌 횟수
        self.yo = ORG_OF[self.y]

    def ratio(self, num, den):
        num, den = num.astype(np.float64), den.astype(np.float64)
        return float(num.sum() / den.sum()), (self.W @ num) / (self.W @ den)

    def count(self, ind):
        ind = ind.astype(np.float64)
        return float(ind.sum()), self.W @ ind

    def all(self, p):
        y, yo, po = self.y, self.yo, ORG_OF[p]
        out = {}
        wrong = p != y
        same = wrong & (yo == po)
        rec_pt, rec_bt = [], []
        for k in range(K):
            pt, bt = self.ratio((y == k) & (p == k), y == k)
            out[f"rec:{LABELS[k]}"] = (pt, bt)
            rec_pt.append(pt)
            rec_bt.append(bt)
        out["BA"] = (float(np.mean(rec_pt)), np.mean(rec_bt, axis=0))
        out["wrong"] = self.count(wrong)
        out["same"] = self.count(same)
        out["other"] = self.count(wrong & ~(yo == po))
        out["same_share"] = self.ratio(same, wrong)
        for o in ORG_ORDER:
            m = yo == o
            out[f"hit:{o}"] = self.ratio(m & (po == o), m)
            if o in MULTI:
                out[f"within:{o}"] = self.ratio(m & (po == o) & (p == y), m & (po == o))
        for a, b in HARD_DIRS:
            out[f"pair:{a}>{b}"] = self.ratio((y == L2I[a]) & (p == L2I[b]), y == L2I[a])
        for nm, (a, b) in MUTUAL.items():
            ia, ib = L2I[a], L2I[b]
            out[f"mutual:{nm}"] = self.count(((y == ia) & (p == ib)) | ((y == ib) & (p == ia)))
        fab, glm = L2I["claude-fable-5"], [L2I["glm-5.3"], L2I["glm-5.3-flash"]]
        out["fable>GLM"] = self.ratio((y == fab) & np.isin(p, glm), y == fab)
        out["GLM>fable"] = self.ratio(np.isin(y, glm) & (p == fab), np.isin(y, glm))
        return out


HARD_DIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("gemini-3.8-flash", "gemini-3.7-flash"),
             ("glm-5.3", "glm-5.3-flash"), ("glm-5.3-flash", "glm-5.3"),
             ("claude-fable-5", "glm-5.3"), ("glm-5.3", "claude-fable-5"),
             ("claude-fable-5", "glm-5.3-flash"), ("glm-5.3-flash", "claude-fable-5")]
MUTUAL = {"gem3.7↔3.8": ("gemini-3.7-flash", "gemini-3.8-flash"), "glm5.3↔flash": ("glm-5.3", "glm-5.3-flash"),
          "fable↔glm5.3": ("claude-fable-5", "glm-5.3"), "fable↔glmflash": ("claude-fable-5", "glm-5.3-flash")}


def ci(a, b, key):
    """b − a 의 점 값과 95% 구간, P(Δ > 0)."""
    pa, ba = a[key]
    pb, bb = b[key]
    d = bb - ba
    return pb - pa, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean(d > 0))


def fmt_ci(t, cnt=False):
    d, lo, hi, p = t
    if cnt:
        return f"{d:+.0f} [{lo:+.1f}, {hi:+.1f}] P {p:.3f}"
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}] P {p:.3f}"


def top_pairs(y, p, n=12):
    v = sorted(((float(np.mean(p[y == a] == b)), LABELS[a], LABELS[b]) for a in range(K) for b in range(K) if a != b), reverse=True)
    return v[:n + 1]


# ---------------------------------------------------------------- 실행
def main():
    B = NE.Base()
    y, fold = B.y, B.fold
    wba = NE.wba
    log(f"### confusion_v18 시작 | OOF {B.n}행, 프롬프트 {len(B.prompts)}개, bootstrap {len(B.boot_counts)}회 (seed 0)")

    # ---- v4·v7·v8·v11 (docs/06 방식)
    y4, f4, p4, labels = PC.v4_pred()
    assert (y4 == y).all() and (f4 == fold).all() and labels == LABELS
    d4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    lp4 = np.asarray(d4["eval_lp"], dtype=np.float64)
    assert (lp4.argmax(1) == p4).all()
    lp = {"v4": lp4}
    for v, path in ((7, None), (8, None), (11, ROOT / "analysis_confusion/oof_v11_kernel.npz")):
        bl, g = nb_lp(v, y, fold, LABELS, path)
        lp[f"v{v}"] = g
        log(f"  v{v}: 블렌드 {wba(y, bl):.4f} → 게이트 뒤 {wba(y, g.argmax(1)):.4f}")
    pre = {v: lp[v].argmax(1) for v in lp}
    sk = {v: NE.sinkhorn_balance(lp[v], **NE.SK).argmax(1) for v in lp}

    log("\n== 1. 재현 점검 (docs/06 값)")
    ref06 = dict(v4=(0.5749, 1147, 681, 0.295, 0.147), v7=(0.5886, 1110, 671, 0.329, 0.167),
                 v8=(0.6023, 1073, 644, 0.315, 0.177), v11=(0.6420, 966, 570, 0.349, 0.210))
    M = Metrics(B)
    for v, (ba, nw, ns, fg, gf) in ref06.items():
        m = M.all(pre[v])
        got = (m["BA"][0], m["wrong"][0], m["same"][0], m["fable>GLM"][0], m["GLM>fable"][0])
        ok = abs(got[0] - ba) < 5e-5 and got[1] == nw and got[2] == ns and round(got[3], 3) == fg and round(got[4], 3) == gf
        log(f"  {v}: BA {got[0]:.4f} (docs {ba}) | 오답 {got[1]:.0f} ({nw}) | 같은 회사 {got[2]:.0f} ({ns}) | fable→GLM {got[3]:.3f} ({fg}) "
            f"| GLM→fable {got[4]:.3f} ({gf}) → {'맞음' if ok else '다름'}")

    # ---- v11 = v15 기준 (ntl_eval Base)
    T = {k: B.best_t(v) for k, v in B.raw.items()}
    L = {k: NE.lsm(v, T[k]) for k, v in B.raw.items()}
    r0 = B.run(L, NE.FIXED)
    log(f"\n  ntl_eval 기준(v11 = v15 OOF): 블렌드 {wba(y, r0['blend']):.4f} / 게이트 뒤 {wba(y, r0['gate']):.4f} / SK {wba(y, r0['sk']):.4f} "
        f"(기대 {NE.REF['blend']} / {NE.REF['gate']} / {NE.REF['sk']})")
    sk11 = sk["v11"]
    log(f"  docs/06 v11(커널 OOF 파일 + 노트북 셀) 대 ntl_eval 기준: 게이트 뒤 예측 다른 지문 {(pre['v11'] != r0['gate']).sum()}개, "
        f"SK 예측 다른 지문 {(sk11 != r0['sk']).sum()}개 | docs/06 방식 SK {wba(y, sk11):.4f}")
    pre["v15"], sk["v15"] = r0["gate"], r0["sk"]

    # ---- 판독기 앙상블 (ntl_eval --readers와 같은 식, 고정 가중)
    rd_cache = {}

    def reader(nm):
        if nm not in rd_cache:
            name, raw, hv, _, src = NE.load_cand(READERS[nm], B)
            assert hv.all()
            same = np.array_equal(raw, B.raw["lora"].astype(np.float64))
            t = T["lora"] if same else B.best_t(raw)
            rd_cache[nm] = (L["lora"] if same else NE.lsm(raw, t), t, wba(y, raw.argmax(1)), src)
            log(f"  판독기 {nm} ({src}{' = 기준 lora' if same else ''}) 단독 BA {rd_cache[nm][2]:.4f} 온도 {t}")
        return rd_cache[nm][0]

    log("\n  X 슬롯 준비 (train 묶음 계산)")
    X = NE.XSlot(B, XSPEC, "avail")

    def with_x(r, tag):
        TN, G2, st, nx = X.fit(r["gate_lp"])
        log(f"    [{tag}] X 슬롯: 재분배 슬롯 {st['used']} / X {st['x']} ({', '.join(f'{k} {v}' for k, v in nx.items())}) | 필요한 순서쌍 {st['need']}개 중 표에 있는 것 {st['got']}개"
            f" | 일부만 {st['part']}, 없음 {st['none']} | T nested " + ", ".join(f"{k} {v}" for k, v in TN.items()))
        return dict(r, gate_x=G2.argmax(1), sk_x=NE.sinkhorn_balance(G2, **NE.SK).argmax(1))

    def readers_cfg(ws, tag, x=True):
        Ls = [(w, reader(nm)) for nm, w in ws if w]
        Lx = dict(L)
        Lx["lora"] = Ls[0][1] if len(Ls) == 1 and Ls[0][0] == 1 else NE.lsm(sum(w * Li for w, Li in Ls))
        r = B.run(Lx, NE.FIXED)
        r["sk_nox"] = r["sk"]
        return with_x(r, tag) if x else r

    cfg = {
        "v16": [("4B", 0.2), ("H3m2", 0.8)],
        "v17": [("4B", 1 / 3), ("H3m2", 1 / 3), ("H9", 1 / 3)],
        "v18": [("H9", 0.4), ("H11", 0.6)],
        "v19": [("H9", 0.3), ("V17H1", 0.7)],
    }
    log("\n== 2. v16~v19 재현 점검 (커널 OOF 점검 줄의 '기대' = 서버 값, 허용 ±0.0005)")
    R = {}
    for v, ws in cfg.items():
        r = readers_cfg(ws, v)
        R[v] = r
        got = dict(blend=wba(y, r["blend"]), gate=wba(y, r["gate"]), sk_nox=wba(y, r["sk_nox"]), gate_x=wba(y, r["gate_x"]), sk=wba(y, r["sk_x"]))
        ok = all(abs(got[k] - KREF[v][k]) <= 5e-4 for k in got)
        log(f"  {v} ({' / '.join(f'{n} {w:.3f}' for n, w in ws)} + X): " + " / ".join(f"{k} {got[k]:.6f} (기대 {KREF[v][k]})" for k in got)
            + f" → {'맞음' if ok else '다름'} | 커널 안 OOF SK {KERNEL_GOT[v]} (차 {got['sk'] - KERNEL_GOT[v]:+.6f})")
        pre[v], sk[v] = r["gate_x"], r["sk_x"]

    # 분리용 중간 구성
    log("\n  v15 → v16 분리용 중간 구성")
    r16r = readers_cfg(cfg["v16"], "v16 판독기만", x=False)
    r11x = with_x(dict(r0), "v11 + X만")
    aux_pre = {"v11+X": r11x["gate_x"], "v16판독기": r16r["gate"]}
    aux_sk = {"v11+X": r11x["sk_x"], "v16판독기": r16r["sk"]}
    for nm in aux_pre:
        log(f"    {nm}: pre {wba(y, aux_pre[nm]):.4f} / SK {wba(y, aux_sk[nm]):.4f}")
    # v16~v19의 X 몫(게이트 뒤 → 게이트 뒤 + X)
    gate_only = {v: R[v]["gate"] for v in cfg}
    sknox = {v: R[v]["sk_nox"] for v in cfg}

    VERS = ["v4", "v7", "v8", "v11", "v15", "v16", "v17", "v18", "v19"]
    STAGES = {"pre": pre, "sk": sk}
    MET = {st: {v: M.all(P[v]) for v in VERS} for st, P in STAGES.items()}
    MET_AUX = {"pre": {k: M.all(v) for k, v in aux_pre.items()}, "sk": {k: M.all(v) for k, v in aux_sk.items()}}
    MET_GATE = {v: M.all(gate_only[v]) for v in cfg}
    MET_SKNOX = {v: M.all(sknox[v]) for v in cfg}
    log(f"\n  지표 계산 끝 [{time.time() - T0:.0f}초]")

    stage_name = {"pre": "Sinkhorn 전 (v4 블렌드 / v7~v15 게이트 뒤 / v16~ 게이트 + X 뒤)", "sk": "Sinkhorn 뒤 (SK)"}
    for st in ("pre", "sk"):
        m = MET[st]
        log(f"\n\n######## 단계: {stage_name[st]} ########")
        log("\n== 3. 버전별 한눈에 (v15 OOF = v11 OOF)")
        log("  " + " | ".join(f"{v:>14s}" for v in ["항목"] + VERS))
        rows = [("OOF BA", lambda v: f"{m[v]['BA'][0]:.4f}"), ("Public LB", lambda v: f"{LB[v]:.3f}"),
                ("오답", lambda v: f"{m[v]['wrong'][0]:.0f}"),
                ("같은 회사 오답", lambda v: f"{m[v]['same'][0]:.0f} ({m[v]['same_share'][0]:.1%})"),
                ("다른 회사 오답", lambda v: f"{m[v]['other'][0]:.0f}"),
                ("fable→GLM", lambda v: f"{m[v]['fable>GLM'][0]:.3f}"), ("GLM→fable", lambda v: f"{m[v]['GLM>fable'][0]:.3f}")]
        for nm, f in rows:
            log("  " + " | ".join(f"{s:>14s}" for s in [nm] + [f(v) for v in VERS]))
        log("\n== 4. 회사 단위 (회사 적중 / 회사 안 적중)")
        for o in ORG_ORDER:
            log(f"  {o:<7} 회사 적중   " + " → ".join(f"{m[v][f'hit:{o}'][0]:.3f}" for v in VERS))
            if o in MULTI:
                log(f"  {o:<7} 회사 안 적중 " + " → ".join(f"{m[v][f'within:{o}'][0]:.3f}" for v in VERS))
        log("\n== 5. 어려운 쌍 (정답 → 예측 비율, 상호 오답 수)")
        for a, b in HARD_DIRS:
            log(f"  {a} → {b}: " + " → ".join(f"{m[v][f'pair:{a}>{b}'][0]:.3f}" for v in VERS))
        for nm in MUTUAL:
            log(f"  상호 오답 {nm}: " + " → ".join(f"{m[v][f'mutual:{nm}'][0]:.0f}" for v in VERS))
        log("  fable→GLM 둘: " + " → ".join(f"{m[v]['fable>GLM'][0]:.3f}" for v in VERS))
        log("  GLM 둘→fable: " + " → ".join(f"{m[v]['GLM>fable'][0]:.3f}" for v in VERS))
        log("\n== 6. 모델별 recall (" + ", ".join(VERS) + ")")
        for k in sorted(range(K), key=lambda k: m["v18"][f"rec:{LABELS[k]}"][0]):
            log(f"  {LABELS[k]:<24}" + " ".join(f"{m[v][f'rec:{LABELS[k]}'][0]:.3f}" for v in VERS))
        log("\n== 7. 많이 헷갈린 쌍 상위 12(+13위) (정답 → 예측)")
        for v in VERS:
            log(f"  {v}: " + ", ".join(f"{a} → {b} {x:.3f}" for x, a, b in top_pairs(y, STAGES[st][v])))

        log("\n== 8. 버전 사이 차이 (b − a, 프롬프트 150개 paired bootstrap 1,000회 95% 구간, P(Δ>0))")
        comps = [("v4", "v7"), ("v7", "v8"), ("v8", "v11"), ("v11", "v15"), ("v15", "v16"), ("v16", "v17"), ("v17", "v18"),
                 ("v18", "v19"), ("v15", "v18"), ("v11", "v19"), ("v4", "v18"), ("v4", "v19")]
        allm = dict(m, **MET_AUX[st])
        comps += [("v15", "v11+X"), ("v11+X", "v16"), ("v15", "v16판독기"), ("v16판독기", "v16")]
        for a, b in comps:
            ma, mb = allm[a], allm[b]
            pa, pb = (STAGES[st][a] if a in STAGES[st] else (aux_pre if st == "pre" else aux_sk)[a],
                      STAGES[st][b] if b in STAGES[st] else (aux_pre if st == "pre" else aux_sk)[b])
            fix, brk = int(((pa != y) & (pb == y)).sum()), int(((pa == y) & (pb != y)).sum())
            log(f"\n  [{a} → {b}] 예측 바뀐 지문 {(pa != pb).sum()} (b만 맞힘 {fix}, a만 맞힘 {brk})")
            log(f"    BA {fmt_ci(ci(ma, mb, 'BA'))} | 오답 {fmt_ci(ci(ma, mb, 'wrong'), True)} | 같은 회사 오답 {fmt_ci(ci(ma, mb, 'same'), True)} "
                f"| 다른 회사 오답 {fmt_ci(ci(ma, mb, 'other'), True)} | 같은 회사 비율 {fmt_ci(ci(ma, mb, 'same_share'))}")
            for o in ORG_ORDER:
                s = f"    {o:<7} 회사 적중 {fmt_ci(ci(ma, mb, f'hit:{o}'))}"
                if o in MULTI:
                    s += f" | 회사 안 적중 {fmt_ci(ci(ma, mb, f'within:{o}'))}"
                log(s)
            for a2, b2 in HARD_DIRS:
                log(f"    {a2} → {b2} {fmt_ci(ci(ma, mb, f'pair:{a2}>{b2}'))}")
            for nm in MUTUAL:
                log(f"    상호 오답 {nm} {fmt_ci(ci(ma, mb, f'mutual:{nm}'), True)}")
            log(f"    fable→GLM 둘 {fmt_ci(ci(ma, mb, 'fable>GLM'))} | GLM 둘→fable {fmt_ci(ci(ma, mb, 'GLM>fable'))}")
            log("    recall: " + ", ".join(f"{l} {fmt_ci(ci(ma, mb, f'rec:{l}'))}" for l in LABELS))

    # v16~v19의 X 몫 (게이트 뒤 → + X), 판독기만의 몫(v15 게이트 뒤 → 판독기 게이트 뒤)
    log("\n\n== 9. v16~v19 구성 안: 판독기(게이트 뒤) 대 + X (Sinkhorn 전), 그리고 X 없는 SK")
    for v in cfg:
        g, gx = MET_GATE[v], MET["pre"][v]
        log(f"  {v}: 게이트 뒤 BA {g['BA'][0]:.4f} → + X {gx['BA'][0]:.4f} ({fmt_ci(ci(g, gx, 'BA'))}) | X 없는 SK {MET_SKNOX[v]['BA'][0]:.4f}"
            f" → SK {MET['sk'][v]['BA'][0]:.4f} ({fmt_ci(ci(MET_SKNOX[v], MET['sk'][v], 'BA'))})")
        log(f"     Gemini 회사 안 {g['within:Gemini'][0]:.3f} → {gx['within:Gemini'][0]:.3f} ({fmt_ci(ci(g, gx, 'within:Gemini'))}) | "
            f"GLM 회사 안 {g['within:GLM'][0]:.3f} → {gx['within:GLM'][0]:.3f} ({fmt_ci(ci(g, gx, 'within:GLM'))}) | "
            f"상호 gem {g['mutual:gem3.7↔3.8'][0]:.0f} → {gx['mutual:gem3.7↔3.8'][0]:.0f} ({fmt_ci(ci(g, gx, 'mutual:gem3.7↔3.8'), True)}) | "
            f"상호 glm {g['mutual:glm5.3↔flash'][0]:.0f} → {gx['mutual:glm5.3↔flash'][0]:.0f} ({fmt_ci(ci(g, gx, 'mutual:glm5.3↔flash'), True)})")
        log(f"     fable→GLM {g['fable>GLM'][0]:.3f} → {gx['fable>GLM'][0]:.3f} ({fmt_ci(ci(g, gx, 'fable>GLM'))}) | "
            f"GLM→fable {g['GLM>fable'][0]:.3f} → {gx['GLM>fable'][0]:.3f} ({fmt_ci(ci(g, gx, 'GLM>fable'))})")
        log(f"     게이트 뒤 회사 단위: " + ", ".join(f"{o} {g[f'hit:{o}'][0]:.3f}" + (f"/{g[f'within:{o}'][0]:.3f}" if o in MULTI else "") for o in ORG_ORDER))

    # 회사별 혼동 행렬 값과 그림 (v11, v17, v18, v19 참고)
    log("\n== 10. 회사별 혼동 행렬 (Sinkhorn 전, 행 = 정답, 열 = 예측, 마지막 열 = 외부)")
    FIG.mkdir(parents=True, exist_ok=True)
    fig_preds = [("v11 · LB 0.610", pre["v11"]), ("v17 · 4B + 8B 둘, LB 0.621", pre["v17"]),
                 ("v18 · 8B + 14B, LB 0.655", pre["v18"]), ("v19 (참고) · 8B + 14B 2 epoch, LB 0.659", pre["v19"])]
    for org, prefix in PC.MULTI:
        PC.plot_org(y, fig_preds, LABELS, org, prefix, FIG / f"cm_{prefix}.png")
        log(f"  저장: {(FIG / f'cm_{prefix}.png').relative_to(ROOT)}")
        for v in ("v11", "v15", "v16", "v17", "v18", "v19"):
            cm, short = PC.org_matrix(y, pre[v], LABELS, prefix)
            log(f"  {org} / {v}  (열: {', '.join(short)}, 외부)")
            for s_, row in zip(short, cm):
                log(f"    {s_:<16}" + " ".join(f"{x:.3f}" for x in row))

    np.savez_compressed(HERE / "preds_v4_v19.npz", y=y, ids=B.ids, fold=fold, prompt_id=B.pid, labels=np.array(LABELS),
                        **{f"pre_{v}": pre[v] for v in VERS}, **{f"sk_{v}": sk[v] for v in VERS},
                        pre_v11X=aux_pre["v11+X"], sk_v11X=aux_sk["v11+X"], pre_v16R=aux_pre["v16판독기"], sk_v16R=aux_sk["v16판독기"],
                        **{f"gate_{v}": gate_only[v] for v in cfg})
    log(f"\n  저장: {(HERE / 'preds_v4_v19.npz').relative_to(ROOT)} (버전별 pre·sk 예측)")
    log(f"### confusion_v18 끝 [{time.time() - T0:.0f}초]")


if __name__ == "__main__":
    main()
