"""실험 14-H14 P0 평가 (design.md 4장 지표 정의, 5장 P0-1 ~ P0-5와 '함께 보고'). CPU만, 재학습 없음.

입력: out/v14/H14/p0/ (Kaggle P0 커널 산출: h14_<군>_fold0.npz, h14_stage1_fold0.npz, h14_info.json, curve_<군>_fold0.csv),
      out/v14/H14/pairs/pairs_heldout.parquet·eext_squares.json (E-ext 행의 prompt_canon·model, 고정 사각 묶음).
기준: V11 = analysis_v10/oof_v10.npz lora_logits, S43·S44 = out/v12/H4/s43·s44 OOF. n-gram v8, DeBERTa H4(h1lib DEB_PATHS["H4"]).
정의(s2_ref.py와 같음): fold 0 = 540행. 목표 4쌍 T4. 쌍 안 정확도 = 정답이 A 또는 B인 행에서 z[A] > z[B]가 정답 쪽인지(4쌍 240판단 합침),
  쌍 AUC = z[A] − z[B]로 줄 세운 AUC(정답 A 양성), 4쌍 평균. 단독 BA = 18라벨 argmax BA.
  fold 0 SK = V11 블렌드에서 LoRA 로짓의 fold 0 행만 군 로짓으로 바꾸고 h1lib.Blend(lora 0.6/deb 0.2/ng 0.2) → 게이트 → Sinkhorn(ρ 0.35) → argmax.
  고침/망침 = fold 0 행에서 비교군은 틀리고 이 군은 맞힌 수 / 반대.
  코사인 간격 = 평균 cos(같은 프롬프트·다른 라벨) − 평균 cos(같은 라벨·다른 프롬프트) (L2 정규화 특징). 목표 라벨 간격은 정답이
  fable·glm-5.3·glm-5.3-flash·gemini-3.7·gemini-3.8인 행만(설계 표기 '목표 6라벨', 목록은 5개). E-ext 간격은 E-ext 고유 행(prompt_canon, model)으로.
  E-ext 사각 정확도 = 고정 사각 묶음 600개에서 앵커의 최고 코사인 후보가 양성인 비율.
P0 (모든 Δ = 같은 시드 H14_s − C0_s, 평균 = (Δ_42 + Δ_43) / 2):
  P0-1 Δgap 두 시드 모두 < 0 / P0-2 쌍 안 정확도 Δ 평균 ≥ +0.020 / P0-3 단독 BA Δ 평균 ≥ −0.005 / P0-4 쌍 AUC Δ 평균 ≥ +0.010 /
  P0-5 fold 0 SK (고침 − 망침) vs C0_s 두 시드 합 > 0. P0 = 모두 참.
selftest (--selftest): R6 = s2_ref 표(V11·S43·S44 줄, 쌍별 V11)를 같은 코드로 다시 냄(정확히 같음).
  R5 = 가짜 P0 폴더(H14_s = C0_s = V11 fold 0 로짓, 같은 특징) → 모든 Δ 0, 고침 = 망침 = 0.
  R5b = 가짜 P0 폴더(C0 = V11, H14_42 = S43, H14_43 = S44 fold 0 로짓) → 고침/망침이 R6의 S43·S44 vs V11과 같음.
사용: .venv/bin/python -I -W ignore analysis_v14/H14_pair_supcon/p0_eval.py [--selftest] [--p0-dir out/v14/H14/p0]
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
import h1lib as H  # noqa: E402  (import만, 고치지 않음)
from h1lib import bas  # noqa: E402

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--p0-dir", default=str(ROOT / "out/v14/H14/p0"))
args = ap.parse_args()
OUT = ROOT / "out/v14/H14"
PAIRS = OUT / "pairs"
GROUPS = ["C0_42", "H14_42", "C0_43", "H14_43"]
SEEDS = [42, 43]
L = {l: i for i, l in enumerate(H.LABELS)}
T4 = [("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("glm-5.3", "glm-5.3-flash"), ("gemini-3.7-flash", "gemini-3.8-flash")]
TARGET = [L[l] for l in ("claude-fable-5", "glm-5.3", "glm-5.3-flash", "gemini-3.7-flash", "gemini-3.8-flash")]
THR = dict(p2=0.020, p3=-0.005, p4=0.010)
# s2_ref.py 출력 = design.md 2장 표 (R6)
R6_REF = {"V11": dict(ba=0.5870, pair_acc=0.5917, pair_auc=0.6322, wrong_correct=22, sk=0.6296, fix=None, brk=None),
          "S43": dict(ba=0.5759, pair_acc=0.5875, pair_auc=0.6272, wrong_correct=21, sk=0.6185, fix=4, brk=10),
          "S44": dict(ba=0.5704, pair_acc=0.5833, pair_auc=0.6244, wrong_correct=20, sk=0.6222, fix=4, brk=8)}
R6_PAIRS_V11 = {"claude-fable-5|glm-5.3": (0.667, 0.691), "claude-fable-5|glm-5.3-flash": (0.600, 0.696),
                "glm-5.3|glm-5.3-flash": (0.567, 0.608), "gemini-3.7-flash|gemini-3.8-flash": (0.533, 0.534)}

D = H.load_base()
y, fold = D["y"], D["fold"]
deb = H.load_deb(H.DEB_PATHS["H4"], D)
f0 = np.where(fold == 0)[0]
pid = D["pid"]
assert len(f0) == 540


def sk_pred(lo):
    B = H.Blend(D["ng"], lo, deb, y, D["folds"])
    return H.sinkhorn_balance(B.gate(B.blend(H.W_BASE))).argmax(1)


def pair_stats(z):
    """z: fold 0 행(f0 순서)의 로짓 540 × 18. s2_ref.py pair_stats와 같은 정의."""
    yy = y[f0]
    out, hit, n = {}, 0.0, 0
    for a, b in T4:
        ia, ib = L[a], L[b]
        r = np.isin(yy, [ia, ib])
        d = z[r, ia] - z[r, ib]
        acc = np.mean((d > 0) == (yy[r] == ia))
        auc = roc_auc_score(yy[r] == ia, d)
        out[f"{a}|{b}"] = dict(acc=float(acc), auc=float(auc), n=int(r.sum()))
        hit += acc * r.sum()
        n += r.sum()
    return out, float(hit / n), float(np.mean([v["auc"] for v in out.values()]))


def cos_gap(feats, prompt, label):
    """노트북 h14_cos_gap과 같은 식."""
    u = feats.astype(np.float32)
    u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
    c = u @ u.T
    prompt, label = np.asarray(prompt), np.asarray(label)  # pandas 3의 Arrow 배열도 numpy 배열로
    sp, sl = prompt[:, None] == prompt[None, :], label[:, None] == label[None, :]
    a, b = float(c[sp & ~sl].mean()), float(c[sl & ~sp].mean())
    return dict(same_prompt=a, same_label=b, gap=a - b)


def square_acc(feats, squares):
    """노트북 h14_square_acc와 같은 식."""
    u = feats.astype(np.float32)
    u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
    q = u[np.asarray(squares)]
    c = np.einsum("nid,njd->nij", q, q)
    c[:, np.arange(4), np.arange(4)] = -np.inf
    return float((c.argmax(2) == np.array([2, 3, 0, 1])).mean())


BASE_SK = sk_pred(D["lora"])
V11_WRONG0 = f0[BASE_SK[f0] != y[f0]]


def lora_metrics(z0):
    """fold 0 로짓(f0 순서) 하나의 로짓 지표 + fold 0 SK 예측."""
    ps, pooled, mauc = pair_stats(z0)
    full = D["lora"].copy()
    full[f0] = z0
    sk = sk_pred(full)
    return dict(ba=float(bas(y[f0], z0.argmax(1))), pair_acc=pooled, pair_auc=mauc, pairs=ps,
                wrong_correct=int((z0[np.searchsorted(f0, V11_WRONG0)].argmax(1) == y[V11_WRONG0]).sum()),
                sk=float(bas(y[f0], sk[f0])), fix_v11=int(((BASE_SK[f0] != y[f0]) & (sk[f0] == y[f0])).sum()),
                brk_v11=int(((BASE_SK[f0] == y[f0]) & (sk[f0] != y[f0])).sum())), sk


def fix_break(sk_new, sk_ref):
    return int(((sk_ref[f0] != y[f0]) & (sk_new[f0] == y[f0])).sum()), int(((sk_ref[f0] == y[f0]) & (sk_new[f0] != y[f0])).sum())


def evaluate(p0_dir, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    p0_dir = Path(p0_dir)
    ho = pd.read_parquet(PAIRS / "pairs_heldout.parquet", columns=["sha1", "prompt_canon", "model"]).drop_duplicates("sha1").set_index("sha1")
    eq = json.load(open(PAIRS / "eext_squares.json"))
    e_rows = eq["eext_rows"]
    e_prompt, e_model = ho.loc[e_rows, "prompt_canon"].values, ho.loc[e_rows, "model"].values
    e_sq = np.array([s[1:] for s in eq["squares"]], dtype=int)
    info = json.load(open(p0_dir / "h14_info.json")) if (p0_dir / "h14_info.json").exists() else {}
    R, SK = {}, {}
    for g in ["stage1"] + GROUPS:
        f = p0_dir / ("h14_stage1_fold0.npz" if g == "stage1" else f"h14_{g}_fold0.npz")
        z = np.load(f)
        assert (z["idx"] == f0).all() and (z["ids"] == D["ids"].astype(str)[f0]).all() and (z["y"] == y[f0]).all(), f"{f}: fold 0 행이 다릅니다."
        assert list(z["eext_sha1"]) == e_rows, f"{f}: E-ext 행 순서가 다릅니다."
        r, sk = lora_metrics(z["logits"])
        r["gap"] = cos_gap(z["feats"], pid[f0], y[f0])
        tm = np.isin(y[f0], TARGET)
        r["gap_target"] = cos_gap(z["feats"][tm], pid[f0][tm], y[f0][tm])
        r["eext_gap"] = cos_gap(z["eext_feats"], e_prompt, e_model)
        r["eext_square_acc"] = square_acc(z["eext_feats"], e_sq)
        r["eext_square_acc_by_kind"] = {k: square_acc(z["eext_feats"], e_sq[[s[0] == k for s in eq["squares"]]]) for k in eq["kinds"]}
        R[g], SK[g] = r, sk
    for g in GROUPS:  # 비교군 C0_s 대비 고침·망침 (H14_s), C0_s − V11
        s = g.split("_")[1]
        R[g]["fix_c0"], R[g]["brk_c0"] = fix_break(SK[g], SK[f"C0_{s}"])
        tr = info.get(f"{g}_fold0", {})
        R[g]["train"] = {k: tr.get(k) for k in ("steps_done", "n_steps", "skipped", "squares", "con_skipped", "overflow", "sq_acc_first50",
                                                   "sq_acc_last50", "train_sec", "pred_sec", "batch_hash", "status")}
    D_ = {}
    for s in SEEDS:
        h, c = R[f"H14_{s}"], R[f"C0_{s}"]
        D_[s] = dict(gap=h["gap"]["gap"] - c["gap"]["gap"], pair_acc=h["pair_acc"] - c["pair_acc"], ba=h["ba"] - c["ba"],
                     pair_auc=h["pair_auc"] - c["pair_auc"], fix=h["fix_c0"], brk=h["brk_c0"], fix_minus_break=h["fix_c0"] - h["brk_c0"],
                     sk=h["sk"] - c["sk"], gap_target=h["gap_target"]["gap"] - c["gap_target"]["gap"], eext_gap=h["eext_gap"]["gap"] - c["eext_gap"]["gap"],
                     eext_square_acc=h["eext_square_acc"] - c["eext_square_acc"])
    mean = lambda k: (D_[42][k] + D_[43][k]) / 2  # noqa: E731
    P = {"P0-1": dict(value=[D_[42]["gap"], D_[43]["gap"]], rule="두 시드 모두 < 0", ok=bool(D_[42]["gap"] < 0 and D_[43]["gap"] < 0)),
         "P0-2": dict(value=mean("pair_acc"), rule="평균 ≥ +0.020", ok=bool(mean("pair_acc") >= THR["p2"] - 1e-12)),
         "P0-3": dict(value=mean("ba"), rule="평균 ≥ −0.005", ok=bool(mean("ba") >= THR["p3"] - 1e-12)),
         "P0-4": dict(value=mean("pair_auc"), rule="평균 ≥ +0.010", ok=bool(mean("pair_auc") >= THR["p4"] - 1e-12)),
         "P0-5": dict(value=D_[42]["fix_minus_break"] + D_[43]["fix_minus_break"], rule="두 시드 합 > 0",
                      ok=bool(D_[42]["fix_minus_break"] + D_[43]["fix_minus_break"] > 0))}
    p0 = all(v["ok"] for v in P.values())

    say("\n== 군별 fold 0 (540행) 지표")
    say(f"{'군':<7} {'단독 BA':>8} {'쌍정확도':>8} {'쌍AUC':>7} {'SK BA':>7} {'고침/망침 vs V11':>16} {'vs C0_s':>9} {'V11SK오답중정답':>14} "
        f"{'간격':>8} {'같은프롬':>8} {'같은라벨':>8} {'목표간격':>8} {'E간격':>8} {'E사각':>7}")
    for g in ["stage1"] + GROUPS:
        r = R[g]
        vc = f"{r['fix_c0']}/{r['brk_c0']}" if "fix_c0" in r and g.startswith("H14") else "-"
        say(f"{g:<7} {r['ba']:>8.4f} {r['pair_acc']:>8.4f} {r['pair_auc']:>7.4f} {r['sk']:>7.4f} {str(r['fix_v11']) + '/' + str(r['brk_v11']):>16} "
            f"{vc:>9} {r['wrong_correct']:>9} / {len(V11_WRONG0)} {r['gap']['gap']:>+8.4f} {r['gap']['same_prompt']:>8.4f} {r['gap']['same_label']:>8.4f} "
            f"{r['gap_target']['gap']:>+8.4f} {r['eext_gap']['gap']:>+8.4f} {r['eext_square_acc']:>7.4f}")
    say("\n== 쌍별 (쌍 안 정확도 / 쌍 AUC, 각 60행)")
    for g in ["stage1"] + GROUPS:
        say(f"  {g:<7} " + " | ".join(f"{k} {v['acc']:.3f} / {v['auc']:.3f}" for k, v in R[g]["pairs"].items()))
    say("\n== E-ext 사각 정확도 종류별")
    for g in ["stage1"] + GROUPS:
        say(f"  {g:<7} " + ", ".join(f"{k} {v:.4f}" for k, v in R[g]["eext_square_acc_by_kind"].items()))
    say("\n== 학습 기록 (h14_info.json)")
    for g in GROUPS:
        say(f"  {g:<7} {R[g]['train']}")
    say("\n== C0_s − V11 (fold 0): " + ", ".join(f"{g}: 단독 BA {R[g]['ba'] - R6_REF['V11']['ba']:+.4f}, SK BA {R[g]['sk'] - R6_REF['V11']['sk']:+.4f}, "
                                               f"쌍 정확도 {R[g]['pair_acc'] - R6_REF['V11']['pair_acc']:+.4f}" for g in ("C0_42", "C0_43")))
    say("\n== 같은 시드 Δ (H14_s − C0_s)")
    for s in SEEDS:
        say(f"  seed {s}: " + ", ".join(f"{k} {v:+.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in D_[s].items()))
    say("\n== P0 판정 입력 (design 5장, 문턱은 실행 전 고정)")
    for k, v in P.items():
        val = v["value"]
        vs = f"[{val[0]:+.4f}, {val[1]:+.4f}]" if isinstance(val, list) else (f"{val:+.4f}" if isinstance(val, float) else f"{val:+d}")
        say(f"  {k}: {vs} | 기준 {v['rule']} -> {'참' if v['ok'] else '거짓'}")
    say(f"  P0 (P0-1 ~ P0-5 모두 참): {'참' if p0 else '거짓'}")
    return dict(groups=R, delta=D_, P0=P, p0=p0, v11_sk_wrong_fold0=int(len(V11_WRONG0)))


def r6():
    """s2_ref.py 표를 같은 코드로 다시 냄."""
    rows, ok = {}, True
    for k, z in (("V11", D["lora"]), ("S43", np.load(ROOT / "out/v12/H4/s43/ntl_lora_v12h4_s43_oof.npz")["oof"]),
                 ("S44", np.load(ROOT / "out/v12/H4/s44/ntl_lora_v12h4_s44_oof.npz")["oof"])):
        r, _ = lora_metrics(z[f0])
        got = dict(ba=round(r["ba"], 4), pair_acc=round(r["pair_acc"], 4), pair_auc=round(r["pair_auc"], 4), wrong_correct=r["wrong_correct"],
                   sk=round(r["sk"], 4), fix=None if k == "V11" else r["fix_v11"], brk=None if k == "V11" else r["brk_v11"])
        same = got == R6_REF[k]
        ok &= same
        print(f"  R6 {k}: {got} | 설계 2장 {R6_REF[k]} -> {'같음' if same else '다름'}")
        rows[k] = r
    pv = {k: (round(v["acc"], 3), round(v["auc"], 3)) for k, v in rows["V11"]["pairs"].items()}
    same = pv == R6_PAIRS_V11
    ok &= same
    print(f"  R6 V11 쌍별 {pv} -> {'같음' if same else '다름'}")
    return ok, rows


def make_fake(dst, logits_by_group):
    """selftest용 가짜 P0 폴더: 군마다 지정 로짓(전체 2,699행 OOF의 fold 0 행)과 같은 무작위 특징."""
    dst.mkdir(parents=True, exist_ok=True)
    eq = json.load(open(PAIRS / "eext_squares.json"))
    rng = np.random.default_rng(0)
    ft = rng.standard_normal((540, 64)).astype(np.float16)
    ef = rng.standard_normal((len(eq["eext_rows"]), 64)).astype(np.float16)
    for g, lo in logits_by_group.items():
        np.savez(dst / ("h14_stage1_fold0.npz" if g == "stage1" else f"h14_{g}_fold0.npz"), logits=lo[f0], feats=ft, idx=f0,
                 ids=D["ids"].astype(str)[f0], y=y[f0], fold=0, eext_logits=np.zeros((len(ef), 18), np.float32), eext_feats=ef,
                 eext_sha1=np.array(eq["eext_rows"]))


print("### H14 P0 평가 시작", time.strftime("%F %T"), "| selftest" if args.selftest else f"| {args.p0_dir}", flush=True)
print(f"V11 fold 0 SK BA {bas(y[f0], BASE_SK[f0]):.4f}, SK 오답 {len(V11_WRONG0)}개")
if args.selftest:
    print("== 재현 점검 (selftest)")
    ok6, rows = r6()
    st = OUT / "selftest"
    s43 = np.load(ROOT / "out/v12/H4/s43/ntl_lora_v12h4_s43_oof.npz")["oof"]
    s44 = np.load(ROOT / "out/v12/H4/s44/ntl_lora_v12h4_s44_oof.npz")["oof"]
    make_fake(st / "p0_same", {g: D["lora"] for g in ["stage1"] + GROUPS})
    res = evaluate(st / "p0_same", verbose=False)
    zero = all(abs(v) == 0 for s in SEEDS for v in res["delta"][s].values())
    ok5 = zero and all(res["delta"][s]["fix"] == 0 and res["delta"][s]["brk"] == 0 for s in SEEDS) and not res["p0"]
    print(f"  R5 H14_s = C0_s = V11: 모든 Δ 정확히 0 {zero}, 고침 = 망침 = 0 "
          f"{[(res['delta'][s]['fix'], res['delta'][s]['brk']) for s in SEEDS]}, P0 거짓 {not res['p0']} -> {'맞음' if ok5 else '틀림'}")
    make_fake(st / "p0_s43", {"stage1": D["lora"], "C0_42": D["lora"], "H14_42": s43, "C0_43": D["lora"], "H14_43": s44})
    res2 = evaluate(st / "p0_s43", verbose=True)
    fb = [(res2["delta"][s]["fix"], res2["delta"][s]["brk"]) for s in SEEDS]
    ok5b = (fb == [(4, 10), (4, 8)] and abs(res2["delta"][42]["ba"] - (rows["S43"]["ba"] - rows["V11"]["ba"])) < 1e-12
            and abs(res2["P0"]["P0-2"]["value"] - ((rows["S43"]["pair_acc"] + rows["S44"]["pair_acc"]) / 2 - rows["V11"]["pair_acc"])) < 1e-12)
    print(f"  R5b C0 = V11, H14_42 = S43, H14_43 = S44: 고침/망침 vs C0 {fb} (기대 R6 [(4, 10), (4, 8)]), Δ 단독 BA·쌍 정확도 평균 = R6 차 -> "
          f"{'맞음' if ok5b else '틀림'}")
    shutil.rmtree(st, ignore_errors=True)  # 이 selftest가 만든 가짜 폴더만 지움
    allok = ok6 and ok5 and ok5b
    print(f"  selftest {'통과' if allok else '실패'} (R5 {ok5}, R5b {ok5b}, R6 {ok6})")
    json.dump(dict(R5=ok5, R5b=ok5b, R6=ok6), open(OUT / "p0_eval_selftest.json", "w"), indent=1)
    if not allok:
        print("### H14 P0 평가 실패 (selftest)")
        sys.exit(1)
else:
    res = evaluate(args.p0_dir)
    json.dump(res, open(OUT / "p0.json", "w"), indent=1, ensure_ascii=False, default=float)
    print("저장:", OUT / "p0.json")
print(f"### H14 P0 평가 끝 ({(time.time() - T0) / 60:.1f}분)", flush=True)
