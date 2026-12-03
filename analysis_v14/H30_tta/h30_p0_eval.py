"""실험 14-H30 P0 평가 (design.md 4.2 B1~B7, 4.3 R1·R2·R3·R4, 4.4 판정 입력 줄, 3.3 T5). CPU만, 재학습 없음. 대회 지문 원문은 출력하지 않습니다.

입력 (out/v14/H30/, 이 PC GPU 실행 산출물): h30_fold0_logits.npz (ids, y, rows, B0, B0_f16, A, A_s1, A_s2, A_m3_d0~d4, A_ent, A_lr5,
  m3_rows_d0~d4), h30_adapt_fold0.json, h30_gpu.log (R2).
비교 (읽기만): V11 = out/v11/H4/ntl_deb_v11h4_oof.npz (md5 0a60a248…), n-gram·LoRA = analysis_v10/oof_v10.npz, fold = analysis_v4/oof_v4.npz.
B1 fold 0 단독 BA. B2 하이브리드 H_X = V11 DeBERTa OOF에서 fold 0 행만 X로 바꿈 -> h1lib Blend(분기별 온도 OOF NLL 최소, 0.6/0.2/0.2,
  회사 게이트 fold 밖 LR) -> sinkhorn_balance(ρ 0.35, 2,699행) -> argmax, fold 0 540행 SK BA, Δ = H_X − H_B0,
  fold 0 30프롬프트 단위 paired bootstrap 1,000회(seed 0) P(Δ > 0). B3 고침/망침 (H_B0 SK 기준). B4 엔트로피·라벨 분포·붕괴 표시.
  B5 A_m3 5개 평균·범위. B6 변형. B7 목표 4쌍 단독 쌍 AUC(log p(A) − log p(B)로 줄 세운 AUC).
R1 B0 단독 BA vs 0.6019 (규칙 4.3). R2 학습 로그. R3 NaN/inf, GradScaler 건너뜀. R4 H_V11 전체 SK 0.6446, M2 0.6420 (±0.0005).
  판정 입력 줄(B1~B3, P0-1~3)은 R4 점검 **앞에** 출력하고 JSON을 저장한 뒤 R4를 봅니다(이 PC는 BLAS 차이로 R4가 어긋날 수 있음).
--selftest (T5): 모든 적응 로짓을 B0로 바꿔 넣음 -> 모든 Δ 정확히 0, 고침 = 망침 = 0, R6(하이브리드 fold 0을 V11로 되돌리면 V11과 같음).
  h30_fold0_logits.npz가 없으면 B0 자리에 V11 fold 0 로짓을 씁니다(GPU 실행 전 점검용).
사용: $PY -I -W ignore analysis_v14/H30_tta/h30_p0_eval.py [--selftest]
끝 표시: "### H30 P0 평가 끝" (selftest: "### H30 P0 selftest 끝"), 실패: "### H30 P0 평가 실패".
"""
import argparse
import hashlib
import json
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12" / "H1_blend_w"))
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from h1lib import DEB_PATHS, LABELS, W_BASE, Blend, bas, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--dir", default=str(ROOT / "out/v14/H30"))
args = ap.parse_args()
P = Path(args.dir)
NPZ, AJSON, GLOG = P / "h30_fold0_logits.npz", P / "h30_adapt_fold0.json", P / "h30_gpu.log"
OUT_JSON = P / ("p0_eval_selftest.json" if args.selftest else "p0_eval.json")
FAIL = "### H30 P0 평가 실패"
T0 = time.time()
V11_F0, C0H5_F0, R1_TOL = 0.6019, 0.6148, 0.004
R4_REF, R4_TOL = dict(SK=0.6446, M2=0.6420), 0.0005
V11_MD5 = "0a60a248727c24690b0f29f8a5097108"
ARMS = ["A", "A_s1", "A_s2"] + [f"A_m3_d{d}" for d in range(5)] + ["A_ent", "A_lr5"]
PAIRS4 = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3")]
L2I = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
N_BOOT = 1000


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}분]", *a, flush=True)


def stop(msg, code=2):
    say(f"{FAIL}: {msg}")
    sys.exit(code)


def tf(v):
    return "참" if v else "거짓"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def fast_ba(y, p):
    """balanced accuracy (있는 라벨의 recall 평균). 중복 행(bootstrap)은 가중치처럼 셈 = sklearn과 같음."""
    tot = np.bincount(y, minlength=K)
    hit = np.bincount(y[p == y], minlength=K)
    m = tot > 0
    return float((hit[m] / tot[m]).mean())


def ent_stats(X):
    """온도 1 softmax의 평균 H(p_i), H(p̄), argmax 라벨 수 (최대·최소·카이제곱(기대 = 행 수 / 18)·최다 라벨 몫)."""
    lp = lsm(X.astype(np.float64))
    p = np.exp(lp)
    h = -(p * lp).sum(1)
    pbar = p.mean(0)
    hb = float(-(pbar * np.log(pbar)).sum())
    cnt = np.bincount(X.argmax(1), minlength=K)
    e = len(X) / K
    return dict(ent=float(h.mean()), ent_bar=hb, cnt_max=int(cnt.max()), cnt_min=int(cnt.min()), chi2=float(((cnt - e) ** 2 / e).sum()),
                top_share=float(cnt.max() / len(X)), top_label=LABELS[int(cnt.argmax())])


def pair_auc(X, y, a, b):
    lp = lsm(X.astype(np.float64))
    ia, ib = L2I[a], L2I[b]
    m = np.isin(y, [ia, ib])
    return float(roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib]))


def r2_check():
    """R2: Stage 2 로그 (행 2,159, 스텝 270, warmup 27, lr 1e-5 / 2e-4, 배치 seed 42, 시작 md5, float16, fold = oof_v4)."""
    if not GLOG.exists():
        say(f"R2: {GLOG} 없음 -> 건너뜀")
        return None, {}
    s = GLOG.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\[deb-stage2-fold0\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e+-]+) / 헤드 ([\d.e+-]+) \| 배치 seed (\d+)", s)
    mm = re.search(r"시작 가중치 .* md5 ([0-9a-f]{32})", s)
    mp = re.search(r"연산 정밀도 (\S+)", s)
    mf = re.search(r"fold별 검증 행 수: (\[[\d, ]+\])", s)
    mdone = re.search(r"\[deb-stage2-fold0\] 완료: (\d+)스텝, 비정상 손실로 건너뜀 (\d+)회, fp16 overflow로 건너뛴 갱신 (\d+)회", s)
    items = [("행", m and m.group(1) == "2,159", m and m.group(1)), ("스텝", m and m.group(2) == "270", m and m.group(2)),
             ("warmup", m and m.group(3) == "27", m and m.group(3)),
             ("lr 본체/헤드", m and float(m.group(4)) == 1e-5 and float(m.group(5)) == 2e-4, m and f"{m.group(4)} / {m.group(5)}"),
             ("배치 seed", m and m.group(6) == "42", m and m.group(6)),
             ("시작 md5", mm and mm.group(1) == "7e8c71a25a23d3d0ec04957bab563d6c", mm and mm.group(1)),
             ("연산 정밀도", mp and mp.group(1) == "torch.float16", mp and mp.group(1)),
             ("fold = oof_v4", mf and mf.group(1) == "[540, 540, 540, 539, 540]", mf and mf.group(1)),
             ("Stage 2 끝까지", mdone and mdone.group(1) == "270", mdone and mdone.group(0))]
    for k, okk, txt in items:
        say(f"  R2 {k}: {txt} -> {'맞음' if okk else '틀림'}")
    ok = all(bool(o) for _, o, _ in items)
    say(f"  R2 -> {'맞음' if ok else '틀림'}")
    return ok, {k: str(t) for k, _, t in items}


def main():
    say(f"== H30 P0 평가 시작 ({'selftest T5' if args.selftest else '본'}) ==")
    if md5(DEB_PATHS["H4"]) != V11_MD5:
        stop("V11 OOF md5 다름")
    D = load_base()
    y, folds, pid = D["y"], D["folds"], D["pid"]
    N = len(y)
    v11 = load_deb(DEB_PATHS["H4"], D).astype(np.float32)
    f0 = folds[0][1]
    yf = y[f0]
    res = {"mode": "selftest" if args.selftest else "main"}
    info = {}
    if NPZ.exists():
        z = np.load(NPZ)
        say(f"입력 {NPZ.relative_to(ROOT)}: {NPZ.stat().st_size:,}B, md5 {md5(NPZ)}, 수정 {time.strftime('%F %T', time.localtime(NPZ.stat().st_mtime))}, "
            f"키 {sorted(z.files)}")
        if not ((z["ids"] == D["ids"][f0]).all() and (z["y"] == yf).all() and (z["rows"] == f0).all()):
            stop("npz ids/y/rows가 oof_v4 fold 0과 다름")
        L = {k: z[k].astype(np.float32) for k in z.files if k in ["B0", "B0_f16"] + ARMS}
        m3rows = {k: z[k] for k in z.files if k.startswith("m3_rows")}
        if AJSON.exists():
            info = json.loads(AJSON.read_text())
    elif args.selftest:
        say(f"{NPZ} 없음: selftest는 B0 자리에 V11 fold 0 로짓을 씁니다.")
        L, m3rows = {"B0": v11[f0].copy()}, {}
    else:
        stop(f"{NPZ} 없음")
    if "B0" not in L:
        stop("B0 없음")
    if args.selftest:
        L = {k: L["B0"].copy() for k in ["B0"] + ARMS}
        say("T5: 모든 적응 로짓 = B0")
    arms = [a for a in ARMS if a in L]
    missing = [a for a in ARMS if a not in L]
    if missing:
        say(f"주의: 없는 변형 {missing} (GPU 실행이 멈췄을 수 있음)")
    if "A" not in L:
        stop("A 없음")

    # ---- R2, R3
    if not args.selftest:
        r2, r2d = r2_check()
        res["R2"] = dict(ok=r2, items=r2d)
    bad = {k: int((~np.isfinite(v)).sum()) for k, v in L.items()}
    sk = {k: v.get("skipped") for k, v in info.get("variants", {}).items()}
    r3 = all(v == 0 for v in bad.values()) and (args.selftest or (sk.get("A") is not None and sk["A"] <= 3))
    say(f"R3 로짓 NaN/inf 개수 {bad} | 적응 30스텝 GradScaler 건너뜀 {sk} (A ≤ 3) -> {'맞음' if r3 else '틀림'}"
        + ("" if args.selftest or all((v or 0) <= 3 for v in sk.values()) else " | 건너뜀 > 3인 변형 있음: S2에 알림"))
    res["R3"] = dict(ok=r3, nonfinite=bad, skipped=sk)
    if "B0_vs_B0_f16" in info:
        say(f"참고: B0(메모리 모델) vs B0_f16(저장 파일 다시 읽음) {info['B0_vs_B0_f16']}")

    # ---- R1
    b1 = {k: bas(yf, L[k].argmax(1)) for k in L}
    b1["V11"] = bas(yf, v11[f0].argmax(1))
    d = b1["B0"] - V11_F0
    lo, hi = min(V11_F0, C0H5_F0) - R1_TOL, max(V11_F0, C0H5_F0) + R1_TOL
    r1 = "맞음" if abs(d) <= R1_TOL else ("재학습 잡음 범위" if lo <= b1["B0"] <= hi else "범위 밖")
    dis = float((L["B0"].argmax(1) != v11[f0].argmax(1)).mean())
    say(f"R1 B0 fold 0 단독 BA {b1['B0']:.4f} vs V11 {V11_F0} (재계산 {b1['V11']:.4f}) -> 차이 {d:+.4f} -> {r1} "
        f"(±{R1_TOL} 맞음, [{lo:.4f}, {hi:.4f}] 재학습 잡음 범위) | 참고: B0 vs V11 1순위 불일치율 {dis:.4f} (알려진 약 0.16)")
    res["R1"] = dict(b0=b1["B0"], v11=b1["V11"], diff=d, verdict=r1, top1_disagree=dis)
    if r1 == "범위 밖" and not args.selftest:
        say("R1 범위 밖: 설계 4.3 규칙에 따라 판정하지 않음(아래 숫자는 참고). S3가 S2에 알림.")

    # ---- B2 하이브리드
    cache = {}

    def run_hyb(name, X0):
        deb = v11.copy()
        deb[f0] = X0
        b = Blend(D["ng"], D["lora"], deb, y, folds)
        G = b.gate(b.blend(W_BASE))
        S = sinkhorn_balance(G)
        cache[name] = dict(sk=S.argmax(1), gate=G.argmax(1), T=b.T)
        return cache[name]
    t = time.time()
    run_hyb("V11", v11[f0])
    for k in ["B0"] + arms + (["B0_f16"] if "B0_f16" in L else []):
        run_hyb(k, L[k])
    run_hyb("back", v11[f0])  # R6: 하이브리드 fold 0을 V11로 되돌림 (= V11과 같은 계산 경로를 다시)
    say(f"하이브리드 {len(cache)}개 Blend·게이트·SK {time.time() - t:.0f}초 | 온도 V11 {cache['V11']['T']} / B0 {cache['B0']['T']} / A {cache['A']['T']}")
    r6 = bool((cache["back"]["sk"] == cache["V11"]["sk"]).all())
    say(f"R6 하이브리드 fold 0을 V11 로짓으로 되돌리면 SK 예측이 V11과 같음 -> {'맞음' if r6 else '틀림'}")
    if not r6:
        stop("R6 어긋남 (코드 문제)")
    skf = {k: fast_ba(yf, v["sk"][f0]) for k, v in cache.items()}

    # bootstrap (fold 0 30프롬프트 단위)
    pf = pid[f0]
    up = np.unique(pf)
    rows_of = [np.where(pf == p)[0] for p in up]
    rng = np.random.default_rng(0)
    picks = [np.concatenate([rows_of[i] for i in rng.integers(0, len(up), len(up))]) for _ in range(N_BOOT)]

    def boot(xa, xb):
        pa_, pb_ = cache[xa]["sk"][f0], cache[xb]["sk"][f0]
        ds = np.array([fast_ba(yf[r], pa_[r]) - fast_ba(yf[r], pb_[r]) for r in picks])
        return dict(p=float((ds > 0).mean()), lo=float(np.quantile(ds, 0.025)), hi=float(np.quantile(ds, 0.975)))

    def fixbrk(xa, xb):
        pa_, pb_ = cache[xa]["sk"][f0], cache[xb]["sk"][f0]
        return int(((pb_ != yf) & (pa_ == yf)).sum()), int(((pb_ == yf) & (pa_ != yf)).sum()), int((pa_ != pb_).sum())

    # ---- B1·B2·B3 (판정 입력)
    say(f"B1 fold 0 DeBERTa 단독 BA (argmax, 540행): A {b1['A']:.4f} vs B0 {b1['B0']:.4f} -> A − B0 {b1['A'] - b1['B0']:+.4f} | "
        f"참고 V11 {b1['V11']:.4f} (기대 0.6019)")
    dA = skf["A"] - skf["B0"]
    bA = boot("A", "B0")
    bAV, bBV = boot("A", "V11"), boot("B0", "V11")
    say(f"B2 교체 블렌드 SK fold 0 (540행) BA: H_A {skf['A']:.4f} vs H_B0 {skf['B0']:.4f} -> Δ(H_A − H_B0) {dA:+.4f} ({dA:+.6f}) | "
        f"bootstrap(30프롬프트, {N_BOOT}회, seed 0) P(Δ > 0) {bA['p']:.3f}, 95% [{bA['lo']:+.4f}, {bA['hi']:+.4f}]")
    say(f"   참고: H_V11 {skf['V11']:.4f} | H_A − V11 {skf['A'] - skf['V11']:+.4f} (P {bAV['p']:.3f}) | H_B0 − V11 {skf['B0'] - skf['V11']:+.4f} "
        f"(P {bBV['p']:.3f}) | 게이트 뒤 fold 0: H_A {fast_ba(yf, cache['A']['gate'][f0]):.4f} / H_B0 {fast_ba(yf, cache['B0']['gate'][f0]):.4f} "
        f"| 전체 2,699행 SK: H_A {bas(y, cache['A']['sk']):.4f} / H_B0 {bas(y, cache['B0']['sk']):.4f} / H_V11 {bas(y, cache['V11']['sk']):.4f}")
    fx, bk, ch = fixbrk("A", "B0")
    say(f"B3 fold 0 SK (H_B0 기준 -> H_A): 예측이 바뀐 지문 {ch} | 고침 {fx} | 망침 {bk}")
    res["B1"] = b1
    res["B2"] = dict(sk=skf, delta_A_B0=dA, boot_A_B0=bA, delta_A_V11=skf["A"] - skf["V11"], boot_A_V11=bAV,
                     delta_B0_V11=skf["B0"] - skf["V11"], boot_B0_V11=bBV,
                     gate_f0={k: fast_ba(yf, v["gate"][f0]) for k, v in cache.items()},
                     sk_all={k: bas(y, v["sk"]) for k, v in cache.items()})
    res["B3"] = dict(fix=fx, brk=bk, changed=ch)
    p1, p2, p3 = dA > 0, fx > bk, b1["A"] >= b1["B0"]
    res.update({"P0-1": bool(p1), "P0-2": bool(p2), "P0-3": bool(p3)})
    say(f"P0-1 입력: B2 Δ(H_A − H_B0) {dA:+.4f} > 0 -> {tf(p1)}")
    say(f"P0-2 입력: B3 고침 {fx} > 망침 {bk} -> {tf(p2)}")
    say(f"P0-3 입력: B1 단독 BA(A) {b1['A']:.4f} ≥ 단독 BA(B0) {b1['B0']:.4f} -> {tf(p3)}")
    print(f"P0 입력 줄: P0-1 {tf(p1)} (Δ {dA:+.4f}) | P0-2 {tf(p2)} (고침 {fx} / 망침 {bk}) | P0-3 {tf(p3)} "
          f"({b1['A']:.4f} vs {b1['B0']:.4f}) | R1 {r1} | 셋 다 참: {tf(p1 and p2 and p3)}", flush=True)

    # ---- B4 엔트로피·라벨 분포
    say("== B4 엔트로피·라벨 분포 (기제, 판정 안 함; 기대 라벨 수 540/18 = 30) ==")
    E = {k: ent_stats(L[k]) for k in ["B0"] + arms}
    E["V11"] = ent_stats(v11[f0])
    col = {}
    for k in ["V11", "B0"] + arms:
        e = E[k]
        c = k not in ("V11", "B0") and (e["cnt_max"] >= 60 or e["ent"] < 0.5 * E["B0"]["ent"])
        col[k] = bool(c)
        say(f"  {k:8s}: 평균 H(p_i) {e['ent']:.4f} | H(p̄) {e['ent_bar']:.4f} | argmax 라벨 수 최대 {e['cnt_max']} ({e['top_label']}) / 최소 {e['cnt_min']} | "
            f"카이제곱 {e['chi2']:.1f} | 최다 몫 {e['top_share']:.4f}" + (" | 붕괴 표시" if c else ""))
    say(f"B4 붕괴 표시 (argmax 한 라벨 ≥ 60행 또는 평균 엔트로피 < B0의 절반): A {'있음' if col['A'] else '없음'} | 변형 "
        + ", ".join(f"{k} {'있음' if col[k] else '없음'}" for k in arms if k != "A"))
    res["B4"] = dict(stats=E, collapse=col)

    # ---- B5·B6 변형
    say("== B5·B6 변형 (보고만, 판정 안 함): 단독 BA | SK fold 0 Δ(H_X − H_B0) P(Δ>0) | 고침/망침 (H_B0 기준) ==")
    V = {}
    for k in arms:
        fx_, bk_, ch_ = fixbrk(k, "B0")
        bb = boot(k, "B0")
        V[k] = dict(b1=b1[k], b1_d=b1[k] - b1["B0"], sk=skf[k], d=skf[k] - skf["B0"], p=bb["p"], fix=fx_, brk=bk_, changed=ch_)
        n_ad = info.get("variants", {}).get(k, {}).get("n_adapt")
        say(f"  {k:8s}: 단독 {b1[k]:.4f} ({b1[k] - b1['B0']:+.4f}) | SK {skf[k]:.4f} Δ {skf[k] - skf['B0']:+.4f} P {bb['p']:.3f} | "
            f"고침 {fx_} / 망침 {bk_} (바뀜 {ch_}) | 적응 집합 {n_ad}행")
    m3 = [k for k in arms if k.startswith("A_m3")]
    if m3:
        def agg(key):
            v = np.array([V[k][key] for k in m3], dtype=float)
            return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
        B5 = {key: agg(key) for key in ("b1", "b1_d", "d", "fix", "brk")}
        say(f"B5 A_m3 {len(m3)}개 (적응 집합 90행): 단독 BA 평균 {B5['b1']['mean']:.4f} [{B5['b1']['min']:.4f}, {B5['b1']['max']:.4f}] "
            f"(− B0 평균 {B5['b1_d']['mean']:+.4f}) | SK Δ 평균 {B5['d']['mean']:+.4f} [{B5['d']['min']:+.4f}, {B5['d']['max']:+.4f}] | "
            f"고침 평균 {B5['fix']['mean']:.1f} / 망침 평균 {B5['brk']['mean']:.1f} || A(540행): 단독 {b1['A']:.4f} ({b1['A'] - b1['B0']:+.4f}), "
            f"SK Δ {dA:+.4f}, 고침 {fx} / 망침 {bk}")
        res["B5"] = B5
        if m3rows:
            say("  A_m3 적응 행 (train.csv 행 번호, 앞 5개): " + " | ".join(f"{k}: {v[:5].tolist()} ({len(v)}행)" for k, v in sorted(m3rows.items())))
    res["B6"] = V
    if "B0_f16" in L:
        fx_, bk_, ch_ = fixbrk("B0_f16", "B0")
        say(f"참고 B0_f16 (저장 파일에서 다시 읽은 적응 없는 모델): 단독 {b1['B0_f16']:.4f} | SK {skf['B0_f16']:.4f} (Δ vs B0 {skf['B0_f16'] - skf['B0']:+.4f}) "
            f"| 바뀜 {ch_} | A의 SK Δ를 B0_f16 기준으로: {skf['A'] - skf['B0_f16']:+.4f}, 단독 {b1['A'] - b1['B0_f16']:+.4f}")
        res["B0_f16"] = dict(b1=b1["B0_f16"], sk=skf["B0_f16"], changed=ch_, dA_sk=skf["A"] - skf["B0_f16"])

    # ---- B7 목표 4쌍
    say("== B7 목표 4쌍 fold 0 단독 쌍 AUC (log p(A) − log p(B)로 줄 세운 AUC) ==")
    B7 = {}
    for a, b in PAIRS4:
        B7[f"{a}|{b}"] = {k: pair_auc(L[k] if k in L else v11[f0], yf, a, b) for k in ["V11", "B0", "A"]}
        r = B7[f"{a}|{b}"]
        say(f"  {a} · {b}: A {r['A']:.4f} vs B0 {r['B0']:.4f} -> {r['A'] - r['B0']:+.4f} | V11 {r['V11']:.4f}")
    res["B7"] = B7

    # ---- 시간 (설계 4.5 입력)
    if info:
        va = info.get("variants", {}).get("A", {})
        say(f"시간: Stage 2 fold 0 {info.get('stage2_secs', float('nan')) / 60:.1f}분 | A 적응 30스텝 {va.get('adapt_secs', float('nan')):.1f}초 | "
            f"A 예측 {va.get('predict_rows_per_s', float('nan')):.1f}행/초 (deb_predict 배치 32) | 배치 64 순전파 {info.get('fwd64_rows_per_s', float('nan')):.1f}행/초 | "
            f"540행 토크나이즈 {info.get('tokenize_secs_540', float('nan')):.2f}초 | LayerNorm 파라미터 {info.get('n_ln_params')}개 "
            f"({info.get('n_ln_modules')}모듈)")

    # ---- T5 (selftest)
    if args.selftest:
        allz = all(V[k]["d"] == 0 and V[k]["b1_d"] == 0 and V[k]["fix"] == 0 and V[k]["brk"] == 0 for k in arms) and dA == 0 and fx == bk == 0
        res["T5"] = bool(allz and r6)
        say(f"T5 A = B0 -> 모든 Δ 정확히 0, 고침 = 망침 = 0: {'맞음' if allz else '틀림'} | R6 {'맞음' if r6 else '틀림'}")

    # ---- R4 (마지막: 판정 입력 줄은 이미 출력됨)
    sk_v, m2_v = bas(y, cache["V11"]["sk"]), bas(y, cache["V11"]["gate"])
    r4 = abs(sk_v - R4_REF["SK"]) <= R4_TOL and abs(m2_v - R4_REF["M2"]) <= R4_TOL
    say(f"R4 H_V11 전체 2,699행: SK {sk_v:.4f} (기대 0.6446) | M2 게이트 뒤 {m2_v:.4f} (기대 0.6420) | ±{R4_TOL} -> {'맞음' if r4 else '틀림'}")
    res["R4"] = dict(ok=bool(r4), sk=sk_v, m2=m2_v)
    res["R6"] = r6
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON}")
    if args.selftest:
        if not res["T5"]:
            stop("T5 어긋남", 1)
        say("### H30 P0 selftest 끝" + ("" if r4 else " (R4 틀림: 이 PC BLAS 차이일 수 있음, 서버 값으로 판단)"))
        return
    if not r4:
        stop("R4 어긋남 (판정 입력 줄은 위에 있음; 이 PC면 BLAS 차이일 수 있음, 서버 값으로 판단)")
    say("### H30 P0 평가 끝")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
