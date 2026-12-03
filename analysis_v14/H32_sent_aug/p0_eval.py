"""실험 14-H32 P0 평가 (design.md 4장 지표, 5장 P0-1~3, 5.1 R1·R2·R3·R4·R5). CPU만, 재학습 없음. 대회 지문 원문은 출력하지 않습니다.
틀: analysis_v14/H30_tta/h30_p0_eval.py (하이브리드 B2, 고침/망침 B3, 쌍 AUC B7, R4), 4쌍 쌍 안 정확도는 analysis_v14/H14_pair_supcon/p0_eval.py 정의.

입력 (out/v14/H32/p0/, Kaggle 커널 ntl-v14h32-p0 산출물): h32_fold0_logits.npz (ids, y, rows, C0_42, H32_42, C0_1042, H32_1042, C0r_42, H32sh_42,
  <군>_shufval, shufval_changed), h32_fold0_info.json (군별 학습 정보·곡선), h32_gpu0.log·h32_gpu1.log (R2).
비교 (읽기만): V11 = out/v11/H4/ntl_deb_v11h4_oof.npz (md5 0a60a248…), n-gram·LoRA = analysis_v10/oof_v10.npz, fold = analysis_v4/oof_v4.npz.
지표 (설계 4장): 단독 BA (fold 0 540행 argmax) | 교체 블렌드 fold 0 SK: V11 DeBERTa OOF의 fold 0 행만 군 X 로짓으로 바꾼 H_X -> h1lib Blend
  (분기별 온도, 0.6/0.2/0.2, 회사 게이트) -> sinkhorn_balance(ρ 0.35, 2,699행) -> argmax -> fold 0 BA; Δ = H_{H32_s} − H_{C0_s};
  fold 0 30프롬프트 paired bootstrap 1,000회(seed 0) P(Δ > 0) | 고침/망침 (H_{C0_s} SK 오답 -> H_{H32_s} 정답, 반대), 두 시드 합 |
  4쌍 쌍 안 정확도(정답이 A·B인 행에서 z[A] > z[B]가 정답 쪽인 비율, 4쌍 240판단 합)·쌍 AUC 4쌍 평균 |
  기제 ① 검증 곡선 ② 원본 단어 수 3분위별 단독 BA Δ ③ 순서 민감도(섞은 검증판과 1순위 일치율·평균 KL) ④ C0_42 − C0_1042 ⑤ H32_42 − C0r_42, H32_42 − H32sh_42.
P0 (설계 5장): P0-1 단독 BA Δ 두 시드 평균 ≥ 0 | P0-2 SK Δ 두 시드 평균 > 0 | P0-3 두 시드 합 고침 > 망침. 판정 입력 줄은 R4 점검 앞에 출력.
--selftest (R5): H32_s·C0r·H32sh 로짓 = C0_s 로짓 -> 모든 Δ 정확히 0, 고침 = 망침 = 0. npz가 없으면 C0 두 시드 자리에 V11 fold 0 로짓.
사용: .venv/bin/python -I -W ignore analysis_v14/H32_sent_aug/p0_eval.py [--selftest] [--dir out/v14/H32/p0]
끝 표시: "### H32 P0 평가 끝" (selftest: "### H32 P0 selftest 끝"), 실패: "### H32 P0 평가 실패".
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
ap.add_argument("--dir", default=str(ROOT / "out/v14/H32/p0"))
args = ap.parse_args()
P = Path(args.dir)
NPZ, IJSON = P / "h32_fold0_logits.npz", P / "h32_fold0_info.json"
LOGS = [P / "h32_gpu0.log", P / "h32_gpu1.log"]
OUT_JSON = ROOT / "out/v14/H32" / ("p0_eval_selftest.json" if args.selftest else "p0_eval.json")
FAIL = "### H32 P0 평가 실패"
T0 = time.time()
V11_F0, C0H5_F0, R1_TOL = 0.6019, 0.6148, 0.004
R4_REF, R4_TOL = dict(SK=0.6446, M2=0.6420), 0.0005
V11_MD5 = "0a60a248727c24690b0f29f8a5097108"
STAGE1_MD5 = "7e8c71a25a23d3d0ec04957bab563d6c"
SEEDS = [42, 1042]
ARMS = ["C0_42", "H32_42", "C0_1042", "H32_1042", "C0r_42", "H32sh_42"]
JUDGE = ["C0_42", "H32_42", "C0_1042", "H32_1042"]
# 설계 5.1 R2: (행, 스텝, warmup)
R2_EXP = {"C0": ("2,159", "270", "27"), "H32": ("6,103", "764", "76"), "C0r": ("2,159", "810", "81"), "H32sh": ("4,281", "536", "53")}
PAIRS4 = [("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("glm-5.3", "glm-5.3-flash"), ("gemini-3.7-flash", "gemini-3.8-flash")]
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


def pair_stats(z, yy):
    """H14 p0_eval pair_stats와 같은 정의. z: fold 0 로짓 [540 × 18]. 반환 (쌍별, 4쌍 합친 쌍 안 정확도, 쌍 AUC 4쌍 평균)."""
    out, hit, n = {}, 0.0, 0
    for a, b in PAIRS4:
        ia, ib = L2I[a], L2I[b]
        r = np.isin(yy, [ia, ib])
        d = z[r, ia] - z[r, ib]
        acc = np.mean((d > 0) == (yy[r] == ia))
        auc = roc_auc_score(yy[r] == ia, d)
        out[f"{a}|{b}"] = dict(acc=float(acc), auc=float(auc), n=int(r.sum()))
        hit += acc * r.sum()
        n += r.sum()
    return out, float(hit / n), float(np.mean([v["auc"] for v in out.values()])), int(n)


def order_sens(z, zs, changed):
    """기제 ③: 섞인 행에서 원본 로짓과 섞은 판 로짓의 1순위 일치율, 평균 KL(p_원본 ‖ p_섞음) (온도 1)."""
    a, b = lsm(z[changed].astype(np.float64)), lsm(zs[changed].astype(np.float64))
    return dict(top1_agree=float((a.argmax(1) == b.argmax(1)).mean()), kl=float((np.exp(a) * (a - b)).sum(1).mean()), n=int(changed.sum()))


def r2_check():
    """R2: 학습 로그 (군마다 행·스텝·warmup·lr·배치 seed·완료 스텝·비정상 손실, 공통 시작 md5·연산 정밀도·fold·증강 md5)."""
    txt = ""
    for p in LOGS:
        if p.exists():
            txt += p.read_text(encoding="utf-8", errors="replace")
        else:
            say(f"R2: {p} 없음")
    if not txt:
        return None, {}, {}
    items, skipped = [], {}
    for tag in ARMS:
        name, seed = tag.rsplit("_", 1)
        m = re.search(rf"\[deb-stage2-fold0-{tag}\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e+-]+) / 헤드 ([\d.e+-]+) \| 배치 seed (\d+)", txt)
        md = re.search(rf"\[deb-stage2-fold0-{tag}\] 완료: (\d+)스텝, 비정상 손실로 건너뜀 (\d+)회, fp16 overflow로 건너뛴 갱신 (\d+)회", txt)
        er, es, ew = R2_EXP[name]
        good = bool(m and (m.group(1), m.group(2), m.group(3)) == (er, es, ew) and float(m.group(4)) == 1e-5 and float(m.group(5)) == 2e-4
                    and m.group(6) == str(42 + (1000 if seed == "1042" else 0)) and md and md.group(1) == es)
        items.append((tag, good, f"{m.group(0).split('] ', 1)[1] if m else '줄 없음'} | {md.group(0).split('] ', 1)[1] if md else '완료 줄 없음'}"))
        if md:
            skipped[tag] = dict(skipped=int(md.group(2)), overflow=int(md.group(3)))
    mm = re.findall(r"시작 가중치 .* md5 ([0-9a-f]{32})", txt)
    mp = re.findall(r"연산 정밀도 (\S+)", txt)
    mf = re.findall(r"fold별 검증 행 수: (\[[\d, ]+\])", txt)
    ma = re.findall(r"증강 파일 .* md5 ([0-9a-f]{32}) \(manifest ([0-9a-f]{32})\) -> (\S+)", txt)
    items += [("시작 md5", len(mm) == 2 and all(x == STAGE1_MD5 for x in mm), mm),
              ("연산 정밀도", len(mp) == 2 and all(x == "torch.float16" for x in mp), mp),
              ("fold = oof_v4", len(mf) == 2 and all(x == "[540, 540, 540, 539, 540]" for x in mf), mf),
              ("증강 md5 = manifest", len(ma) == 2 and all(a == b and c == "같음" for a, b, c in ma), [a for a, _, _ in ma])]
    for k, okk, t in items:
        say(f"  R2 {k}: {t} -> {'맞음' if okk else '틀림'}")
    ok = all(o for _, o, _ in items)
    say(f"  R2 -> {'맞음' if ok else '틀림 (멈춤, 원인 찾기: S2에 알림)'}")
    return ok, {k: str(t) for k, _, t in items}, skipped


def main():
    say(f"== H32 P0 평가 시작 ({'selftest R5' if args.selftest else '본'}) ==")
    if md5(DEB_PATHS["H4"]) != V11_MD5:
        stop("V11 OOF md5 다름")
    D = load_base()
    y, folds, pid = D["y"], D["folds"], D["pid"]
    v11 = load_deb(DEB_PATHS["H4"], D).astype(np.float32)
    f0 = folds[0][1]
    yf = y[f0]
    res = {"mode": "selftest" if args.selftest else "main"}
    info = json.loads(IJSON.read_text()) if IJSON.exists() else {}
    changed = None
    if NPZ.exists():
        z = np.load(NPZ)
        say(f"입력 {NPZ}: {NPZ.stat().st_size:,}B, md5 {md5(NPZ)}, 수정 {time.strftime('%F %T', time.localtime(NPZ.stat().st_mtime))}, 키 {sorted(z.files)}")
        if not ((z["ids"] == D["ids"][f0]).all() and (z["y"] == yf).all() and (z["rows"] == f0).all()):
            stop("npz ids/y/rows가 oof_v4 fold 0과 다름")
        L = {k: z[k].astype(np.float32) for k in ARMS if k in z.files}
        S = {k: z[f"{k}_shufval"].astype(np.float32) for k in ARMS if f"{k}_shufval" in z.files}
        if "shufval_changed" in z.files:
            changed = z["shufval_changed"].astype(bool)
    elif args.selftest:
        say(f"{NPZ} 없음: selftest는 C0 두 시드 자리에 V11 fold 0 로짓을 씁니다.")
        L, S = {"C0_42": v11[f0].copy(), "C0_1042": v11[f0].copy()}, {}
    else:
        stop(f"{NPZ} 없음")
    if args.selftest:
        for k in ARMS:
            if k != "C0_42" and k != "C0_1042":
                L[k] = L["C0_" + k.rsplit("_", 1)[1]].copy() if k.endswith("1042") else L["C0_42"].copy()
                if S:
                    S[k] = S["C0_" + k.rsplit("_", 1)[1]].copy() if k.endswith("1042") else S["C0_42"].copy()
        say("R5: H32_s·C0r_42·H32sh_42 로짓 = 같은 시드 C0 로짓")
    missing = [k for k in JUDGE if k not in L]
    if missing:
        stop(f"판정 군 없음 {missing} (설계 3.3: 판정 군 4개가 없으면 판정하지 않음)")
    arms = [k for k in ARMS if k in L]
    say(f"군: {arms} | 없는 보고용 군: {[k for k in ARMS if k not in L]}")

    # ---- R2, R3
    skipped = {}
    if not args.selftest:
        r2, r2d, skipped = r2_check()
        res["R2"] = dict(ok=r2, items=r2d)
    bad = {k: int((~np.isfinite(v)).sum()) for k, v in list(L.items()) + [(k + "_shufval", v) for k, v in S.items()]}
    sk_tot = {k: v["skipped"] for k, v in skipped.items()}
    r3 = all(v == 0 for v in bad.values()) and all(v == 0 for v in sk_tot.values())
    say(f"R3 로짓 NaN/inf 개수 {bad} | 비정상 손실 건너뜀 {sk_tot} | fp16 overflow 건너뛴 갱신 {({k: v['overflow'] for k, v in skipped.items()})} -> {'0 (맞음)' if r3 else '0 아님'}"
        + (" | 건너뜀 > 3인 군 있음: S2에 알림" if any(v > 3 for v in sk_tot.values()) else ""))
    res["R3"] = dict(ok=bool(r3), nonfinite=bad, skipped=skipped)

    # ---- 단독 BA, R1
    b1 = {k: bas(yf, L[k].argmax(1)) for k in arms}
    b1["V11"] = bas(yf, v11[f0].argmax(1))
    d = b1["C0_42"] - V11_F0
    lo, hi = min(V11_F0, C0H5_F0) - R1_TOL, max(V11_F0, C0H5_F0) + R1_TOL
    r1 = "맞음" if abs(d) <= R1_TOL else ("재학습 잡음 범위" if lo <= b1["C0_42"] <= hi else "범위 밖")
    say(f"R1 C0_42 fold 0 단독 BA {b1['C0_42']:.4f} vs V11 {V11_F0} (재계산 {b1['V11']:.4f}) -> 차이 {d:+.4f} -> {r1} "
        f"(±{R1_TOL} 맞음, [{lo:.4f}, {hi:.4f}] 재학습 잡음 범위) | 참고: C0_42 vs V11 1순위 불일치율 {float((L['C0_42'].argmax(1) != v11[f0].argmax(1)).mean()):.4f}")
    res["R1"] = dict(c0_42=b1["C0_42"], v11=b1["V11"], diff=d, verdict=r1)
    if r1 == "범위 밖" and not args.selftest:
        say("R1 범위 밖: 설계 5.1 규칙에 따라 판정하지 않음(아래 숫자는 참고). S3가 S2에 알림.")

    # ---- 하이브리드
    cache = {}

    def run_hyb(name, X0):
        deb = v11.copy()
        deb[f0] = X0
        b = Blend(D["ng"], D["lora"], deb, y, folds)
        G = b.gate(b.blend(W_BASE))
        Sk = sinkhorn_balance(G)
        cache[name] = dict(sk=Sk.argmax(1), gate=G.argmax(1), T=b.T)
    t = time.time()
    run_hyb("V11", v11[f0])
    for k in arms:
        run_hyb(k, L[k])
    run_hyb("back", v11[f0])
    say(f"하이브리드 {len(cache)}개 Blend·게이트·SK {time.time() - t:.0f}초 | 온도 V11 {cache['V11']['T']} / C0_42 {cache['C0_42']['T']} / H32_42 {cache['H32_42']['T']}")
    r6 = bool((cache["back"]["sk"] == cache["V11"]["sk"]).all())
    say(f"참고 하이브리드 fold 0을 V11 로짓으로 되돌리면 SK 예측이 V11과 같음 -> {'맞음' if r6 else '틀림'}")
    if not r6:
        stop("하이브리드 되돌림 어긋남 (코드 문제)")
    skf = {k: fast_ba(yf, v["sk"][f0]) for k, v in cache.items()}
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

    # ---- 판정 입력 (시드별)
    say("== 시드별 (H32_s − C0_s) ==")
    per = {}
    for s in SEEDS:
        h, c = f"H32_{s}", f"C0_{s}"
        bb = boot(h, c)
        fx, bk, ch = fixbrk(h, c)
        per[s] = dict(b1_h32=b1[h], b1_c0=b1[c], d_b1=b1[h] - b1[c], sk_h32=skf[h], sk_c0=skf[c], d_sk=skf[h] - skf[c], boot=bb,
                      fix=fx, brk=bk, changed=ch, d_sk_h32_v11=skf[h] - skf["V11"], d_sk_c0_v11=skf[c] - skf["V11"],
                      p_h32_v11=boot(h, "V11")["p"])
        say(f"  시드 {s}: 단독 BA H32 {b1[h]:.4f} vs C0 {b1[c]:.4f} -> Δ {b1[h] - b1[c]:+.4f} | 교체 블렌드 SK fold 0 H_H32 {skf[h]:.4f} vs H_C0 {skf[c]:.4f} "
            f"-> Δ {skf[h] - skf[c]:+.4f} ({skf[h] - skf[c]:+.6f}), bootstrap(30프롬프트, {N_BOOT}회, seed 0) P(Δ > 0) {bb['p']:.3f}, 95% [{bb['lo']:+.4f}, {bb['hi']:+.4f}] "
            f"| 고침 {fx} / 망침 {bk} (바뀜 {ch}) | H_H32 − H_V11 {skf[h] - skf['V11']:+.4f} (P {per[s]['p_h32_v11']:.3f}), H_C0 − H_V11 {skf[c] - skf['V11']:+.4f}")
    m_b1 = (per[42]["d_b1"] + per[1042]["d_b1"]) / 2
    m_sk = (per[42]["d_sk"] + per[1042]["d_sk"]) / 2
    fx_t, bk_t = per[42]["fix"] + per[1042]["fix"], per[42]["brk"] + per[1042]["brk"]
    p1, p2, p3 = m_b1 >= 0, m_sk > 0, fx_t > bk_t
    say(f"P0-1 입력: 단독 BA Δ 두 시드 평균 ({per[42]['d_b1']:+.4f} {per[1042]['d_b1']:+.4f}) / 2 = {m_b1:+.4f} ({m_b1:+.6f}) ≥ 0 -> {tf(p1)}")
    say(f"P0-2 입력: 교체 블렌드 SK Δ 두 시드 평균 ({per[42]['d_sk']:+.4f} {per[1042]['d_sk']:+.4f}) / 2 = {m_sk:+.4f} ({m_sk:+.6f}) > 0 -> {tf(p2)}")
    say(f"P0-3 입력: 두 시드 합 고침 {fx_t} ({per[42]['fix']} + {per[1042]['fix']}) > 망침 {bk_t} ({per[42]['brk']} + {per[1042]['brk']}) -> {tf(p3)}")
    print(f"P0 입력 줄: P0-1 {tf(p1)} (Δ 평균 {m_b1:+.4f}) | P0-2 {tf(p2)} (Δ 평균 {m_sk:+.4f}) | P0-3 {tf(p3)} (고침 {fx_t} / 망침 {bk_t}) | "
          f"R1 {r1} | 셋 다 참: {tf(p1 and p2 and p3)}", flush=True)
    res["per_seed"] = per
    res["P0"] = {"P0-1": dict(value=m_b1, ok=bool(p1)), "P0-2": dict(value=m_sk, ok=bool(p2)), "P0-3": dict(fix=fx_t, brk=bk_t, ok=bool(p3)),
                 "all": bool(p1 and p2 and p3)}
    res["b1"], res["sk_f0"] = b1, skf
    res["sk_all"] = {k: bas(y, v["sk"]) for k, v in cache.items()}
    res["gate_f0"] = {k: fast_ba(yf, v["gate"][f0]) for k, v in cache.items()}

    # ---- 4쌍
    say("== 4쌍 쌍 안 정확도 (정답이 A·B인 행에서 z[A] > z[B]가 정답 쪽인 비율, 4쌍 합) / 쌍 AUC (z[A] − z[B]로 줄 세운 AUC) 4쌍 평균 ==")
    PS = {k: pair_stats(L[k], yf) for k in arms}
    PS["V11"] = pair_stats(v11[f0], yf)
    for k in ["V11"] + arms:
        ps, acc, auc, n = PS[k]
        say(f"  {k:9s}: 쌍 안 정확도 {acc:.4f} ({n}판단) | 쌍 AUC 평균 {auc:.4f} | " + " | ".join(f"{a.replace("|", "·")} {v['acc']:.3f}/{v['auc']:.3f}" for a, v in ps.items()))
    pair_d = {s: dict(acc=PS[f"H32_{s}"][1] - PS[f"C0_{s}"][1], auc=PS[f"H32_{s}"][2] - PS[f"C0_{s}"][2]) for s in SEEDS}
    say(f"  Δ(H32_s − C0_s): 쌍 안 정확도 42 {pair_d[42]['acc']:+.4f}, 1042 {pair_d[1042]['acc']:+.4f}, 평균 {(pair_d[42]['acc'] + pair_d[1042]['acc']) / 2:+.4f} | "
        f"쌍 AUC 42 {pair_d[42]['auc']:+.4f}, 1042 {pair_d[1042]['auc']:+.4f}, 평균 {(pair_d[42]['auc'] + pair_d[1042]['auc']) / 2:+.4f}")
    res["pairs4"] = {k: dict(acc=v[1], auc=v[2], pairs=v[0]) for k, v in PS.items()}
    res["pairs4_delta"] = pair_d

    # ---- 기제
    say("== 기제 지표 (보고만, 판정 안 함) ==")
    say("① 검증 곡선 (step: 검증 손실 / BA)")
    for k in arms:
        cv = info.get(k, {}).get("curve", [])
        pts = [f"{r['step']}: {float(r['val_loss']):.3f}/{float(r['val_ba']):.3f}" for r in cv if r.get("val_loss")]
        say(f"  {k:9s}: " + (" | ".join(pts) if pts else "없음") + (f" | 학습 {info[k]['train_secs'] / 60:.1f}분, GPU 최대 {info[k]['gpu_peak_gib']:.2f}GiB" if k in info else ""))
    wc = np.array([len(t.split()) for t in __import__("pandas").read_csv(ROOT / "data/name-that-llm/train.csv").text.astype(str).values[f0]])
    q1, q2 = np.quantile(wc, [1 / 3, 2 / 3])
    terc = np.digitize(wc, [q1, q2], right=True)
    tri = {}
    for s in SEEDS:
        h, c = L[f"H32_{s}"].argmax(1), L[f"C0_{s}"].argmax(1)
        tri[s] = [bas(yf[terc == t], h[terc == t]) - bas(yf[terc == t], c[terc == t]) for t in range(3)]
    say(f"② 원본 단어 수 3분위 (경계 {q1:.0f}, {q2:.0f}단어; 행 {np.bincount(terc).tolist()}) 단독 BA Δ(H32_s − C0_s): "
        + " | ".join(f"시드 {s}: 짧음 {tri[s][0]:+.4f}, 중간 {tri[s][1]:+.4f}, 김 {tri[s][2]:+.4f}" for s in SEEDS)
        + f" | 평균: {', '.join(f'{(tri[42][t] + tri[1042][t]) / 2:+.4f}' for t in range(3))}")
    res["tertile"] = dict(bounds=[float(q1), float(q2)], n=np.bincount(terc).tolist(), delta=tri)
    if S and changed is not None:
        OS = {k: order_sens(L[k], S[k], changed) for k in arms if k in S}
        say(f"③ 순서 민감도 (섞인 검증 행 {int(changed.sum())}/540): " + " | ".join(f"{k} 1순위 일치 {v['top1_agree']:.4f}, KL {v['kl']:.4f}" for k, v in OS.items()))
        for s in SEEDS:
            say(f"   시드 {s}: H32 − C0 일치율 {OS[f'H32_{s}']['top1_agree'] - OS[f'C0_{s}']['top1_agree']:+.4f}, KL {OS[f'H32_{s}']['kl'] - OS[f'C0_{s}']['kl']:+.4f} "
                f"(일치율 ↑·KL ↓ = 순서에 덜 민감) | 섞은 판 단독 BA H32 {bas(yf, S[f'H32_{s}'].argmax(1)):.4f} / C0 {bas(yf, S[f'C0_{s}'].argmax(1)):.4f}")
        res["order"] = OS
    else:
        say("③ 순서 민감도: 섞은 검증판 없음")

    def cmp(a, b):
        if a not in L or b not in L:
            return None
        fx_, bk_, ch_ = fixbrk(a, b)
        return dict(d_b1=b1[a] - b1[b], d_sk=skf[a] - skf[b], p=boot(a, b)["p"], fix=fx_, brk=bk_, changed=ch_)
    extra = {"④ C0_42 − C0_1042 (재학습 잡음)": cmp("C0_42", "C0_1042"), "⑤ H32_42 − C0r_42 (같은 스텝대, 변형 대 반복)": cmp("H32_42", "C0r_42"),
             "⑤ H32_42 − H32sh_42 (자르기 몫)": cmp("H32_42", "H32sh_42"), "참고 C0r_42 − C0_42 (반복 3배)": cmp("C0r_42", "C0_42"),
             "참고 H32sh_42 − C0_42 (섞기만)": cmp("H32sh_42", "C0_42")}
    for k, v in extra.items():
        say(f"{k}: " + ("없음" if v is None else f"단독 BA Δ {v['d_b1']:+.4f} | SK Δ {v['d_sk']:+.4f} P {v['p']:.3f} | 고침 {v['fix']} / 망침 {v['brk']} (바뀜 {v['changed']})"))
    res["mech_cmp"] = extra
    if info:
        say("시간: " + " | ".join(f"{k} {v['train_secs'] / 60:.1f}분 ({v['n_steps']}스텝)" for k, v in info.items()))
        res["time_min"] = {k: v["train_secs"] / 60 for k, v in info.items()}

    # ---- R5 (selftest)
    if args.selftest:
        allz = (all(per[s]["d_b1"] == 0 and per[s]["d_sk"] == 0 and per[s]["fix"] == 0 and per[s]["brk"] == 0 and pair_d[s]["acc"] == 0 and pair_d[s]["auc"] == 0
                    and all(x == 0 for x in tri[s]) for s in SEEDS) and m_b1 == 0 and m_sk == 0
                and all(v is None or (v["d_b1"] == 0 and v["d_sk"] == 0 and v["fix"] == v["brk"] == 0) for k, v in extra.items() if not k.startswith("④")))
        res["R5"] = bool(allz)
        say(f"R5 H32 = C0 -> 모든 Δ 정확히 0, 고침 = 망침 = 0: {'맞음' if allz else '틀림'}")

    # ---- R4 (마지막)
    sk_v, m2_v = bas(y, cache["V11"]["sk"]), bas(y, cache["V11"]["gate"])
    r4 = abs(sk_v - R4_REF["SK"]) <= R4_TOL and abs(m2_v - R4_REF["M2"]) <= R4_TOL
    say(f"R4 H_V11 전체 2,699행: SK {sk_v:.4f} (기대 0.6446) | M2 게이트 뒤 {m2_v:.4f} (기대 0.6420) | ±{R4_TOL} -> {'맞음' if r4 else '틀림'}")
    res["R4"] = dict(ok=bool(r4), sk=sk_v, m2=m2_v)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    say(f"저장 {OUT_JSON}")
    if args.selftest:
        if not (res["R5"] and r4):
            stop("R5 또는 R4 어긋남", 1)
        say("### H32 P0 selftest 끝")
        return
    if not r4:
        stop("R4 어긋남 (판정 입력 줄은 위에 있음)")
    if res.get("R2", {}).get("ok") is False:
        stop("R2 어긋남 (설계 5.1: 멈춤, 원인 찾기; 숫자는 위에 있음)")
    say("### H32 P0 평가 끝")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
