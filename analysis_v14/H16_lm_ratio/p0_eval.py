"""실험 14-H16 P0 평가 (design.md 5.3절, 6.3절 R1·R2·R5·R6·R8 일부). CPU만, 학습 없음.

입력: out/v14/H16/k_p0/h16_scores_G_s0.npz (P0 커널 출력, 묶음 G seed 0). --selftest면 v9 4B 로짓으로 만든 가짜 점수(s_c = 로짓_c / 100)를
out/v14/H16/selftest/k_p0/에 쓰고 그것으로 같은 경로를 돕니다(숫자는 판정과 무관).
z̃ = gem seed 0 E2 OOF 우도비 z = 100·(s_3.7 − s_3.8)를 fold 밖 치우침 b_k 빼기 + fold 밖 T_k(격자 0.05 ~ 50)로 보정(h16lib.nested_cal).
섞은 d′ = 0.5·(G_a − G_b) + 0.5·z̃.
  P0-1  gem S 215행 섞은 d′ 쌍 안 정확도 ≥ 0.6765 (146행 이상)
  P0-2  gem P 300행 z̃ 단독 쌍 AUC ≥ 0.6913
함께 보고: 쌍 안 오답 겹침(vs V11 G, v9), z̃ 단독 쌍 안 정확도, 섞은 쌍 AUC, Spearman, gem만 재분배 게이트 뒤·SK BA, S 고침/망침,
fold별 b_k·T_k·P0-1·P0-2(fold 0 표시), H16e1(E1 점수) 같은 값, LM 정보(평균 s 표, n_x, 탐침, 시간, 메모리, E1 곡선).
판정 숫자 out/v14/H16/p0.json. 로그 끝 줄 'P0 통과 ...' 또는 'P0 거짓 ...' (바로 앞 줄이 끝 표시).
사용: .venv/bin/python -I -W ignore analysis_v14/H16_lm_ratio/p0_eval.py [--selftest]
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, LABELS as LABELS_H1, ROOT, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h16lib import (BETA, LABELS, OUT, PAIRS, TGRID_C4, TGRID_H16, L, fake_scores, lm_z, load_scores, nested_cal,  # noqa: E402
                    pair_sets, redistribute, save_fake_npz)

ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
DONE, FAIL = "### H16 P0 끝", "### H16 P0 실패"
T0 = time.time()
TOL = 0.0005
KDIR = OUT / ("selftest/k_p0" if args.selftest else "k_p0")
JSON_OUT = OUT / ("selftest/p0.json" if args.selftest else "p0.json")
P01_REF, P02_REF = 0.6765, 0.6913
V11_REF = dict(LORA=0.6072, M1=0.6342, M2=0.6420, SK=0.6446)
R5_GEM = dict(A=226, S=215, Sf=[45, 42, 42, 41, 45], P=300, acc=0.6465, auc=0.6913)


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def tf(v):
    return "참" if v else "거짓"


def main():
    assert LABELS == LABELS_H1
    D = load_base()
    y, fold = D["y"], D["fold"]
    deb = load_deb(DEB_PATHS["H4"], D)
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["lora_oof"].astype(np.float64)
    b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
    BL = b.blend(W_BASE)
    G = b.gate(BL)
    SK0 = sinkhorn_balance(G).argmax(1)
    log(f"== 0. 입력 {el()} | {'selftest: 가짜 점수(v9 4B 로짓 / 100)' if args.selftest else KDIR}")
    if args.selftest:
        save_fake_npz(fake_scores(D["lora"], D), D, {"G": KDIR / "h16_scores_G_s0.npz"})
    sc = load_scores(KDIR / "h16_scores_G_s0.npz", D)
    log(f"  [R8] {sc['path']}: labels {sc['labels']}, ids·y·fold = oof_v10·oof_v4, s_e2·s_e1 유한 -> 맞음")

    # ------------------------------------------------------------ 재현 점검
    log(f"\n== 1. 재현 점검 {el()}")
    r1 = True
    for key, ref in V11_REF.items():
        v = bas(y, D["lora"].argmax(1)) if key == "LORA" else bas(y, BL.argmax(1)) if key == "M1" else bas(y, G.argmax(1)) if key == "M2" else bas(y, SK0)
        okk = abs(v - ref) <= TOL
        r1 &= okk
        log(f"  R1 V11 {key}: {v:.4f} (기대 {ref} ± {TOL}) {'맞음' if okk else '틀림'}")
    la, lb = PAIRS["gem"]
    a, bb = L[la], L[lb]
    A, S, P, ya = pair_sets(G, y, la, lb)
    d = G[:, a] - G[:, bb]
    okG = (d > 0) == ya
    accG, aucG = okG[S].mean(), roc_auc_score(ya[P], d[P])
    Sf = [int((S & (fold == k)).sum()) for k in range(5)]
    r5 = (A.sum() == R5_GEM["A"] and S.sum() == R5_GEM["S"] and Sf == R5_GEM["Sf"] and P.sum() == R5_GEM["P"]
          and abs(accG - R5_GEM["acc"]) < 6e-5 and abs(aucG - R5_GEM["auc"]) < 6e-5)
    log(f"  R5 gem: A {A.sum()} / S {S.sum()} (fold별 {Sf}) / P {P.sum()}, V11 쌍 안 정확도(S) {accG:.4f}, V11 쌍 AUC(P) {aucG:.4f} "
        f"(기대 {R5_GEM}) {'맞음' if r5 else '틀림'}")
    z = lm_z(sc, la, lb, "s_e2")
    zt, Ts, bs = nested_cal(z, y, fold, a, bb, True, TGRID_H16)
    G0 = redistribute(G, {(a, bb): (zt, 1.0)}, 0.0)
    r2 = float(np.abs(G0 - G).max()) < 1e-9 and (sinkhorn_balance(G0).argmax(1) == SK0).all()
    log(f"  R2 β = 0: G′ − G 최대 절대 차이 {float(np.abs(G0 - G).max()):.2g}, SK argmax 다른 지문 {int((sinkhorn_balance(G0).argmax(1) != SK0).sum())} "
        f"{'맞음' if r2 else '틀림'}")
    r6 = True
    for k in range(5):
        yk = y.copy()
        m = np.where(fold == k)[0]
        yk[m] = np.random.default_rng(100 + k).permutation(y[m])
        _, Ts2, bs2 = nested_cal(z, yk, fold, a, bb, True, TGRID_H16)
        r6 &= Ts2[k] == Ts[k] and bs2[k] == bs[k]
    log(f"  R6 nested 누수: fold k 행의 y를 섞어(seed 100 + k) 다시 정한 b_k·T_k가 같음 -> {'맞음' if r6 else '틀림'}")
    zc4, Tc4, _ = nested_cal(v4[:, a] - v4[:, bb], y, fold, a, bb, False, TGRID_C4)
    dm4 = 0.5 * d + 0.5 * zc4
    c4acc = ((dm4 > 0) == ya)[S].mean()
    c4sk = bas(y, sinkhorn_balance(redistribute(G, {(a, bb): (zc4, 1.0)}, BETA)).argmax(1))
    r4 = abs(c4acc - 0.6698) <= TOL and abs(c4sk - 0.6457) <= TOL
    log(f"  R4(gem 부분) C4 gem 섞은 쌍 안 정확도 {c4acc:.4f} (기대 0.6698), gem만 SK {c4sk:.4f} (기대 0.6457) {'맞음' if r4 else '틀림'}")
    if not (r1 and r2 and r4 and r5 and r6):
        log(f"{FAIL}: 재현 점검 어긋남 (R1 {tf(r1)}, R2 {tf(r2)}, R4 {tf(r4)}, R5 {tf(r5)}, R6 {tf(r6)})")
        sys.exit(2)

    # ------------------------------------------------------------ P0와 함께 보고
    v9 = D["lora"].astype(np.float64)
    ng = D["ng"].astype(np.float64)
    okv9 = ((v9[:, a] - v9[:, bb]) > 0) == ya
    res = {}

    def stats(key):
        zz = lm_z(sc, la, lb, key)
        zc, Tk, bk = nested_cal(zz, y, fold, a, bb, True, TGRID_H16)
        dm = 0.5 * d + 0.5 * zc
        okm = (dm > 0) == ya
        okz = (zc > 0) == ya
        wG, wv9 = S & ~okG, S & ~okv9
        Gg = redistribute(G, {(a, bb): (zc, 1.0)}, BETA)
        skg = sinkhorn_balance(Gg).argmax(1)
        ch = skg != SK0
        r = dict(T=Tk, b=bk, p01=float(okm[S].mean()), p01_n=int(okm[S].sum()), p02=float(roc_auc_score(ya[P], zc[P])),
                 acc_z=float(okz[S].mean()), auc_mix=float(roc_auc_score(ya[P], dm[P])), auc_raw=float(roc_auc_score(ya[P], zz[P])),
                 ov_G=float((wG & ~okz).sum() / wG.sum()), ov_G_n=[int((wG & ~okz).sum()), int(wG.sum())],
                 ov_v9=float((wv9 & ~okz).sum() / wv9.sum()), ov_v9_n=[int((wv9 & ~okz).sum()), int(wv9.sum())],
                 sp_G=float(spearmanr(zc[P], d[P])[0]), sp_ng=float(spearmanr(zc[P], ng[P, a] - ng[P, bb])[0]),
                 sp_v4=float(spearmanr(zc[P], v4[P, a] - v4[P, bb])[0]),
                 gate=float(bas(y, Gg.argmax(1))), sk=float(bas(y, skg)),
                 fix_S=int((S & ch & (skg == y) & (SK0 != y)).sum()), brk_S=int((S & ch & (SK0 == y) & (skg != y)).sum()),
                 fix_all=int((ch & (skg == y) & (SK0 != y)).sum()), brk_all=int((ch & (SK0 == y) & (skg != y)).sum()),
                 fold=[])
        for k in range(5):
            Sk, Pk = S & (fold == k), P & (fold == k)
            r["fold"].append(dict(k=k, nS=int(Sk.sum()), p01=float(okm[Sk].mean()), p02=float(roc_auc_score(ya[Pk], zc[Pk])),
                                  accG=float(okG[Sk].mean()), b=bk[k], T=Tk[k]))
        return r

    for key, nm in (("s_e2", "H16 (E2 OOF)"), ("s_e1", "H16e1 (E1, train 안 봄)")):
        r = res[key] = stats(key)
        log(f"\n== 2. {nm} gem {el()}")
        log(f"  fold별 b_k {r['b']} | T_k {r['T']}{' (T가 격자 끝 50에 걸림, 보고)' if 50 in r['T'] else ''}")
        log(f"  섞은 d′ 쌍 안 정확도(S {S.sum()}행) {r['p01']:.4f} ({r['p01_n']}/{S.sum()}) | z̃ 단독 쌍 AUC(P {P.sum()}행) {r['p02']:.4f} "
            f"(보정 전 z {r['auc_raw']:.4f})")
        log(f"  z̃ 단독 쌍 안 정확도(S) {r['acc_z']:.4f} | 섞은 쌍 AUC(P) {r['auc_mix']:.4f} | 쌍 안 오답 겹침 vs V11 G {r['ov_G']:.4f} "
            f"({r['ov_G_n'][0]}/{r['ov_G_n'][1]}), vs v9 4B {r['ov_v9']:.4f} ({r['ov_v9_n'][0]}/{r['ov_v9_n'][1]})")
        log(f"  Spearman(z̃, G_a − G_b) {r['sp_G']:.4f} | (z̃, n-gram a − b) {r['sp_ng']:.4f} | (z̃, v4 a − b) {r['sp_v4']:.4f} (P {P.sum()}행)")
        log(f"  gem만 재분배(β 0.5): 게이트 뒤 BA {r['gate']:.4f} / SK {r['sk']:.4f} (V11 {bas(y, G.argmax(1)):.4f} / {bas(y, SK0):.4f}, "
            f"C4 gem만 SK {c4sk:.4f}) | S에서 SK 고침 {r['fix_S']} / 망침 {r['brk_S']} | 전체 SK 고침 {r['fix_all']} / 망침 {r['brk_all']}")
        log("  | fold | S 행 | V11 쌍 안 정확도 | 섞은 d′ 쌍 안 정확도 (P0-1) | z̃ 쌍 AUC (P0-2) | b_k | T_k |")
        for f in r["fold"]:
            log(f"  | {f['k']}{' (fold 0)' if f['k'] == 0 else ''} | {f['nS']} | {f['accG']:.4f} | {f['p01']:.4f} | {f['p02']:.4f} | {f['b']} | {f['T']} |")

    # ------------------------------------------------------------ LM 정보
    log(f"\n== 3. LM 정보 {el()}")
    s2 = sc["s_e2"]
    rows = []
    for t in range(len(LABELS)):
        m = y == t
        rows.append([LABELS[t], int(m.sum())] + [round(float(s2[m, j].mean()), 4) for j in range(len(sc["labels"]))]
                    + [round(float(100 * (s2[m, 0] - s2[m, 1]).mean()), 3)])
    tab = pd.DataFrame(rows, columns=["정답 라벨", "지문"] + [f"{l} LM s_e2" for l in sc["labels"]] + ["z 평균"])
    log("  train 지문 평균 s_e2 (nats/토큰, 라벨 LM별 × 정답 라벨별):")
    log("  " + tab.to_string(index=False).replace("\n", "\n  "))
    nt = sc["ntok"]
    log(f"  n_x(글 토큰 수): 평균 {nt.mean():.1f}, 백분위 5/25/50/75/95 {np.percentile(nt, [5, 25, 50, 75, 95]).round(0).tolist()}, "
        f"511에서 잘린 지문 {int((nt >= 511).sum())} ({(nt >= 511).mean():.4f})")
    info = {}
    for f in ("probe.json", "times.json", "plan.json"):
        p = KDIR / f
        if p.exists():
            info[f] = json.loads(p.read_text())
    if "probe.json" in info:
        pj = info["probe.json"]
        log(f"  탐침 ({pj.get('label')}):")
        for r in pj.get("results", []):
            log(f"    {r['micro']}×{r['accum']} ckpt {'켬' if r['ckpt'] else '끔'}: " + ("OOM" if r.get("oom") else
                f"allocated {r['peak_alloc_gib']:.2f} / reserved {r['peak_reserved_gib']:.2f} GiB, s/스텝 {r['s_per_step']:.3f}")
                + f" {'후보' if r.get('ok') else '제외'}")
        log(f"    선택 {pj.get('chosen')}")
    if "plan.json" in info:
        pl = info["plan.json"]
        log(f"  plan: 일꾼 {pl['n_workers']}개 {[[j[2] for j in a] for a in pl['assign']]}, 예상 {pl['total_h']:.2f}h (한도 {pl['limit_h']}h), "
            f"LoRA 파라미터 {pl.get('lora_params')}, config {pl.get('config')}, train 잘린 지문 {pl.get('ncut_train')}")
    if "times.json" in info:
        tj = info["times.json"]
        log(f"  커널 시간 {tj.get('kernel_h', float('nan')):.2f}h")
        for tag, j in tj["jobs"].items():
            e1 = j.get("e1", {})
            log(f"    {tag}: 작업 {j.get('job_sec', 0) / 60:.1f}분, 최대 메모리 {j.get('peak_alloc_gib', 0):.2f} GiB, 일꾼 {j.get('worker')} | "
                f"E1 {e1.get('steps')}스텝 {e1.get('sec', 0) / 60:.1f}분 ({e1.get('s_per_step', float('nan')):.3f} s/스텝), 손실 "
                f"{e1.get('loss_first', float('nan')):.4f} -> 마지막 10% {e1.get('loss_last10', float('nan')):.4f}, 건너뜀 {e1.get('skipped')}, "
                f"잘린 행 {e1.get('ncut')}/{e1.get('rows')}, 첫 B grad norm {e1.get('first_B_grad_norm')}")
    tlp = KDIR / "train_log.csv"
    if tlp.exists():
        tl = pd.read_csv(tlp)
        for tag, g in tl.groupby("tag"):
            pts = g.set_index("frac")["loss"]
            pick = [pts.iloc[min(len(pts) - 1, int(q * len(pts)))] for q in (0, 0.1, 0.25, 0.5, 0.75)] + [pts.iloc[-1]]
            log(f"  E1 곡선 {tag}: 1% / 10% / 25% / 50% / 75% / 100% 지점 손실 " + " / ".join(f"{v:.4f}" for v in pick))

    # ------------------------------------------------------------ 판정 입력
    r = res["s_e2"]
    p01 = r["p01"] >= P01_REF - 1e-12
    p02 = r["p02"] >= P02_REF - 1e-12
    p0 = p01 and p02
    log(f"\n== P0 판정 입력 (design 5.3절, 실행 전 고정. 판정은 S2) {el()}")
    log(f"  P0-1 gem S {S.sum()}행 섞은 d′ 쌍 안 정확도 {r['p01']:.4f} ({r['p01_n']}/{S.sum()}) (기준 ≥ {P01_REF}, 146행 이상) -> {tf(p01)} "
        f"| fold 0 {r['fold'][0]['p01']:.4f}")
    log(f"  P0-2 gem P {P.sum()}행 z̃ 단독 쌍 AUC {r['p02']:.4f} (기준 ≥ {P02_REF}) -> {tf(p02)} | fold 0 {r['fold'][0]['p02']:.4f}")
    log(f"  (참고) H16e1: P0-1 {res['s_e1']['p01']:.4f}, P0-2 {res['s_e1']['p02']:.4f} | V11 {accG:.4f} / {aucG:.4f} | C4 섞은 {c4acc:.4f}")
    log(f"  재현 점검: R1 {tf(r1)}, R2 {tf(r2)}, R4(gem) {tf(r4)}, R5(gem) {tf(r5)}, R6 {tf(r6)} (모두 맞음)")
    js = dict(P0=dict(pass_=p0, P0_1=dict(v=r["p01"], n=r["p01_n"], ok=p01), P0_2=dict(v=r["p02"], ok=p02)),
              H16=res["s_e2"], H16e1=res["s_e1"], V11=dict(acc=accG, auc=aucG, gate=bas(y, G.argmax(1)), sk=bas(y, SK0)),
              C4=dict(acc=c4acc, sk_gem=c4sk), selftest=args.selftest, kernel=info)
    js["P0"]["pass"] = js["P0"].pop("pass_")
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(js, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"  판정 숫자 저장: {JSON_OUT}")
    log(f"{DONE} {el()}")
    log(f"P0 {'통과' if p0 else '거짓'} (P0-1 {tf(p01)} {r['p01']:.4f}, P0-2 {tf(p02)} {r['p02']:.4f}; 모두 참이면 통과)")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
