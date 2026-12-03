"""v15-H2 P0-a: 새 노트북의 셀 8·10·14·16을 로컬 CPU에서 그대로 exec해 n-gram 점수를 만듭니다 (design.md 4.1·4.2).

- test = 공개 3행, 대리 = out/v14/H41/proxy/h41_proxy.parquet (2,700행). 셀 16이 h2_test_logits.npz·h2_proxy_logits.npz를 저장하는지,
  뒤 셀의 H41 대리 호출을 끄는지도 함께 봅니다(노트북 셀 16의 로컬 점검).
- fit 순서: 셀 14(검증 셀 10번) → 셀 16의 fold 5번 → train 전체 1번(full) → **C0: 같은 데이터로 full을 한 번 더**.
  C0 fit은 노트북에 없고 이 스크립트에서만 합니다(셀 16 소스를 풀 행렬 삭제 줄 앞에서 나눠 exec).
- R0-1 풀 공유: 풀 표본 88,107행, 라벨별 수가 커널 로그와 같음. fit 7번 앞뒤로 X_pool이 같은 객체·같은 값인지 기록.
- R0-2 대리 누수 없음: 대리 id ∩ 풀 표본 id, 대리 정규화 sha1 ∩ (풀 표본 ∪ train) sha1 (norm_sha1은 make_proxy.py의 정의를 그대로 가져옴).
- R0-3 로컬 재현: 로컬 n-gram OOF BA 0.5012 ± 0.002, 커널 OOF와 1순위 일치 ≥ 0.99, 대리 ng_full(로컬) vs 커널 ng 1순위 일치 ≥ 0.98.
- 저장: out/v15/H2/p0/h2_ng_local.npz, out/v15/H2/p0/pool_sample_ids.txt, out/v15/H2/p0/r0.json

사용 (expq cpu, 8.5GB쯤): .venv/bin/python -I -W ignore analysis_v15/H2_ng_folds/p0a_ng.py
코드 경로 점검 (풀 표본 라벨당 150개, 숫자는 의미 없음, 산출물 out/v15/H2/p0_smoke/): H2_SMOKE=1 .venv/bin/python -I -W ignore analysis_v15/H2_ng_folds/p0a_ng.py
"""
import ast
import gc
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(line_buffering=True)
from h2lib import SMOKE, OUT, POOL_SRC, PROXY_SRC, ROOT, V15_OUT, check_memory, mins, say, setup_cells, split_cell16  # noqa: E402

P0 = OUT / ("p0_smoke" if SMOKE else "p0")
WORK = P0 / "work"
MAKE_PROXY = ROOT / "analysis_v14/H41_test_folds/make_proxy.py"
KLOG = V15_OUT / "name-that-llm-v14-h41.log"


def kernel_log_lines(path):
    raw = path.read_text(encoding="utf-8")
    try:
        ev = json.loads(raw)
    except json.JSONDecodeError:
        ev = json.loads(raw.rstrip().rstrip(",") + "]")
    return "".join(e.get("data", "") for e in ev).splitlines()


def main():
    watch = check_memory()
    import numpy as np
    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score as BA

    for f in ("h2_test_logits.npz", "h2_proxy_logits.npz"):
        if (WORK / f).exists():
            (WORK / f).unlink()  # 이 스크립트가 앞 실행에서 만든 파일 (셀이 새로 쓰는지 보려고 지움)
    G, src, fold = setup_cells(WORK)
    train, y, K, LABELS = G["train"], G["y"], G["K"], G["LABELS"]
    proxy = G["H41_PROXY"].copy()
    assert (proxy.id.values == pd.read_parquet(PROXY_SRC).id.values).all()
    partA, partB, partC = split_cell16(src[16])

    say(f"\n-- 셀 16 A (정의, 표본 추출, 벡터화) 실행 [{mins()}]")
    exec(compile(partA, "<cell 16 A>", "exec"), G)
    say(f"-- 벡터화까지 {mins()}, 최대 메모리(RssAnon) {watch.anon:.1f}GB")

    # ---- R0-1: 풀 표본
    ok = {}
    y_pool, X_pool = G["y_pool"], G["X_pool"]
    counts = np.bincount(y_pool, minlength=K).tolist()
    kl = next(l for l in kernel_log_lines(KLOG) if l.startswith("풀 표본 "))
    k_counts = json.loads(re.search(r"라벨별 (\[[0-9, ]+\])", kl).group(1))
    k_rows = int(re.search(r"풀 표본 ([0-9,]+)행", kl).group(1).replace(",", ""))
    ok["R0-1"] = len(y_pool) == 88107 == k_rows and counts == k_counts
    say(f"\nR0-1 풀 공유: {'맞음' if ok['R0-1'] else '틀림'} | 풀 표본 {len(y_pool):,}행 (기준 88,107, 커널 로그 {k_rows:,}) | 라벨별 {counts}")
    say(f"   커널 로그 줄: {kl}")
    say(f"   라벨별 수가 커널 로그와 같은가: {counts == k_counts} | 풀 행렬 {X_pool.shape}, nnz {X_pool.nnz:,}, dtype {X_pool.dtype}")

    def pool_sig():
        X = G["X_pool"]
        return (id(X), X.shape, int(X.nnz), float(X.data.sum(dtype=np.float64)), float(G["w_pool"].sum()), int(G["S_pool"].shape[0]))

    sig0 = pool_sig()

    # ---- R0-2: 대리 행이 풀 표본·train에 없는지 (id, 정규화 sha1)
    fn = next(n for n in ast.parse(MAKE_PROXY.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name == "norm_sha1")
    ns = {}
    exec(compile(ast.Module([fn], []), str(MAKE_PROXY), "exec"), {"hashlib": __import__("hashlib")}, ns)
    norm_sha1 = ns["norm_sha1"]
    # 풀 표본의 id: 셀 10과 같은 걸러내기를 id 열과 함께 다시 하고(행 순서가 G["pool"]과 같은지 확인), sample_pool과 같은 난수로 행 번호를 다시 뽑음
    p2 = pd.read_parquet(POOL_SRC, columns=["id", "text", "model"])
    p2 = p2[p2.model.isin(LABELS)].reset_index(drop=True)
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    p2 = p2[~p2.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
    pool = G["pool"]
    assert len(p2) == len(pool) and (p2.text.values == pool.text.values).all() and (p2.model.values == pool.model.values).all()
    rng = np.random.default_rng(0)
    picks = []
    for _, g in pool.groupby("model"):
        w = g.match_weight.fillna(0).to_numpy(dtype=float)
        k = min(G["CFG"]["ngram_pool_per_label"], int((w > 0).sum()))
        picks.append(g.index.to_numpy()[rng.choice(len(g), k, replace=False, p=w / w.sum())])
    idx = np.concatenate(picks)
    ng_pool = G["ng_pool"]
    assert len(idx) == len(ng_pool) and (pool.text.values[idx] == ng_pool.text.values).all(), "풀 표본 행 번호를 다시 뽑은 것이 셀의 표본과 다릅니다."
    samp_ids = p2.id.astype(str).values[idx]
    del p2
    gc.collect()
    P0.mkdir(parents=True, exist_ok=True)
    (P0 / "pool_sample_ids.txt").write_text("\n".join(samp_ids) + "\n", encoding="utf-8")
    px_ids = proxy.id.astype(str).values
    px_sha = proxy.text.map(norm_sha1).values
    samp_sha, train_sha = set(ng_pool.text.map(norm_sha1)), set(train.text.astype(str).map(norm_sha1))
    n_id = int(np.isin(px_ids, samp_ids).sum())
    n_id_tr = int(np.isin(px_ids, train.id.astype(str).values).sum())
    hit_pool = np.array([s in samp_sha for s in px_sha])
    hit_train = np.array([s in train_sha for s in px_sha])
    leak = np.isin(px_ids, samp_ids) | hit_pool | hit_train
    ok["R0-2"] = int(leak.sum()) == 0 and int((~leak).sum()) >= 1000
    say(f"\nR0-2 대리 누수 없음: {'맞음' if ok['R0-2'] else '틀림'} | 대리 {len(proxy):,}행 | 대리 id ∩ 풀 표본 id {n_id} (풀 표본 id {len(set(samp_ids)):,}개 고유), "
        f"대리 id ∩ train id {n_id_tr} | 대리 정규화 sha1 ∩ 풀 표본 sha1 {int(hit_pool.sum())}, ∩ train sha1 {int(hit_train.sum())} "
        f"(풀 표본 sha1 {len(samp_sha):,}개, train sha1 {len(train_sha):,}개) | 겹쳐서 뺄 행 {int(leak.sum())}, 남는 대리 행 {int((~leak).sum()):,} (기준 ≥ 1,000)")
    say(f"   풀 표본 id 목록: {(P0 / 'pool_sample_ids.txt').relative_to(ROOT)} ({len(samp_ids):,}줄)")

    # ---- 셀 16 B: fold 5번 + train 전체 1번. fit마다 시간·메모리 기록 (노트북 코드는 그대로, fit_svc만 감쌈)
    inner, fits = G["fit_svc"], []

    def timed_fit(train_idx, train_weight):
        watch.reset_part()
        t = time.time()
        m = inner(train_idx, train_weight)
        fits.append(dict(n=len(fits), rows=int(len(train_idx)), weight=float(train_weight), minutes=(time.time() - t) / 60,
                         n_iter=int(np.max(m.n_iter_)), peak_gb=watch.part))
        f = fits[-1]
        name = f"fold {f['n']}" if f["n"] < 5 else ("train 전체 (full)" if f["n"] == 5 else "train 전체 다시 (C0)")
        say(f"-- fit {f['n'] + 1} [{name}]: train 행 {f['rows']:,} (가중치 {f['weight']:g}) + 풀 {len(y_pool):,}행 | {f['minutes']:.1f}분 | "
            f"liblinear 반복 {f['n_iter']} | 이 fit 최대 메모리(RssAnon) {f['peak_gb']:.1f}GB, 전체 최대 {watch.anon:.1f}GB, "
            f"MemAvailable 최소 {watch.min_avail:.1f}GB | {mins()}")
        return m

    G["fit_svc"] = timed_fit
    say(f"\n-- 셀 16 B (fold SVC 5번 → train 전체 SVC 1번, 저장) 실행 [{mins()}]")
    exec(compile(partB, "<cell 16 B>", "exec"), G)
    assert len(fits) == 6 and [f["rows"] for f in fits[:5]] == [len(a) for a, _ in G["cv_folds"]] and fits[5]["rows"] == len(train), fits
    assert G["H41_PROXY"] is None, "셀 16이 H41_PROXY를 비우지 않았습니다."
    zt, zp = np.load(WORK / "h2_test_logits.npz"), np.load(WORK / "h2_proxy_logits.npz")
    assert zt["ng_folds"].shape == (5, 3, K) and zp["ng_folds"].shape == (5, len(proxy), K) and zp["ng_full"].shape == (len(proxy), K)
    assert list(zp["ids"]) == list(px_ids) and list(zt["ids"]) == G["test"].id.astype(str).tolist()
    d_folds = float(np.abs(G["ng_test"] - zt["ng_folds"].mean(0)).max())
    say(f"-- 셀 16 점검: ng_test(블렌드에 들어갈 값) − ng_folds.mean(0) 최대 차이 {d_folds:.3g}, 저장 ng_test와 같음 {np.array_equal(G['ng_test'], zt['ng_test'])}, "
        f"− ng_full 최대 차이 {float(np.abs(G['ng_test'] - zt['ng_full']).max()):.3g} | H41_PROXY 비움 {G['H41_PROXY'] is None} | "
        f"저장 dtype {zt['ng_folds'].dtype}/{zp['ng_folds'].dtype}")
    assert d_folds <= 1e-9

    # ---- C0: 같은 데이터로 full SVC를 한 번 더 (노트북에는 없음)
    say(f"\n-- C0: fit_svc(np.arange(len(train)), ngram_w)를 한 번 더 [{mins()}]")
    m_c0 = G["fit_svc"](np.arange(len(train)), G["ngram_w"])
    c0_proxy = np.asarray(G["svc_scores"](m_c0, G["H2_XP"], G["H2_SP"]), dtype=np.float64)
    c0_test = np.asarray(G["svc_scores"](m_c0, G["X_test"], G["S_test"]), dtype=np.float64)
    del m_c0
    sig1 = pool_sig()
    say(f"   R0-1 (이어서) fit 7번 앞뒤 풀 행렬: 같은 객체 {sig0[0] == sig1[0]}, 모양·nnz·값 합·가중치 합·문체 행 수 같음 {sig0[1:] == sig1[1:]} | {sig1[1:]}")
    ok["R0-1"] = ok["R0-1"] and sig0 == sig1 and len(fits) == 7

    say(f"\n-- 셀 16 C (풀 행렬 삭제) 실행 [{mins()}]")
    exec(compile(partC, "<cell 16 C>", "exec"), G)
    assert "X_pool" not in G and "ng_pool" not in G and G["H2_XP"] is None
    gc.collect()

    # ---- R0-3: 로컬 재현
    oof = G["oof_ng"]
    zk = np.load(V15_OUT / "oof_v10.npz")
    assert (zk["ids"] == train.id.astype(str).values).all() and (zk["y"] == y).all()
    k_oof = zk["ng_logits"]
    kp = np.load(V15_OUT / "h41_proxy_logits.npz")
    assert list(kp["ids"]) == list(px_ids)
    k_ng = kp["ng"].astype(np.float64)
    ba_l, ba_k = float(BA(y, oof.argmax(1))), float(BA(y, k_oof.argmax(1)))
    ag_oof = float((oof.argmax(1) == k_oof.argmax(1)).mean())
    ag_px = float((zp["ng_full"].argmax(1) == k_ng.argmax(1)).mean())
    corr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    ok["R0-3"] = abs(ba_l - 0.5012) <= 0.002 and ag_oof >= 0.99 and ag_px >= 0.98
    fold_ba = [round(float(BA(y[b], oof[b].argmax(1))), 4) for _, b in G["cv_folds"]]
    say(f"\nR0-3 로컬 재현: {'맞음' if ok['R0-3'] else '틀림'}")
    say(f"   로컬 n-gram OOF BA {ba_l:.4f} (기준 0.5012 ± 0.002; 커널 OOF BA {ba_k:.4f}) | fold별 {fold_ba}")
    say(f"   로컬 OOF vs 커널 OOF(v15 커널 oof_v10.npz ng_logits): 1순위 일치 {ag_oof:.4f} (기준 ≥ 0.99), 다른 행 {int((oof.argmax(1) != k_oof.argmax(1)).sum())} / {len(y)}, "
        f"상관 {corr(oof, k_oof):.6f}, 최대 절대 차이 {float(np.abs(oof - k_oof).max()):.4f}")
    say(f"   대리 ng_full(로컬) vs 커널 ng(h41_proxy_logits.npz, float32): 1순위 일치 {ag_px:.4f} (기준 ≥ 0.98), 다른 행 "
        f"{int((zp['ng_full'].argmax(1) != k_ng.argmax(1)).sum())} / {len(proxy)}, 상관 {corr(zp['ng_full'], k_ng):.6f}, "
        f"최대 절대 차이 {float(np.abs(zp['ng_full'] - k_ng).max()):.4f}")
    ref_p = ROOT / "out/pool/ngram_oof_n5000_bal.npz"
    if ref_p.exists():
        ref = np.load(ref_p)["oof_ng"]
        say(f"   참고: 앞선 로컬 실행(out/pool/ngram_oof_n5000_bal.npz, verify_v8과 같은 값)과 점수 최대 차이 {float(np.abs(oof - ref).max()):.2e}, "
            f"1순위 다른 행 {int((oof.argmax(1) != ref.argmax(1)).sum())} / {len(y)}")

    yp = proxy.model.map(G["L2I"]).values
    fm = zp["ng_folds"].mean(0)
    say("\n== 미리 보기 (n-gram 단독, 대리 행. 판정은 p0b.py)")
    say(f"   대리 BA: full {BA(yp, zp['ng_full'].argmax(1)):.4f}, fold 평균 {BA(yp, fm.argmax(1)):.4f}, C0 {BA(yp, c0_proxy.argmax(1)):.4f}, "
        f"fold 하나씩 {[round(float(BA(yp, zp['ng_folds'][k].argmax(1))), 4) for k in range(5)]}, 커널 ng {BA(yp, k_ng.argmax(1)):.4f}")
    say(f"   1순위 다른 행: full vs fold 평균 {int((zp['ng_full'].argmax(1) != fm.argmax(1)).sum())} / {len(proxy)}, "
        f"full vs C0 {int((zp['ng_full'].argmax(1) != c0_proxy.argmax(1)).sum())} / {len(proxy)} "
        f"(full − C0 최대 절대 차이 {float(np.abs(zp['ng_full'] - c0_proxy).max()):.4f})")
    say(f"   공개 test 3행: full vs fold 평균 1순위 다른 행 {int((zt['ng_full'].argmax(1) != zt['ng_folds'].mean(0).argmax(1)).sum())} / 3, "
        f"full vs C0 {int((zt['ng_full'].argmax(1) != c0_test.argmax(1)).sum())} / 3")

    np.savez_compressed(P0 / "h2_ng_local.npz",
                        proxy_ng_full=zp["ng_full"], proxy_ng_folds=zp["ng_folds"], proxy_ng_full_c0=c0_proxy, proxy_ids=px_ids.astype("U"),
                        test_ng_full=zt["ng_full"], test_ng_folds=zt["ng_folds"], test_ng_full_c0=c0_test, test_ng_test=zt["ng_test"],
                        test_ids=zt["ids"], oof_ng=oof, train_ids=train.id.astype(str).values.astype("U"), fold=fold,
                        proxy_leak=leak)
    json.dump(dict(ok=ok, fits=fits, pool_rows=len(y_pool), pool_counts=counts, proxy_rows=len(proxy), proxy_leak=int(leak.sum()),
                   id_overlap=n_id, sha_pool=int(hit_pool.sum()), sha_train=int(hit_train.sum()), oof_ba_local=ba_l, oof_ba_kernel=ba_k,
                   oof_top1_agree=ag_oof, proxy_full_top1_agree=ag_px, peak_gb=watch.anon, min_avail_gb=watch.min_avail,
                   minutes=(time.time() - T0_) / 60),
              open(P0 / "r0.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    say(f"\nfit별: " + "; ".join(f"{f['n'] + 1}번 {f['minutes']:.1f}분 {f['peak_gb']:.1f}GB" for f in fits))
    say(f"저장: {(P0 / 'h2_ng_local.npz').relative_to(ROOT)}, {(P0 / 'r0.json').relative_to(ROOT)}, 셀이 쓴 {(WORK / 'h2_test_logits.npz').relative_to(ROOT)}·h2_proxy_logits.npz")
    say(f"R0-1 {'맞음' if ok['R0-1'] else '틀림'} / R0-2 {'맞음' if ok['R0-2'] else '틀림'} / R0-3 {'맞음' if ok['R0-3'] else '틀림'} (R0-4는 p0b.py)")
    say(f"총 {mins()}, 최대 메모리(RssAnon) {watch.anon:.1f}GB, MemAvailable 최소 {watch.min_avail:.1f}GB")
    say("p0a 끝")


if __name__ == "__main__":
    T0_ = time.time()
    main()
