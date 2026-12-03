"""v15-H2 P0-c: train 분포 모사 (design.md 4.4). **참고용이고 판정에 쓰지 않습니다.**

train 2,699행에서 fold k를 test로 봅니다(커널 fold).
- A ("가진 train 전부로 맞춘 1개" 역할): fold k를 뺀 4개 fold로 맞춘 SVC = 표준 OOF 점수. P0-a가 저장한 로컬 oof_ng(out/v15/H2/p0/h2_ng_local.npz).
- B ("fold 평균" 역할): 그 4개 fold 중 하나씩 더 뺀 SVC 4개(각 3개 fold로 학습)의 fold k 점수 평균. 5 × 4 = 20번 fit.
- 풀 표본·어휘·가중치·SVC 설정은 노트북 셀 16 그대로(셀 8·10·14와 셀 16의 정의·벡터화 부분을 exec, fit_svc·svc_scores를 그대로 부름).
  LinearSVC 시드는 fit 순서가 정하므로 A를 만든 실행(P0-a)과 시드가 다릅니다.

  fit   : 20번 fit → out/v15/H2/p0c/h2_nested.npz (B_parts[5(뺀 fold j), N, 18] (j = k인 칸은 NaN), B, fold). 바깥 fold마다 중간 저장.
  eval  : analysis_v11/H4_deb_stage1_ep2/h4_eval.py의 블렌드·게이트·Sinkhorn(식 그대로 옮김)에 n-gram OOF만 A / B로 바꿔 넣음.
          LoRA·DeBERTa OOF는 v15 커널 OOF, 온도 0.2·1·1 고정, 블렌드 lora 0.6 / deb 0.2 / ng 0.2, 게이트는 판마다 다시 맞춤(C = 1, alpha 그대로),
          Sinkhorn rho 0.35. 블렌드·게이트 뒤·게이트 + SK의 D·BA·Δ(프롬프트 150개 단위 paired bootstrap 2,000회)와 고침/망침.
          KOOF(v15 커널 n-gram OOF) 판을 환경 차이 참고로 함께 냅니다.
읽을 때 주의(설계): B의 모델은 A보다 train이 25% 적습니다(1,620 vs 2,160행). 실제(2,160 vs 2,699, 20% 적음)보다 B에 불리합니다.

사용 (expq cpu, 8.5GB쯤): .venv/bin/python -I -W ignore analysis_v15/H2_ng_folds/p0c_nested.py fit
                          .venv/bin/python -I -W ignore analysis_v15/H2_ng_folds/p0c_nested.py eval
"""
import gc
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(line_buffering=True)
from h2lib import OUT, ROOT, SMOKE, V15_OUT, check_memory, mins, say, setup_cells, split_cell16  # noqa: E402

PC = OUT / ("p0c_smoke" if SMOKE else "p0c")
P0 = OUT / ("p0_smoke" if SMOKE else "p0")
NPZ = PC / "h2_nested.npz"
N_BOOT = 2000


def fit():
    watch = check_memory()
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score as BA
    PC.mkdir(parents=True, exist_ok=True)
    G, src, fold = setup_cells(PC / "work")
    y, K, n = G["y"], G["K"], len(G["train"])
    partA, _, _ = split_cell16(src[16])
    say(f"\n-- 셀 16 A (정의, 표본 추출, 벡터화) 실행 [{mins()}]")
    exec(compile(partA, "<cell 16 A>", "exec"), G)
    say(f"-- 벡터화까지 {mins()}, 최대 메모리(RssAnon) {watch.anon:.1f}GB | 풀 표본 {len(G['y_pool']):,}행")
    w = G["CFG"]["ngram_train_weights"][0]
    assert G["CFG"]["ngram_train_weights"] == [12.0]
    nf = G["CFG"]["n_folds"]
    parts = np.full((nf, n, K), np.nan)
    use_stylo, X_train, S_train = G["use_stylo"], G["X_train"], G["S_train"]
    n_fit = 0
    for k in range(nf):
        b = np.where(fold == k)[0]
        for j in range(nf):
            if j == k:
                continue
            a = np.where((fold != k) & (fold != j))[0]
            watch.reset_part()
            t = time.time()
            m = G["fit_svc"](a, w)
            parts[j, b] = G["svc_scores"](m, X_train[b], S_train[b] if use_stylo else None)
            n_fit += 1
            say(f"-- fit {n_fit}/20 [test fold {k}, 뺀 fold {j}]: train 행 {len(a):,} | {(time.time() - t) / 60:.1f}분 | liblinear 반복 {int(np.max(m.n_iter_))} | "
                f"fold {k} BA {BA(y[b], parts[j, b].argmax(1)):.4f} | 이 fit 최대 메모리 {watch.part:.1f}GB, 전체 최대 {watch.anon:.1f}GB, "
                f"MemAvailable 최소 {watch.min_avail:.1f}GB | {mins()}")
            del m
            gc.collect()
        np.savez_compressed(PC / "h2_nested_partial.npz", B_parts=parts, fold=fold, done=np.arange(k + 1))
    B = np.nanmean(parts, axis=0)
    assert np.isfinite(B).all() and all(np.isfinite(parts[j, fold == k]).all() == (j != k) for k in range(nf) for j in range(nf))
    np.savez_compressed(NPZ, B_parts=parts, B=B, fold=fold, y=y, ids=G["train"].id.astype(str).values.astype("U"))
    (PC / "h2_nested_partial.npz").unlink()  # 이 스크립트가 만든 중간 파일
    say(f"B (3개 fold로 맞춘 SVC 4개 평균) OOF BA {BA(y, B.argmax(1)):.4f} | SVC 하나씩 평균 BA "
        f"{np.mean([BA(y[fold != j], parts[j, fold != j].argmax(1)) for j in range(nf)]):.4f}")
    say(f"저장: {NPZ.relative_to(ROOT)} | 총 {mins()}, 최대 메모리(RssAnon) {watch.anon:.1f}GB, MemAvailable 최소 {watch.min_avail:.1f}GB")
    say("p0c fit 끝")


def evaluate():
    import numpy as np
    import pandas as pd
    from scipy.special import log_softmax, logsumexp
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score as bas

    LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
              "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
              "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
              "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
    FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
    GATE_ALPHA, GATE_C = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0), 1.0
    FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
    T = dict(ng=0.2, lora=1.0, deb=1.0)

    zn = np.load(NPZ)
    za = np.load(P0 / "h2_ng_local.npz")
    zk = np.load(V15_OUT / "oof_v10.npz")
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    ids = train.id.astype(str).values
    y, fold, pid = zk["y"], zn["fold"], train.prompt_id.values
    assert (zk["ids"] == ids).all() and (zn["ids"] == ids).all() and (za["train_ids"] == ids).all() and (za["fold"] == fold).all()
    assert (zn["y"] == y).all()
    folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
    lora, deb = zk["lora_logits"], zk["deb_logits"]
    NGV = {"A": za["oof_ng"], "B": zn["B"], "KOOF": zk["ng_logits"]}
    say(f"A = 로컬 oof_ng ({(P0 / 'h2_ng_local.npz').relative_to(ROOT)}), B = {NPZ.relative_to(ROOT)} B, KOOF = v15 커널 n-gram OOF | "
        f"LoRA·DeBERTa OOF: {(V15_OUT / 'oof_v10.npz').relative_to(ROOT)} | n = {len(y)}, 프롬프트 {len(np.unique(pid))}개")

    def lsm(x, t=1.0):
        x = x / t
        x = x - x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))

    def sinkhorn_balance(lp, rho=0.35, n_iter=10, damping=0.5):
        def softmax(v):
            v = v - v.max(1, keepdims=True)
            e = np.exp(v)
            return e / e.sum(1, keepdims=True)
        target = (1 - rho) * softmax(lp).mean(0) + rho / lp.shape[1]
        bias = np.zeros(lp.shape[1])
        for _ in range(n_iter):
            bias += damping * (np.log(target) - np.log(softmax(lp + bias).mean(0)))
        return lp + bias

    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])

    def gate(lps, blend_lp):
        """노트북 5-1장과 같은 회사 게이트 (h4_eval.py의 gate 그대로)."""
        out = blend_lp.copy()
        for name, cols in FAMILIES.items():
            feat = np.hstack([lp[:, cols] for lp in lps])
            spec = np.zeros((len(y), len(cols)))
            for a, b in folds:
                rows = a[np.isin(y[a], cols)]
                m = LogisticRegression(C=GATE_C, max_iter=3000).fit(feat[rows], np.searchsorted(cols, y[rows]))
                spec[b] = m.predict_log_proba(feat[b])
            sub = out[:, cols]
            mass = logsumexp(sub, axis=1, keepdims=True)
            al = GATE_ALPHA[name]
            out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None],
                                    log_softmax((1 - al) * (sub - mass) + al * spec, axis=1) + mass, sub)
        return out

    R = {}
    for name, ng in NGV.items():
        L = {"ng": lsm(ng, T["ng"]), "lora": lsm(lora, T["lora"]), "deb": lsm(deb, T["deb"])}
        blend = sum(FIXED[k] * L[k] for k in FIXED)
        g = gate([L["ng"], L["lora"], L["deb"]], blend)
        R[name] = dict(ng=ng.argmax(1), blend=blend.argmax(1), gate=g.argmax(1), sk=sinkhorn_balance(g).argmax(1))
        say(f"[{name}] n-gram 단독 {ba(R[name]['ng']):.4f} | 블렌드 {ba(R[name]['blend']):.4f} | 게이트 뒤 {ba(R[name]['gate']):.4f} | "
            f"게이트 + Sinkhorn(rho 0.35) {ba(R[name]['sk']):.4f} [{mins()}]")
    say("   (커널 로그 기준: n-gram 0.5016, 블렌드 0.6342, 게이트 0.6427, SK 0.6446. KOOF 판의 게이트는 로컬 LR 수치 차이로 0.6420 근처가 알려진 값)")

    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(zlib.crc32(b"v15h2_p0c"))
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(N_BOOT)]

    def paired(pb, pa):
        d = np.array([bas(y[i], pb[i]) - bas(y[i], pa[i]) for i in BOOT])
        return ba(pb) - ba(pa), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))

    rows = []
    say(f"\n== 차이 (프롬프트 150개 단위 paired bootstrap {N_BOOT}회): D = 1순위가 다른 train 행 비율, Δ = BA 차이 [95% 구간] P(Δ > 0), 고침 / 망침")
    for bn, an in (("B", "A"), ("KOOF", "A")):
        say(f"  [{bn} − {an}]" + ("  (B: 3개 fold SVC 4개 평균, A: 4개 fold SVC 1개 = 표준 OOF)" if bn == "B" else "  (환경: v15 커널 OOF − 로컬 OOF)"))
        for key, lab in (("ng", "n-gram 단독"), ("blend", "블렌드"), ("gate", "게이트 뒤"), ("sk", "게이트 + Sinkhorn")):
            pa, pb = R[an][key], R[bn][key]
            ch = pa != pb
            v, lo, hi, p = paired(pb, pa)
            fix, brk = int((ch & (pb == y) & (pa != y)).sum()), int((ch & (pa == y) & (pb != y)).sum())
            rows.append(dict(pair=f"{bn} − {an}", stage=key, D=float(ch.mean()), n=int(ch.sum()), BA_a=ba(pa), BA_b=ba(pb), dBA=v, lo=lo, hi=hi, P=p, fix=fix, brk=brk))
            say(f"    {lab:<14}: D {ch.mean():.4f} ({int(ch.sum())} / {len(y)}) | BA {ba(pa):.4f} → {ba(pb):.4f} | Δ {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | "
                f"고침 {fix} / 망침 {brk} / 둘 다 틀림 {int(ch.sum()) - fix - brk}")
    pd.DataFrame(rows).to_csv(PC / "p0c_table.csv", index=False)
    parts = zn["B_parts"]
    one = [float(bas(y[fold != j], parts[j, fold != j].argmax(1))) for j in range(5)]
    say(f"\nB를 이루는 SVC 하나씩(3개 fold 학습)의 n-gram 단독 BA(자기가 점수 낸 행): {[round(v, 4) for v in one]} (평균 {np.mean(one):.4f}) | "
        f"A(4개 fold 학습) {ba(R['A']['ng']):.4f} | B(4개 평균) {ba(R['B']['ng']):.4f}")
    say("주의: B의 모델은 A보다 train이 25% 적습니다(1,620 vs 2,160행). 부호가 음수여도 기각 근거로 쓰지 않고 D의 크기를 봅니다(design 4.4).")
    say(f"표: {(PC / 'p0c_table.csv').relative_to(ROOT)}")
    say("p0c eval 끝")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "fit":
        fit()
    elif mode == "eval":
        evaluate()
    else:
        sys.exit("사용: p0c_nested.py fit | eval")
