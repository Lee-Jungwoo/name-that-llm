"""v21-H43 CPU 대리(design.md fce2a1d): 무리 밖 혼동 짝 n-gram head → 짝 단계 단독 · H19 셀과 합친(R74).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H43_offpair/measure_h43.py [--smoke] > analysis_v21/H43_offpair/logs/h43.log
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
DS = ROOT / 'out/v21/H19/ds'
for p in (DS, ROOT / 'analysis_v21/H19_resid_cell', ROOT / 'analysis_v21/H17_resid', ROOT / 'analysis_v20/H20_sibclm', ROOT / 'tools/eval'):
    sys.path.insert(0, str(p))
import h19core as C  # noqa: E402  (shipped copy, as check_h19)
from build_assets import fit_rt, m3_groups, FAMCLS  # noqa: E402
import measure_h17 as M  # noqa: E402  (load_base, paired, LABELS, log, wba)
from scipy.sparse import hstack  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import SGDClassifier  # noqa: E402

SMOKE = '--smoke' in sys.argv
OUT = ROOT / ('out/v21/H43/smoke' if SMOKE else 'out/v21/H43'); OUT.mkdir(parents=True, exist_ok=True)
CAP = 400 if SMOKE else 12000
ADK = 'adisak/name-that-llm-generated-passages-18-models'
ADK_P = ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet'; STRICT_P = ROOT / 'out/v20/H17/strict_new_rows.parquet'
W, MAXCH, V1_COVER = 0.5, 0.25, 0.243
GROUPS = {'g1': ['claude-fable-5', 'glm-5.3', 'glm-5.3-flash'], 'g2': ['gpt-5.5', 'kimi-k3'],
          'g3': ['kimi-k3', 'glm-5.3-flash'], 'g4': ['gpt-5.5', 'qwen3.8-max']}
L = M.LABELS; GI = {g: [L.index(c) for c in cl] for g, cl in GROUPS.items()}
co = lambda lab: lab.split('-')[0]
log = M.log; RES = {}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


# ---------- 자료 (H26 load_sources 의 ad · st 부분 + cap, D1 = cap(ad + st)) ----------
def load_data():
    ad = pd.read_parquet(ADK_P, columns=['text', 'model', 'key']); ad['src'] = ADK
    st = pd.read_parquet(STRICT_P, columns=['key', 'model', 'origin', 'text'])
    st = st[st.origin != ADK].rename(columns={'origin': 'src'})
    need = sorted({c for cl in GROUPS.values() for c in cl})
    ad, st = ad[ad.model.isin(need)], st[st.model.isin(need)]
    cols = ['text', 'model', 'src', 'key']
    return ad[cols], st[cols]


def cap(df, seed=0):
    out = []
    for m, g in df.groupby('model', sort=False):
        a = g[g.src == ADK]; o = g[g.src != ADK]
        k = max(0, CAP - len(a)); out += [a.iloc[:CAP], o.sample(n=min(k, len(o)), random_state=seed)]
    return pd.concat(out, ignore_index=True)


def fit_heads(D, texts, shuffle_seed=7):
    """무리마다 TF-IDF 한 번, SGD 둘(진짜 · 뒤섞은 라벨) → train 2,699행 확률(열 = GROUPS 순서)."""
    P, Ps, counts = {}, {}, {}
    for g, cl in GROUPS.items():
        d = D[D.model.isin(cl)]; yy = d.model.map({n: i for i, n in enumerate(cl)}).values
        counts[g] = np.bincount(yy, minlength=len(cl)).tolist()
        vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, max_features=200000, min_df=3, dtype=np.float32)
        vw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), sublinear_tf=True, max_features=200000, min_df=2, lowercase=False, dtype=np.float32)
        t = time.time()
        Xa = hstack([vc.fit_transform(d.text.values), vw.fit_transform(d.text.values)]).tocsr()
        Xt = hstack([vc.transform(texts), vw.transform(texts)]).tocsr()
        sgd = lambda: SGDClassifier(loss='log_loss', alpha=2e-6, class_weight='balanced', max_iter=15, tol=None, random_state=0)
        P[g] = sgd().fit(Xa, yy).predict_proba(Xt)
        Ps[g] = sgd().fit(Xa, np.random.RandomState(shuffle_seed).permutation(yy)).predict_proba(Xt)
        log(f'  head {g} {cl} rows {len(d)} counts {counts[g]} ({time.time() - t:.0f}s)')
    return P, Ps, counts


# ---------- 짝 단계 ----------
def routing(logA):
    t2 = np.argsort(-logA, 1)[:, :2]; R = {}
    for g, ix in GI.items():
        R[g] = np.array([a in ix and b in ix and co(L[a]) != co(L[b]) for a, b in t2])
    tot = sum(R[g].astype(int) for g in R); assert tot.max() <= 1, '한 행이 무리 둘에 걸림'
    return R


def pair_step(logA, cur, fold, R, H, w=W):
    """걸린 행(R[g])만 argmax_{c∈g} logA[c] + w·log p_head[c]; 무리 · fold 바뀐 비율 > MAXCH면 건너뜀. cur: 정수 라벨."""
    new = cur.copy(); info = {g: [] for g in GROUPS}
    for g, ix in GI.items():
        for k in range(5):
            app = np.flatnonzero(R[g] & (fold == k))
            if not len(app): continue
            cand = np.asarray(ix)[(logA[app][:, ix] + w * np.log(H[g][app] + 1e-9)).argmax(1)]
            ch = int((cand != cur[app]).sum()); ok = ch / len(app) <= MAXCH
            if ok: new[app] = cand
            info[g].append(dict(k=k, read=int(len(app)), changed=ch, applied=bool(ok)))
    return new, info


def h19_after(logA, y, fold, pid, cur_idx, S, T, A, meta, g3):
    """check_h19 P1 틀: fold마다 rt head 맞춤 → h19core.decide(cur = 주어진 라벨)."""
    X = np.c_[S, C.rel(S, g3), T]; cur = np.array(L, dtype=object)[cur_idx]; new = cur.copy()
    for k in range(5):
        rt = {}
        for f in C.FAMS:
            m = (fold != k) & np.isin(y, [L.index(c) for c in FAMCLS[f]])
            rt[f] = fit_rt(X[m], np.array([FAMCLS[f].index(L[v]) for v in y[m]]), pid[m])[0]
        r = np.flatnonzero(fold == k)
        new[r] = C.decide(logA[r], L, cur[r], S[r], T[r], g3[r], {f: A[f][r] for f in C.ADK_FAMS}, rt, meta)[0]
    return np.array([L.index(c) for c in new])


def grp_breakdown(y, a, b, R):
    out = {}
    for g in GROUPS:
        m = R[g]
        out[g] = dict(routed=int(m.sum()), changed=int((a[m] != b[m]).sum()), fix=int(((b == y) & (a != y) & m).sum()), brk=int(((b != y) & (a == y) & m).sum()))
    return out


def pair_ba(y, pred_in_grp, ix):
    cls = [c for c in ix if (y == c).any()]
    return round(float(np.mean([(pred_in_grp[y == c] == c).mean() for c in cls])), 4) if cls else None


def pr(name, r):
    return f"{name}: Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {r['two_sd']:.4f}, f {r['f']:.4f}), 고침 {r['fix']} / 망침 {r['brk']}"


def main():
    tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; texts = tr.text.fillna('').astype(str).values
    if SMOKE: log('SMOKE: 자료 상한', CAP)
    predA = logA.argmax(1); rs = lambda: np.random.RandomState(0)
    RES['inputs'] = dict(adisak=dict(path=str(ADK_P.relative_to(ROOT)), sha256=sha(ADK_P)), strict=dict(path=str(STRICT_P.relative_to(ROOT)), sha256=sha(STRICT_P)))
    log('inputs', RES['inputs'])
    R = routing(logA)
    RES['routing'] = {g: dict(rows=int(R[g].sum()), A_right=int((R[g] & (predA == y)).sum()),
                              A_wrong_y_in=int((R[g] & (predA != y) & np.isin(y, GI[g])).sum())) for g in GROUPS}
    log('걸린 행', RES['routing'])
    # V1 덮개 대리: GLM 두 열 확률 합 상위 24.3 %
    glm = [L.index('glm-5.3'), L.index('glm-5.3-flash')]; mass = np.exp(logA[:, glm]).sum(1)
    v1 = np.zeros(len(y), bool); v1[np.argsort(-mass)[:int(round(V1_COVER * len(y)))]] = True
    # H19 틀 입력
    ref = np.load(DS / 'h19_ref.npz'); S, T = ref['S'], ref['T']; A = {f: ref[f'adk_{f}'] for f in C.ADK_FAMS}
    assert (ref['ids'].astype(str) == tr.id.astype(str).values).all()
    _, _, meta = C.load_heads(str(DS)); g3 = m3_groups(pid)
    pH = h19_after(logA, y, fold, pid, predA, S, T, A, meta, g3)
    rH = M.paired(y, predA, pH, pid, rs()); k0 = abs(rH['delta'] - 0.0115) <= 0.001
    log('K0', pr('H19 단독(짝 단계 끔)', rH), 'OK' if k0 else 'FAIL')
    RES['K0'] = dict(h19_alone=rH, ok=k0)
    if not k0 and not SMOKE: raise SystemExit('K0 FAIL')
    ad, st = load_data()
    data = {'E1': cap(pd.concat([ad, st])), 'E0': ad.copy() if not SMOKE else cap(ad)}
    for nm, D in data.items():
        log(f'== {nm}: 행 {len(D)}, 출처 {D.src.nunique()}, 클래스 {D.model.value_counts().to_dict()}')
        P, Ps, counts = fit_heads(D, texts)
        # (a) W = 0
        z, _ = pair_step(logA, predA, fold, R, P, w=0.0); assert (z == predA).all(); log('자기 대조 W=0 Δ 0 OK')
        pP, infP = pair_step(logA, predA, fold, R, P)
        rP = M.paired(y, predA, pP, pid, rs())
        pPs, _ = pair_step(logA, predA, fold, R, Ps); rPs = M.paired(y, predA, pPs, pid, rs())
        refw = {w: M.paired(y, predA, pair_step(logA, predA, fold, R, P, w=w)[0], pid, rs()) for w in (0.25, 1.0)}
        # 합친(짝 → H19)
        pC = h19_after(logA, y, fold, pid, pP, S, T, A, meta, g3)
        pCs = h19_after(logA, y, fold, pid, pPs, S, T, A, meta, g3)
        rC = M.paired(y, predA, pC, pid, rs()); rCH = M.paired(y, pH, pC, pid, rs()); rCsH = M.paired(y, pH, pCs, pid, rs())
        nv = ~v1; rCHn = M.paired(y[nv], pH[nv], pC[nv], pid[nv], rs())
        # 참고: 순서 바꿈(H19 → 짝)
        pR, _ = pair_step(logA, pH, fold, R, P); rRH = M.paired(y, pH, pR, pid, rs())
        # head 짝 안 BA vs A 짝 안 BA (걸린 행 중 정답이 무리 안)
        hba = {}
        for g, ix in GI.items():
            m = R[g] & np.isin(y, ix)
            hba[g] = dict(n=int(m.sum()), head=pair_ba(y[m], np.asarray(ix)[P[g][m].argmax(1)], ix),
                          A=pair_ba(y[m], np.asarray(ix)[logA[m][:, ix].argmax(1)], ix))
        T_ = max(rH['delta'], rP['delta']) + rC['two_sd']
        c1 = rC['delta'] >= T_ and rC['ci95'][0] > 0
        c2 = rCH['delta'] >= rCH['two_sd'] and rCH['fix'] > 1.3 * rCH['brk']
        c3 = rCsH['delta'] <= 0 or (rCH['delta'] - rCsH['delta']) >= rCH['two_sd']
        c4 = rCHn['delta'] > 0
        v = 'PASS' if (c1 and c2 and c3 and c4) else ('FAIL' if rCH['delta'] <= 0 else '묶음')
        vP = M.verdict(dict(rP), dict(delta=rPs['delta']))
        RES[nm] = dict(rows=len(D), counts=counts, src=D.src.value_counts().head(12).to_dict(),
                       pair_alone=rP, pair_alone_shuf={k: rPs[k] for k in ('delta', 'fix', 'brk')}, pair_alone_verdict_h17=vP,
                       pair_ref_w={w: {k: r[k] for k in ('delta', 'ci95', 'fix', 'brk')} for w, r in refw.items()},
                       pair_grp=grp_breakdown(y, predA, pP, R), pair_info=infP, head_vs_A_pair_ba=hba,
                       combined=rC, combined_vs_h19=rCH, combined_shuf_vs_h19={k: rCsH[k] for k in ('delta', 'fix', 'brk')},
                       combined_vs_h19_nonV1=rCHn, comb_grp=grp_breakdown(y, pH, pC, R), reversed_vs_h19=rRH,
                       T=round(T_, 4), cond=dict(c1_R74=c1, c2_card=c2, c3_shuf=c3, c4_nonV1=c4), verdict=v)
        np.save(OUT / f'pred_pair_{nm}.npy', pP); np.save(OUT / f'pred_comb_{nm}.npy', pC)
        np.savez_compressed(OUT / f'head_{nm}.npz', **{g: P[g] for g in P})
        log(nm, json.dumps({k: RES[nm][k] for k in ('pair_grp', 'head_vs_A_pair_ba', 'pair_ref_w', 'comb_grp', 'cond', 'T')}, ensure_ascii=False, default=float))
        log(pr(f'{nm} 짝 단독 vs A', rP), f"Δ_shuf {rPs['delta']:+.4f}, H17 꼴 {vP}")
        log(pr(f'{nm} 합친 vs A', rC)); log(pr(f'{nm} 합친 − H19', rCH), f"Δ_shuf {rCsH['delta']:+.4f}")
        log(pr(f'{nm} 합친 − H19 (V1 밖 {int(nv.sum())}행)', rCHn)); log(pr(f'{nm} (참고) H19 → 짝 순서 − H19', rRH))
        line = (f"판정 입력 H43 {nm}{'(주)' if nm == 'E1' else '(참고)'} 합친(짝 → H19, R74): {v} — 합친 Δ {rC['delta']:+.4f} [{rC['ci95'][0]:+.4f}, {rC['ci95'][1]:+.4f}] vs T {T_:.4f}"
                f" (= max(H19 {rH['delta']:+.4f}, 짝 {rP['delta']:+.4f}) + 2 SD {rC['two_sd']:.4f}); 합친 − H19 {rCH['delta']:+.4f} [{rCH['ci95'][0]:+.4f}, {rCH['ci95'][1]:+.4f}]"
                f" (2 SD {rCH['two_sd']:.4f}), 고침 {rCH['fix']} / 망침 {rCH['brk']}, Δ_shuf {rCsH['delta']:+.4f}, V1 밖 {rCHn['delta']:+.4f}; 조건 {RES[nm]['cond']}")
        RES[nm]['line'] = line; log(line)
    pE1, pE0 = np.load(OUT / 'pred_comb_E1.npy'), np.load(OUT / 'pred_comb_E0.npy')
    rd = M.paired(y, pE0, pE1, pid, rs()); RES['E1_vs_E0_comb'] = rd; log(pr('E1 − E0 (합친, 자료 몫)', rd))
    rdp = M.paired(y, np.load(OUT / 'pred_pair_E0.npy'), np.load(OUT / 'pred_pair_E1.npy'), pid, rs()); RES['E1_vs_E0_pair'] = rdp
    log(pr('E1 − E0 (짝 단독, 자료 몫)', rdp))
    (OUT / 'h43.json').write_text(json.dumps(RES, ensure_ascii=False, indent=1, default=float))
    log('== H43 DONE')


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        import traceback; traceback.print_exc(); print('== H43 FAIL', flush=True); sys.exit(1)
