"""v21-H33 R2-02 CPU 대리(design.md 62f5dce): 탈어휘 MKN 4-gram 문체 LM → L1 H17 꼴 단독 · L2 H19 셀과 합친(R74).

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H33_r2cpu/measure_h33lm.py [--smoke] > analysis_v21/H33_r2cpu/logs/lm.log
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
DS = ROOT / 'out/v21/H19/ds'
for p in (HERE, DS, ROOT / 'analysis_v21/H19_resid_cell', ROOT / 'analysis_v21/H17_resid', ROOT / 'analysis_v20/H20_sibclm',
          ROOT / 'analysis_v20/H2_cellretrain', ROOT / 'tools/eval'):
    sys.path.insert(0, str(p))
import lm_mkn as LM  # noqa: E402
import h19core as C  # noqa: E402  (shipped copy, as check_h19)
from build_assets import fit_rt, m3_groups, FAMCLS  # noqa: E402
import measure_h17 as M  # noqa: E402  (load_base, fit_head, paired, judge, verdict, FAMS, LABELS)
from pool_overlap import key  # noqa: E402

SMOKE = '--smoke' in sys.argv
OUT = ROOT / ('out/v21/H33/smoke' if SMOKE else 'out/v21/H33'); OUT.mkdir(parents=True, exist_ok=True)
CAP = 300 if SMOKE else 12000
ADK = 'adisak/name-that-llm-generated-passages-18-models'
ADK_P = ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet'; POOL_P = ROOT / 'out/v20/T/pool22/ntl_open_pool.parquet'
STRICT_P = ROOT / 'out/v20/H17/strict_new_rows.parquet'
FAM16 = [M.LABELS[c] for cols in M.FAMS.values() for c in cols]
log = M.log; RES = {}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


# ---------- 자료: H26 load_sources(measure_h26.py, adc191a) 규칙 그대로 옮김; strict 나머지는 키 빼기에만 씀 ----------
def served_mismatch(model, sm):
    sm = '' if sm is None else str(sm)
    if not sm or sm.lower() == 'nan': return False
    return model not in sm


def load_corpus(tr_texts, te_texts):
    ad = pd.read_parquet(ADK_P, columns=['text', 'model', 'key']); ad['src'] = ADK
    st = pd.read_parquet(STRICT_P, columns=['key'])
    P = pd.read_parquet(POOL_P, columns=['text', 'model', 'source_dataset', 'source_file', 'gen_route', 'gen_served_model', 'max_cos_train',
                                         'flag_kb_proxy_after_ruling', 'flag_train_prompt_regen'])
    n0 = len(P)
    ys = P.source_dataset.astype(str).str.contains('ystsuji', case=False) | P.source_file.astype(str).str.contains('ystsuji', case=False)
    ys = ys & ((P.gen_route.astype(str) == 'openai_codex') | P.gen_route.astype(str).str.startswith('claude_code'))
    mm = np.array([served_mismatch(m, s) for m, s in zip(P.model, P.gen_served_model)])
    d1 = P.flag_kb_proxy_after_ruling.fillna(False).astype(bool).values | P.flag_train_prompt_regen.fillna(False).astype(bool).values | mm
    dA = ((P.model == 'claude-fable-5') & (P.source_dataset == 'abdullah1afify/ntl-generations')).values
    dB = (P.max_cos_train.fillna(0) >= 0.3).values
    P = P[~(d1 | dA | dB | ys.values) & P.model.isin(FAM16).values & (P.text.fillna('').str.strip().str.len() > 0).values].copy()
    P['key'] = [key(s) for s in P.text]
    bad = set(map(key, list(tr_texts) + list(te_texts))) | set(ad.key) | set(st.key)
    n1 = len(P); P = P[~P.key.isin(bad)].drop_duplicates('key'); P['src'] = P.source_dataset.astype(str)
    log(f'판 22 {n0} → 깃발 · A · cos≥0.3 · ystsuji · 16클래스 · 빈 글 뒤 {n1} → train/test/adisak/strict 키 · 중복 뺀 뒤 {len(P)}')
    ad = ad[ad.model.isin(FAM16) & ~ad.key.isin(set(map(key, list(tr_texts) + list(te_texts))))]
    U = pd.concat([ad[['text', 'model', 'src']], P[['text', 'model', 'src']]], ignore_index=True)
    out = []
    for m, g in U.groupby('model', sort=True):
        a = g[g.src == ADK]; o = g[g.src != ADK]; k = max(0, CAP - len(a))
        out += [a.iloc[:CAP], o.sample(n=min(k, len(o)), random_state=0)]
    D = pd.concat(out, ignore_index=True)
    return D


# ---------- LM ----------
def build_lms(D):
    voc_txt = D.groupby('model', group_keys=False).apply(lambda g: g.sample(n=min(len(g), 3000), random_state=1)).text.values
    itos = LM.build_vocab(voc_txt); stoi = {s: i for i, s in enumerate(itos)}
    log(f'어휘 {len(itos)} (글자 단어 · 기호 · 특수), 앞 30 단어 {itos[len(LM.SPECIAL):len(LM.SPECIAL) + 30]}')
    models, rows = [], {}
    for c in FAM16:
        t = time.time(); seqs = [LM.encode(x, stoi) for x in D.text.values[D.model.values == c]]
        models.append(LM.fit(seqs, len(itos))); rows[c] = len(seqs)
        log(f'  LM {c}: 글 {len(seqs)}, 토큰 {sum(map(len, seqs))}, 4-gram 형 {len(models[-1]["k4"])}, D4 {np.round(models[-1]["D4"], 3).tolist()} ({time.time() - t:.0f}s)')
    arr = {'format': np.array('h33-delex-mkn4-v1'), 'classes': np.array(FAM16), 'vocabulary': np.array(itos)}
    for j, Mm in enumerate(models):
        for k, v in Mm.items(): arr[f'{j}_{k}'] = v
    np.savez_compressed(OUT / 'lm_mkn4.npz', **arr)
    return models, stoi, itos, rows


# ---------- heads (B0 fold 밖, H17 fit_head) ----------
def fam_X(mean, fam):
    cols = [FAM16.index(M.LABELS[c]) for c in M.FAMS[fam]]
    Z = mean[:, cols]; return Z - Z.mean(1, keepdims=True)


def oof_heads(mean, y, fold, pid, shuffle_seed=None):
    """무리마다 fold k의 2,699행 전체에 대한 fold 밖 head 확률(n x k). 뒤섞음 = 맞춤 행 X를 무리 안에서 뒤섞음(H17 꼴)."""
    P, Cs = {}, {}
    for fam, cols in M.FAMS.items():
        X = fam_X(mean, fam); isf = np.isin(y, cols)
        if shuffle_seed is not None:
            idx = np.flatnonzero(isf); X = X.copy(); X[idx] = X[np.random.RandomState(shuffle_seed).permutation(idx)]
        P[fam] = np.zeros((len(y), len(cols))); Cs[fam] = []
        for k in range(5):
            m = (fold != k) & isf
            hp, Cc = M.fit_head(X[m], np.array([cols.index(v) for v in y[m]]), pid[m])
            r = np.flatnonzero(fold == k); P[fam][r] = hp(fam_X(mean, fam)[r]); Cs[fam].append(Cc)
    return P, Cs


def raw_decide(logA, y, fold, z, w):
    """참고: 카드 식 logA[F] + w·z(z = 합/√n, 무리 안 중심화), 같은 MAXCH."""
    predA = logA.argmax(1); pred = predA.copy()
    for fam, cols in M.FAMS.items():
        zc = z[:, [FAM16.index(M.LABELS[c]) for c in cols]]; zc = zc - zc.mean(1, keepdims=True)
        for k in range(5):
            app = np.flatnonzero((fold == k) & np.isin(predA, cols))
            if not len(app): continue
            new = np.asarray(cols)[(logA[app][:, cols] + w * zc[app]).argmax(1)]
            if (new != predA[app]).mean() <= M.MAXCH: pred[app] = new
    return pred


# ---------- L2: check_h19 P1 + LM 한 항 ----------
def decide_h19lm(logP, labels, cur, S, T, groups, adk_p, rt, meta, lm_p=None, w=C.W, maxch=C.MAXCH):
    """h19core.decide 사본에 `+ w·log p_lm` 한 항만 더함(lm_p None이면 원본과 같음)."""
    labels = list(labels); cur = np.asarray(cur).astype(object).copy(); new = cur.copy()
    X = np.c_[S, C.rel(S, groups), T]; info = {}
    for f in C.FAMS:
        cls = meta['classes'][f]; cols = [labels.index(c) for c in cls]
        rows = np.flatnonzero(np.array([C.fam_of(c) == f for c in cur]))
        if len(rows) == 0:
            info[f] = dict(rows=0, changed=0, applied=False); continue
        s = logP[rows][:, cols] + w * np.log(C.lr_proba(X[rows], rt[f]) + 1e-9)
        if f in adk_p: s = s + w * np.log(adk_p[f][rows] + 1e-9)
        if lm_p is not None: s = s + w * np.log(lm_p[f][rows] + 1e-9)
        cand = np.asarray(cls, dtype=object)[s.argmax(1)]
        ch = int((cand != cur[rows]).sum()); share = ch / len(rows); ok = share <= maxch
        if ok: new[rows] = cand
        info[f] = dict(rows=int(len(rows)), changed=ch, share=round(share, 4), applied=bool(ok))
    return new, info


def L2(logA, y, fold, pid, lmP):
    ref = np.load(DS / 'h19_ref.npz'); S, T = ref['S'], ref['T']; A = {f: ref[f'adk_{f}'] for f in C.ADK_FAMS}
    _, _, meta = C.load_heads(str(DS))
    assert meta['classes'] == {f: [M.LABELS[c] for c in M.FAMS[f]] for f in C.FAMS}, 'class order'
    g = m3_groups(pid); X = np.c_[S, C.rel(S, g), T]
    predA = logA.argmax(1); cur = np.array(M.LABELS, dtype=object)[predA]
    newH, newL = cur.copy(), cur.copy()
    for k in range(5):
        rt = {}
        for f in C.FAMS:
            m = (fold != k) & np.isin(y, [M.LABELS.index(c) for c in FAMCLS[f]])
            rt[f] = fit_rt(X[m], np.array([FAMCLS[f].index(M.LABELS[v]) for v in y[m]]), pid[m])[0]
        r = np.flatnonzero(fold == k); Ar = {f: A[f][r] for f in C.ADK_FAMS}
        newH[r] = decide_h19lm(logA[r], M.LABELS, cur[r], S[r], T[r], g[r], Ar, rt, meta)[0]
        newL[r] = decide_h19lm(logA[r], M.LABELS, cur[r], S[r], T[r], g[r], Ar, rt, meta, lm_p={f: lmP[f][r] for f in C.FAMS})[0]
    pH = np.array([M.LABELS.index(c) for c in newH]); pL = np.array([M.LABELS.index(c) for c in newL])
    rs = lambda: np.random.RandomState(0)
    return M.paired(y, predA, pH, pid, rs()), M.paired(y, predA, pL, pid, rs()), M.paired(y, pH, pL, pid, rs()), M.fam_breakdown(y, predA, pL), pL


def main():
    tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; texts = tr.text.fillna('').astype(str).values
    te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
    RES['inputs'] = dict(adisak=dict(path=str(ADK_P.relative_to(ROOT)), sha256=sha(ADK_P)), pool22=dict(path=str(POOL_P.relative_to(ROOT)), sha256=sha(POOL_P)))
    log('inputs', RES['inputs'])
    D = load_corpus(texts, te.text.fillna('').astype(str).values)
    RES['corpus'] = dict(rows=len(D), per_class=D.model.value_counts().sort_index().to_dict(), per_src=D.src.value_counts().head(15).to_dict())
    log('corpus', RES['corpus'])
    models, stoi, itos, _ = build_lms(D); del D
    RES['vocab'] = dict(size=len(itos), words=itos[len(LM.SPECIAL):len(LM.SPECIAL) + 600])
    t = time.time(); seqs = [LM.encode(x, stoi) for x in texts]; mean, lens, tot = LM.score_texts(models, seqs)
    z = tot / np.sqrt(np.maximum(lens, 1))[:, None]
    np.savez_compressed(OUT / 'lm_scores_train.npz', ids=tr.id.astype(str).values, classes=np.array(FAM16), mean=mean, lens=lens, z=z)
    log(f'train 점수 {mean.shape} ({time.time() - t:.0f}s), 토큰 중앙 {int(np.median(lens))}')
    # LM 단독(참고): 무리 안 argmax 정답률
    lm_alone = {}
    for fam, cols in M.FAMS.items():
        m = np.isin(y, cols); jj = [FAM16.index(M.LABELS[c]) for c in cols]; pp = np.asarray(cols)[mean[m][:, jj].argmax(1)]
        lm_alone[fam] = round(float(np.mean([(pp[y[m] == c] == c).mean() for c in cols])), 4)
    RES['lm_alone_within_ba'] = lm_alone; log('LM 단독 무리 안 BA(head 없음)', lm_alone)
    # ----- L1 -----
    P, Cs = oof_heads(mean, y, fold, pid); Ps, _ = oof_heads(mean, y, fold, pid, shuffle_seed=7)
    fn = lambda fam, rows: P[fam][rows]; fns = lambda fam, rows: Ps[fam][rows]
    r0, _ = M.judge('w0', logA, y, fold, pid, head_fn=fn, w=0.0)
    assert r0['delta'] == 0 and r0['fix'] == 0 and r0['brk'] == 0, r0; log('자기 대조 W=0 Δ 0 OK')
    r, p = M.judge('L1', logA, y, fold, pid, head_fn=fn); rsh, _ = M.judge('L1s', logA, y, fold, pid, head_fn=fns)
    refs = {w: {k: M.judge('L1', logA, y, fold, pid, head_fn=fn, w=w)[0][k] for k in ('delta', 'ci95', 'fix', 'brk')} for w in (0.25, 1.0)}
    predA = logA.argmax(1)
    rawp = raw_decide(logA, y, fold, z, 0.25); rraw = M.paired(y, predA, rawp, pid, np.random.RandomState(0))
    ha = {}
    for fam, cols in M.FAMS.items():
        m = np.isin(y, cols); hp = np.asarray(cols)[P[fam][m].argmax(1)]
        ha[fam] = round(float(np.mean([(hp[y[m] == c] == c).mean() for c in cols])), 4)
    v = M.verdict(r, rsh)
    d, sd2 = r['delta'], r['two_sd']
    gc_ok = all(r['fam'][f]['fix'] > r['fam'][f]['brk'] for f in ('gemini', 'claude'))
    v1 = 'PASS' if (d >= max(0.008, sd2) and r['ci95'][0] > 0 and r['fix'] > 1.3 * r['brk'] and d - rsh['delta'] >= sd2 and gc_ok) else ('FAIL' if d <= 0 else '묶음')
    skipped = {f: sum(not i['applied'] for i in r['info'][f]) for f in M.FAMS}
    RES['L1'] = dict(main={k: r[k] for k in ('n', 'ba_old', 'ba_new', 'delta', 'ci95', 'fix', 'brk', 'f', 'two_sd', 'fam')}, info=r['info'],
                     shuf={k: rsh[k] for k in ('delta', 'fix', 'brk')}, ref_w=refs, raw_card_w025={k: rraw[k] for k in ('delta', 'ci95', 'fix', 'brk')},
                     head_alone_within=ha, C=Cs, skipped=skipped, h17_verdict=v, gem_claude_fix_gt_brk=gc_ok, verdict=v1)
    np.save(OUT / 'pred_L1.npy', p); np.savez_compressed(OUT / 'head_lm_oof.npz', **{f: P[f] for f in P})
    log('L1', json.dumps({k: RES['L1'][k] for k in ('main', 'shuf', 'ref_w', 'raw_card_w025', 'head_alone_within', 'skipped', 'verdict')}, ensure_ascii=False, default=float))
    line1 = (f"판정 입력 R2-02 L1(H17 꼴 단독): {v1} — Δ {d:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {sd2:.4f}, f {r['f']:.4f}), "
             f"고침 {r['fix']} / 망침 {r['brk']}, Δ_shuf {rsh['delta']:+.4f}, 무리별 고침/망침 " + ' · '.join(f"{f} {r['fam'][f]['fix']}/{r['fam'][f]['brk']}" for f in M.FAMS))
    log(line1)
    # ----- L2 -----
    pH, pL, pLH, famL, predL = L2(logA, y, fold, pid, P)
    k0 = abs(pH['delta'] - 0.0115) <= 0.001
    T = pH['delta'] + pL['two_sd']
    v2 = 'K0_FAIL' if not k0 else ('PASS' if (pL['delta'] >= T and pL['ci95'][0] > 0) else ('FAIL' if pL['delta'] <= pH['delta'] else '묶음'))
    RES['L2'] = dict(h19_alone=pH, combined=pL, combined_vs_h19=pLH, fam=famL, k0=k0, T=round(T, 4), verdict=v2)
    np.save(OUT / 'pred_L2.npy', predL)
    log('L2', json.dumps(RES['L2'], ensure_ascii=False, default=float))
    line2 = (f"판정 입력 R2-02 L2(H19 합친, R74): {v2} — 합친 Δ {pL['delta']:+.4f} [{pL['ci95'][0]:+.4f}, {pL['ci95'][1]:+.4f}] (고침 {pL['fix']} / 망침 {pL['brk']}, 2 SD {pL['two_sd']:.4f}) "
             f"vs T {T:.4f} = H19 단독 {pH['delta']:+.4f}(K0 {'OK' if k0 else 'FAIL'}) + 2 SD; 합친 − H19 {pLH['delta']:+.4f} [{pLH['ci95'][0]:+.4f}, {pLH['ci95'][1]:+.4f}] (고침 {pLH['fix']} / 망침 {pLH['brk']})")
    log(line2)
    RES['lines'] = [line1, line2]
    (OUT / 'h33lm.json').write_text(json.dumps(RES, ensure_ascii=False, indent=1, default=float))
    log('== H33 LM DONE')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback; traceback.print_exc(); print('== H33 LM FAIL', flush=True); sys.exit(1)
