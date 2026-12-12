"""v21-H25 Av734all 빌드 · 점검(design c5a59eb 5장). 노트북 = Av734oof(H18) + H19 rcc(셀 A · infer.py Gte 저장 · 셀 B) + H14 E2(infer.py e2_assign · E2 셀).
모든 덧붙임은 이미 커밋된 세 노트북의 바이트를 그대로 옮김. push하지 않음(S1).

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python analysis_v21/H25_all/make_h25.py <scratch_dir>
"""
import copy, hashlib, json, os, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; DS = ROOT / 'out/v21/H19/ds'
sys.path.insert(0, str(DS)); sys.path.insert(0, str(ROOT / 'tools/exp_queue')); sys.path.insert(0, str(ROOT / 'tools/eval'))
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
import expq  # noqa: E402

SLUG = 'ntl-v21-h25-av734all'
KD = HERE / 'kernel_Av734all'
K_P20 = ROOT / 'analysis_v20/H19_av734/kernel_Av734p20'
K_OOF = ROOT / 'analysis_v21/H18_q8oof/kernel_Av734oof'
K_RCC = ROOT / 'analysis_v21/H19_resid_cell/kernel_Av734rcc'
K_E2 = ROOT / 'analysis_v21/H14_av734e2/kernel_Av734e2'
TRIM = {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook', 'isGpuEnabled': True}
RES = {}
src = lambda c: ''.join(c['source'])


def load(d):
    m = json.loads((d / 'kernel-metadata.json').read_text()); p = d / m['code_file']
    return m, json.loads(p.read_text()), hashlib.sha256(p.read_bytes()).hexdigest()


def one(s, old, new):
    assert s.count(old) == 1, (old[:80], s.count(old)); return s.replace(old, new)


def split_src(s):
    lines = s.splitlines(True); return lines


def build():
    mP, P, shP = load(K_P20); mO, O, shO = load(K_OOF); mR, R, shR = load(K_RCC); mE, E, shE = load(K_E2)
    cP, cO, cR, cE = ([src(c) for c in x['cells']] for x in (P, O, R, E))
    # 출처 노트북 구조 확인(각 판의 Av734p20 대비 차이 = 알려진 자리뿐)
    assert len(cP) == len(cO) == 41 and len(cR) == 43 and len(cE) == 42
    assert [i for i in range(41) if cP[i] != cO[i]] == [3, 24, 27]
    assert cR[:9] == cP[:9] and cR[10:25] == cP[9:24] and cR[26:36] == cP[25:35] and cR[37:] == cP[35:]
    assert cE[:24] == cP[:24] and cE[25:35] == cP[25:35] and cE[36:] == cP[35:]
    rA, rB, e2cell = R['cells'][9], R['cells'][36], E['cells'][35]
    assert 'ours (v21-H19, part 1)' in src(rA) and 'ours (v21-H19, part 2)' in src(rB) and 'E2 selftest ok' in src(e2cell)
    # infer.py: H18 판 위에 H19 · H14의 Av734p20 대비 고침을 그대로
    p24, o24, r24, e24 = cP[24], cO[24], cR[25], cE[24]
    WP0 = "def write_pred(pred, tag):\n"
    h19_blk = r24[r24.index(WP0) + len(WP0):r24.index("    sub = pd.DataFrame({'id': test.id.values")]
    assert h19_blk.startswith('    try:   # ours (v21-H19)') and r24 == p24.replace(WP0, WP0 + h19_blk, 1)
    e2_head = e24[e24.index('def e2_assign(pred, S, G):'):e24.index("    sub = pd.DataFrame({'id': test.id.values")]
    WP_OLD_P = p24[p24.index(WP0):p24.index("    sub = pd.DataFrame({'id': test.id.values")]
    assert WP_OLD_P == WP0
    calls = [("    write_pred(decide(P), tag)\n", "    write_pred(decide(P), tag, decide_scores(P))\n"),
             ("            write_pred(probs.argmax(1), 'final blend with native q8')\n",
              "            write_pred(probs.argmax(1), 'final blend with native q8', np.log(np.maximum(probs, 1e-15)))\n")]
    chk = one(p24, WP0, e2_head)
    for a_, b_ in calls: chk = one(chk, a_, b_)
    assert chk == e24, 'H14 infer.py 고침이 알려진 세 자리가 아님'
    # 합침: E2 write_pred 머리(e2_assign 정의 + 새 서명 + E2 블록) 앞에 H19 블록을 둠 → Gte 저장(H19) → E2 → 쓰기
    e2_sig = 'def write_pred(pred, tag, S=None):\n'
    assert e2_head.count(e2_sig) == 1
    new_head = e2_head.replace(e2_sig, e2_sig + h19_blk, 1)
    a24 = one(o24, WP0, new_head)
    for a_, b_ in calls: a24 = one(a24, a_, b_)
    nb = copy.deepcopy(O)
    nb['cells'][24]['source'] = split_src(a24)
    cells = nb['cells']
    # 셀 34(후처리) 뒤: H19 셀 B → E2 셀. 셀 8(pool assert) 뒤: H19 셀 A
    cells = cells[:35] + [copy.deepcopy(rB), copy.deepcopy(e2cell)] + cells[35:]
    cells = cells[:9] + [copy.deepcopy(rA)] + cells[9:]
    nb['cells'] = cells
    nb['metadata'] = copy.deepcopy(O['metadata']); nb['metadata']['kaggle'] = dict(TRIM)
    m = copy.deepcopy(mO); m.update(id=f'blkbeansoymilk/{SLUG}', title=SLUG, code_file=f'{SLUG}.ipynb')
    m['dataset_sources'] = mO['dataset_sources'] + ['blkbeansoymilk/ntl-v21-h19-resid-ds']
    assert mR['dataset_sources'] == mP['dataset_sources'] + ['blkbeansoymilk/ntl-v21-h19-resid-ds']
    KD.mkdir(exist_ok=True)
    (KD / 'kernel-metadata.json').write_text(json.dumps(m, indent=2) + '\n')
    (KD / m['code_file']).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n')
    sh = hashlib.sha256((KD / m['code_file']).read_bytes()).hexdigest()
    rec = dict(sources=dict(p20=shP, oof=shO, rcc=shR, e2b=shE), ipynb_sha256=sh, cells=len(cells))
    (KD / 'make_record.json').write_text(json.dumps(rec, indent=1) + '\n')
    RES['build'] = rec; print('build', rec, flush=True)
    return nb, m, (P, O, R, E), (mP, mO, mR, mE), a24


def N_M(nb, m, srcs, metas, a24):
    P, O, R, E = srcs; mP, mO, mR, mE = metas
    c = [src(x) for x in nb['cells']]; cO = [src(x) for x in O['cells']]
    added = [i for i, s in enumerate(c) if s.startswith('# ours (v21-H19, part') or 'E2 selftest ok' in s]
    order = [('A' if 'part 1' in c[i] else 'B' if 'part 2' in c[i] else 'E2') for i in added]
    rest = [s for i, s in enumerate(c) if i not in added]
    diff = [i for i in range(41) if rest[i] != cO[i]]
    # 덧붙인 셀 = 출처 바이트 그대로
    same_src = c[added[0]] == src(R['cells'][9]) and c[added[1]] == src(R['cells'][36]) and c[added[2]] == src(E['cells'][35])
    # 셀 위치: A는 pool assert 셀 바로 뒤, B · E2는 후처리 셀(Av734p20 셀 34) 바로 뒤
    pool_i = next(i for i, s in enumerate(c) if 'the Open Pool must be our private copy' in s)
    post_i = c.index(src(P['cells'][34]))
    pos_ok = added == [pool_i + 1, post_i + 1, post_i + 2] and order == ['A', 'B', 'E2']
    # infer.py: l24_predict 원문 = H18 판(TRPRE 키의 l24 sha가 그대로) · gauss 길 그대로 · compile
    fn = lambda s: s[s.index('@torch.no_grad()\ndef l24_predict'):s.index('\n\n', s.index('return P_acc, (C_acc if groups is not None else None)\n'))]
    l24_same = fn(a24) == fn(cO[24])
    body = a24.split('\n', 1)[1]; compile(body, 'infer.py', 'exec')
    has = all(k in a24 for k in ('def e2_assign', "np.save('/kaggle/temp/h19_gte.npy'", "np.save('/kaggle/temp/e2_gte.npy'", 'def gpre_load', '--gauss_pre'))
    i_h19, i_e2 = a24.index("np.save('/kaggle/temp/h19_gte.npy'"), a24.index("pred, _e2 = e2_assign(pred, S, Gte)")
    RES['N'] = dict(cells=len(c), added=added, order=order, other_diff_vs_oof=diff, added_bytes_same=same_src, positions_ok=pos_ok,
                    l24_source_same=l24_same, infer_has=has, h19_gte_before_e2=i_h19 < i_e2,
                    ok=len(c) == 44 and diff == [24] and same_src and pos_ok and l24_same and has and i_h19 < i_e2)
    md = sorted(k for k in set(mO) | set(m) if mO.get(k) != m.get(k))
    RES['M'] = dict(diff_keys_vs_oof=md, nb_kaggle_meta=nb['metadata']['kaggle'],
                    ok=md == ['code_file', 'dataset_sources', 'id', 'title'] and m['dataset_sources'][-1] == 'blkbeansoymilk/ntl-v21-h19-resid-ds'
                    and m['dataset_sources'][:-1] == mO['dataset_sources'] and m['is_private'] and not m['enable_internet']
                    and m['machine_shape'] == 'NvidiaTeslaT4' and nb['metadata']['kaggle'] == TRIM and 'dockerImageVersionId' not in json.dumps(nb['metadata'])
                    and 'docker_image' not in m)
    print('N', RES['N']); print('M', RES['M'], flush=True)


def F(nb, sc):
    """가짜 test(train 앞 600행): 셀 B(H19) → E2 셀을 노트북 순서로 exec. 기대 = e2_assign(decide(…)) 직접 계산.
    + infer.py의 write_pred를 꺼내 Gte 두 파일 저장 · E2 적용 확인. + FAST 길: H19 셀 B FAST · E2 셀 FAST selftest."""
    import h19core as C
    from judge_h20 import load_base
    from ntl_eval import LABELS
    c = [src(x) for x in nb['cells']]
    B = next(s for s in c if s.startswith('# ours (v21-H19, part 2)')); E2c = next(s for s in c if 'E2 selftest ok' in s)
    tr, logA, y, fold = load_base(); n = 600
    labels = sorted(LABELS); perm = [LABELS.index(l) for l in labels]
    Pf = np.exp(logA[:n][:, perm]); Pf /= Pf.sum(1, keepdims=True)
    fk = Path(sc) / 'F'; shutil.rmtree(fk, ignore_errors=True); fk.mkdir(parents=True)
    tr.iloc[:n][['id', 'text']].astype({'id': str}).to_csv(fk / 'test.csv', index=False)
    ref = np.load(DS / 'h19_ref.npz')
    np.savez(fk / 'h19_test.npz', ids=ref['ids'][:n], S=ref['S'][:n], T=ref['T'][:n], timing='fake', **{f'adk_{f}': ref[f'adk_{f}'][:n] for f in C.ADK_FAMS})
    G = np.arange(n) // 3; G[::7] = G[::7] + 10000   # 크기 1 · 2 · 3 섞인 묶음
    G = np.unique(G, return_inverse=True)[1]
    np.save(fk / 'h19_gte.npy', G)
    out = fk / 'sub.parquet'; base = pd.DataFrame({'id': tr.id.astype(str).values[:n], 'model': np.array(labels)[Pf.argmax(1)]})
    base.to_parquet(out, index=False)
    E2r = E2c.replace("'/kaggle/temp/e2_gte.npy'", repr(str(fk / 'h19_gte.npy')))
    assert E2r != E2c
    g = dict(FAST_COMMIT=False, H19_DS=str(DS), H19_OK=True, H19_TMP=str(fk), OUT=str(out), V1_TEST_CSV=str(fk / 'test.csv'),
             P_final=Pf, labels=labels, NB_T0=time.time(), np=np, pd=pd)
    t = time.time(); exec(compile(B, 'h19_b', 'exec'), g); after_b = pd.read_parquet(out).model.values.copy()
    exec(compile(E2r, 'e2', 'exec'), g); got = pd.read_parquet(out).model.values; sec = time.time() - t
    # 기대
    adk, rt, meta = C.load_heads(str(DS)); z = np.load(fk / 'h19_test.npz')
    e1, info = C.decide(np.log(np.clip(Pf, 1e-15, None)), labels, base.model.values, z['S'], z['T'], G, {f: z[f'adk_{f}'] for f in C.ADK_FAMS}, rt, meta)
    eg = dict(np=np); exec(compile(E2c[E2c.index('def e2_assign'):E2c.index('\n\n\nif FAST_COMMIT')] if '\n\n\nif FAST_COMMIT' in E2c else
                                   E2c[E2c.index('def e2_assign'):E2c.index('if FAST_COMMIT')], 'e2f', 'exec'), eg)
    cur = np.array([labels.index(x) for x in e1]); e2n, e2i = eg['e2_assign'](cur, np.log(np.clip(Pf, 1e-15, None)), G)
    exp = np.array(labels)[e2n]
    ch_b, ch_e = int((after_b != base.model.values).sum()), int((got != after_b).sum())
    ok_seq = (after_b == e1).all() and (got == exp).all() and ch_b > 0 and ch_e > 0
    # 둘 다 실패 길: npz · gte 없음 → 바이트 그대로
    base.to_parquet(out, index=False); b0 = out.read_bytes()
    os.rename(fk / 'h19_test.npz', fk / 'off.npz'); os.rename(fk / 'h19_gte.npy', fk / 'off.npy')
    g2 = dict(g, NB_T0=time.time()); exec(compile(B.replace('< 60:', '< 2:'), 'h19_b', 'exec'), g2); exec(compile(E2r, 'e2', 'exec'), g2)
    ok_skip = out.read_bytes() == b0
    os.rename(fk / 'off.npz', fk / 'h19_test.npz'); os.rename(fk / 'off.npy', fk / 'h19_gte.npy')
    # E2 FAST selftest
    g3 = dict(FAST_COMMIT=True, np=np, pd=pd); exec(compile(E2c, 'e2', 'exec'), g3)
    # infer.py write_pred: 꺼내서 Gte 저장 두 파일 + E2 적용
    a24 = src(nb['cells'][next(i for i, s in enumerate(c) if s.startswith('%%writefile infer.py'))])
    wp = a24[a24.index('def e2_assign(pred, S, G):'):a24.index('\n\n', a24.index("    sub = pd.DataFrame({'id': test.id.values"))]
    wp = wp.replace("'/kaggle/temp'", repr(str(fk / 'kt'))).replace("'/kaggle/temp/h19_gte.npy'", repr(str(fk / 'kt/h19_gte.npy'))) \
        .replace("'/kaggle/temp/e2_gte.npy'", repr(str(fk / 'kt/e2_gte.npy')))
    logs = []
    gw = dict(np=np, pd=pd, os=os, Gte=G, LABELS=labels, log=lambda *a: logs.append(' '.join(map(str, a))), test=pd.DataFrame({'id': base.id.values}))
    exec(compile(wp.split("    sub = pd.DataFrame")[0] + "    return pred\n", 'wp', 'exec'), gw)
    pr = gw['write_pred'](Pf.argmax(1), 'x', np.log(Pf))
    ok_wp = (fk / 'kt/h19_gte.npy').is_file() and (fk / 'kt/e2_gte.npy').is_file() and (pr == gw['e2_assign'](Pf.argmax(1), np.log(Pf), G)[0]).all() \
        and (gw['write_pred'](Pf.argmax(1), 'x') == Pf.argmax(1)).all()
    RES['F'] = dict(changed_by_rcc=ch_b, changed_by_e2_after=ch_e, rcc_info=info, e2_info=e2i, seq_equal_direct=bool(ok_seq), sec=round(sec, 2),
                    skip_both_bytes_same=bool(ok_skip), e2_fast_selftest=True, write_pred_ok=bool(ok_wp), log=logs[-2:],
                    ok=bool(ok_seq and ok_skip and ok_wp))
    print('F', RES['F'], flush=True)


def R_():
    req = dict(requester_name='T1 v21-H25', requester_dispatch='ctx_a1a047d5028d', kind='kaggle_kernel',
               title='v21-H25 Av734all: Av734oof(H18 oofprm) + H19 rcc(무리 안 head W0.25) + H14 E2(묶음 안 Hungarian), 세 판 바이트 합침. FAST_COMMIT 짧은 경로, hard 1.0h, T4. 제출은 S1 / T1 v21-H25 (ctx_a1a047d5028d)',
               job_id='v21_h25_av734all', kernel_dir='analysis_v21/H25_all/kernel_Av734all', download_dir='out/v21/H25/kernel_out_Av734all',
               outputs=['out/v21/H25/kernel_out_Av734all/submission.parquet', 'out/v21/H25/kernel_out_Av734all/variant-proof.json'],
               done_marker='rows: [245586] (v20 = 245,586)', fail_marker='H3 FAIL', timeout_h=1.0)
    sub = dict(title='v21-H25 Av734all 제출 (S1 결정 때만, 대리 PASS 뒤): Av734p20 + H18 oofprm + H19 rcc + H14 E2. 문턱(결과 전 c5a59eb): ≥0.736 채택 · >0.734 v22 · 0.733~0.734 묶음 · ≤0.732 닫음',
               requester_name='S1', requester_dispatch='ctx_e33261833b1a', kind='kaggle_submit', job_id='v21_h25_av734all_submit', s1_decision=True,
               competition='name-that-llm', kernel=f'blkbeansoymilk/{SLUG}', kernel_version=1, file='submission.parquet',
               message='v21-H25 Av734all: Av734p20 (public 0.734 copy) + q8v5 gauss OOF prm + within-family head step + no repeated label inside recovered prompt groups')
    (HERE / 'req').mkdir(exist_ok=True)
    (HERE / 'req/av734all.json').write_text(json.dumps(req, indent=2, ensure_ascii=False) + '\n')
    (HERE / 'req/submit_av734all.json').write_text(json.dumps(sub, indent=2, ensure_ascii=False) + '\n')
    cfg = expq.Config(repo_root=str(ROOT))
    e1, _ = expq.validate(req, cfg); e2, _ = expq.validate(sub, cfg)
    RES['R'] = dict(errors_kernel=e1, errors_submit=e2, ok=not e1 and not e2)
    print('R', RES['R'], flush=True)


if __name__ == '__main__':
    nb, m, srcs, metas, a24 = build(); N_M(nb, m, srcs, metas, a24); F(nb, sys.argv[1]); R_()
    ok = all(v.get('ok', True) for v in RES.values())
    (HERE / 'logs').mkdir(exist_ok=True)
    (HERE / 'logs/make_h25.json').write_text(json.dumps(RES, indent=1, default=str, ensure_ascii=False))
    print('== MAKE H25 ' + ('PASS' if ok else 'FAIL') + ' ==', {k: v.get('ok') for k, v in RES.items()})
