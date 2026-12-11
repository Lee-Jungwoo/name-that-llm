"""v20-H16 실가중치 적재 점검(design 5장 (r), 브리프 실패 기준): Kaggle CPU 커널에서 세 베이스(A와 같은 Kaggle Model) + 공개 <cell>_f0를
우리 학습 코드 길(cl6_load: load_base END 24 → make_net → load_public)로 읽어, B0 fold 0 행 n개(RandomState(0))의 업데이트 전 plain log-prob를
공개 정직 OOF(pub_oof_B0.npz, A LABELS 순서)와 비교한다. 토큰화 = main_prep(A l24_predict와 같음: truncation 384, EOS 없음, 첫 토큰 가림).
  fp32 경로(q8v5 · ll8v5): 몸통 fp32, autocast 없음 → **cos 최소 ≥ 0.999**가 코드 일치 문턱(14B는 fp32가 30 GB RAM에 안 듦 → bf16만)
  bf16 경로(세 칸): 몸통 bf16 + cpu bf16 autocast(TPU 길과 같은 dtype 꼴) → cos 중앙값 · argmax 일치(K0 bf16 여유 근거, design 3.2)
    python realchk.py --data <comp dir> --pub_oof <pub_oof_B0.npz> --fold_csv <fold_B0.csv> --out <dir> [--n 32] [--budget_min 60]
"""
import argparse, gc, glob, json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cl6_load as CL

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--pub_oof', required=True); ap.add_argument('--fold_csv', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=32); ap.add_argument('--budget_min', type=float, default=60)
ap.add_argument('--cells', default='q8v5,ll8v5,q14v5'); ap.add_argument('--modes', default='fp32,bf16'); ap.add_argument('--threads', type=int, default=4)
a = ap.parse_args(); torch.set_num_threads(a.threads); os.makedirs(a.out, exist_ok=True)
T0 = time.time()
def log(*x): print('[%6.0fs]' % (time.time() - T0), *x, flush=True)
A_LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash',
            'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']
tr = pd.read_csv(os.path.join(a.data, 'train.csv'), dtype={'id': str}); tr['text'] = tr.text.fillna('')
fb = pd.read_csv(a.fold_csv, dtype={'id': str}); fold = tr.id.map(dict(zip(fb.id, fb.fold))).values
va = np.where(fold == 0)[0]; rows = np.sort(np.random.RandomState(0).choice(va, min(a.n, len(va)), replace=False))
PO = np.load(a.pub_oof); assert list(PO['labels']) == A_LABELS; pos = {s: i for i, s in enumerate(PO['ids'].astype(str))}
y = tr.model.map({l: i for i, l in enumerate(A_LABELS)}).values
configs = sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))
def model_dir(*parts):
    hits = [os.path.dirname(c) for c in configs if all(p_ in c.lower() for p_ in parts)]; assert hits, parts; return hits[0]
def pub_dir(name):
    hits = glob.glob('/kaggle/input/**/%s/heads.pt' % name, recursive=True); assert hits, name; return os.path.dirname(hits[0])
CELLS = {'q8v5': (('/qwen-3/', '/8b-base/'), True), 'll8v5': (('/llama-3-1-8b-base/',), True), 'q14v5': (('/qwen-3/', '/14b-base/'), False)}   # final norm (A keep 24 / 27)
def cosc(p, q):
    p = p - p.mean(1, keepdims=True); q = q - q.mean(1, keepdims=True); return (p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-12)
REP = {}
for cell in a.cells.split(','):
    parts, fn = CELLS[cell]; path = model_dir(*parts); P = PO['lp_' + cell][np.array([pos[s] for s in tr.id.values[rows]])]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path); pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = tok(list(tr.text.values[rows]), truncation=True, max_length=384)['input_ids']
    order = np.argsort([len(x) for x in enc])
    for mode in a.modes.split(','):
        if mode == 'fp32' and cell == 'q14v5': continue
        t = time.time(); dt = torch.float32 if mode == 'fp32' else torch.bfloat16
        try:
            model = CL.load_base(path, 24, dtype=dt)
            net, n_lora = CL.make_net(model, 24, 24, [2, 4, 6, 8, 12, 16, 20, 24], model.config.hidden_size, 18, 16, 32.0, 0.0, True, final_norm=fn)
            sd, H, _ = CL.read_public(pub_dir(cell + '_f0')); n_in, n_left = CL.load_public(net, sd, H, 24, 24); net.eval()
            log('%s %s: base %s loaded in %.0f s | %d LoRA modules from public f0 (%d public tensors above layer 23 kept) | final norm %s | first token %s (BOS %s)' % (
                cell, mode, path, time.time() - t, n_in, n_left, fn, enc[0][0], tok.bos_token_id))
            G = np.full((len(rows), 18), np.nan, np.float32); t1 = time.time(); done = 0
            with torch.no_grad():
                for i in range(0, len(order), 4):
                    b = order[i:i + 4]; W = max(len(enc[j]) for j in b)
                    ids = torch.full((len(b), W), pad, dtype=torch.long); am = torch.zeros((len(b), W), dtype=torch.long)
                    for r, j in enumerate(b): ids[r, :len(enc[j])] = torch.tensor(enc[j]); am[r, :len(enc[j])] = 1
                    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=(mode == 'bf16')):
                        hs = net.hidden(ids, am)
                    G[b] = net.plain(net.pool(hs, am)).float().log_softmax(-1).numpy(); done += len(b)
                    if time.time() - t1 > a.budget_min * 60: log('%s %s: budget %.0f min reached after %d rows' % (cell, mode, a.budget_min, done)); break
            m = np.isfinite(G).all(1); cc = cosc(G[m], P[m]); ag = float((G[m].argmax(1) == P[m].argmax(1)).mean())
            r_ = dict(rows=int(m.sum()), cos_min=float(cc.min()), cos_median=float(np.median(cc)), cos_p05=float(np.quantile(cc, 0.05)), argmax_agree=ag,
                      acc_ours=float((G[m].argmax(1) == y[rows][m]).mean()), acc_pub=float((P[m].argmax(1) == y[rows][m]).mean()),
                      max_abs_dlogp=float(np.abs(G[m] - P[m]).max()), s_per_row=(time.time() - t1) / max(1, done), load_s=time.time() - t - (time.time() - t1))
            if mode == 'fp32': r_['code_match'] = bool(r_['cos_min'] >= 0.999)
            else: r_['k0_default_pass'] = bool(r_['cos_median'] >= 0.999 and ag >= 0.98)
            REP['%s_%s' % (cell, mode)] = r_; log(cell, mode, json.dumps(r_))
            np.savez(os.path.join(a.out, 'realchk_%s_%s.npz' % (cell, mode)), rows=rows, ids=tr.id.values[rows].astype(str), lp=G, pub=P)
        except Exception as e:
            import traceback; traceback.print_exc(); REP['%s_%s' % (cell, mode)] = dict(error=repr(e)[:300]); log(cell, mode, 'ERROR', repr(e)[:300])
        finally:
            for v in ('net', 'model', 'sd', 'H'):
                if v in globals(): del globals()[v]
            gc.collect()
        json.dump(REP, open(os.path.join(a.out, 'realchk.json'), 'w'), indent=1)
ok = {c: (REP.get(c + '_fp32', {}).get('code_match') if c != 'q14v5' else (REP.get('q14v5_bf16', {}).get('cos_median', 0) >= 0.999)) for c in a.cells.split(',')}
REP['cell_ok'] = ok; json.dump(REP, open(os.path.join(a.out, 'realchk.json'), 'w'), indent=1)
print('== REALCHK', json.dumps(ok), flush=True)
