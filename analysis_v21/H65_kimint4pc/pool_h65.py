"""v21-H65 card 1 (PC 3060): LoRA-off pooled layers of the q38r 27B NF4 base (greghavens/Qwen3.8-27B-bnb-4bit, the bytes A's q38r
stage loads) on ALL train rows, for an honest-OOF head judged on the Cq base (R78) and a kimi-vs-rest probe compared with the Kimi-K3
INT3 layer-69 probe on the same 1,168 rows (H35 + H58).

Reuses v21-H37 q38r_split (CPU-tested two-part path, PC gates R · C · P PASS). Differences:
  * one part on disk at a time (make part j -> run every row -> delete part j): peak disk = the larger part (8.8 GB), PC df stays < 75 %.
  * LoRA off only (base weights; never trained on train -> honest features), no head.
  * pooling per layer in Q.POOL_LAYERS [16, 26, 35, 45, 54, 63]: masked mean (first token dropped, = q38r pooling) and the last real
    token (the eos 248046 position) -> 'mean_<l>' · 'last_<l>' float16 (n, hidden).
  * gate C again on train head(4): masked mean at 63 vs check_l63_mean.npy (cos >= 0.99, H37 C gate).

    python -u pool_h65.py --base <greghavens dir> --config <bundle_config.json> --work <parts dir> --train train.csv \
        --check <check_l63_mean.npy> --out pool_h65.npz [--rows N] [--bs 4] [--df-max 75]
End line: '== H65 POOL DONE ...' (or a Python error -> the shell writes FAIL).
"""
import argparse, json, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'H37_q38r'))
import q38r_reader as Q  # noqa: E402
import q38r_split as S  # noqa: E402

EOS = 248046            # v21-H37 gate R chose <|im_end|> (argmax agree 1.0 with the public stage1 OOF)


def df_used(path):
    u = shutil.disk_usage(path); return 100.0 * u.used / (u.used + u.free)


def make_part(shards, config_path, out, j, parts):
    """S.make_halves for ONE part (same body, same checks)."""
    cfg = json.loads(Path(config_path).read_text()); tc = cfg['text_config']; lo, hi = parts[j]
    assert tc['num_hidden_layers'] == parts[-1][1] and parts[0][0] == 0, tc['num_hidden_layers']
    d = Path(out) / f'part{j}'; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    wm = S.write_half([Path(s) for s in shards], d, lo, hi, embed=(j == 0)); n = hi - lo
    assert all(sum(f'.layers.{i}.' in k for k in wm) > 0 for i in range(n)) and not any(f'.layers.{n}.' in k for k in wm)
    (d / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {}, 'weight_map': wm}))
    c = json.loads(json.dumps(cfg)); c['text_config'].update(num_hidden_layers=n, layer_types=tc['layer_types'][lo:hi])
    if j:
        c['text_config'].update(vocab_size=16, pad_token_id=None)
    (d / 'config.json').write_text(json.dumps(c, indent=1))
    return d, round(sum(p.stat().st_size for p in d.glob('*.safetensors')) / 1e9, 2)


class HalfL(S.Half):
    """S.Half + last-real-token pooling; the plain 'raw' mean (padding included) is dropped."""

    def _pool_hook(self, l):
        def hook(mod, a, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            m = self.cur['m'].to(h.device)
            self.pooled[l] = ((h.float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu()
            last = self.cur['last'].to(h.device)
            self.cur.setdefault('lastp', {})[l] = h[self.torch.arange(h.shape[0], device=h.device), last].float().cpu()
        return hook

    def run(self, ids=None, mask=None, embeds=None):
        torch = self.torch
        mp = mask.clone(); mp[:, 0] = 0
        self.cur = {'m': mp.unsqueeze(-1).float(), 'last': mask.sum(1) - 1}; self.pooled = {}
        with torch.inference_mode():
            if embeds is None:
                self.lm(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev), use_cache=False)
            else:
                self.lm(inputs_embeds=embeds.to(self.dev), attention_mask=mask.to(self.dev), use_cache=False)
        return dict(pooled=dict(self.pooled), last=dict(self.cur.get('lastp', {})), edge=self.cur['edge'])


def pool_all(part_dir_fn, parts, tok, texts, bs, log, quantized=True, dtype=None, device_map=None, after_part=None):
    """part_dir_fn(j) -> folder of part j (made on demand). Returns {'mean': {l: (n,H)}, 'last': {l: (n,H)}, 'time': {...}}."""
    import torch, gc
    n = len(texts); bl = S.batches(tok, texts, EOS, bs); edges = {}; R = {'mean': {}, 'last': {}}; TIM = {}
    for j, (lo, hi) in enumerate(parts):
        t = time.time(); d = part_dir_fn(j); TIM[f'make{j}'] = round(time.time() - t, 1)
        t = time.time(); model = S.load_half(d, quantized=quantized, dtype=dtype, device_map=device_map); hf = HalfL(model, lo, hi - lo)
        hf.enabled = False; TIM[f'load{j}'] = round(time.time() - t, 1)
        log(f'part {j} {lo}-{hi} made {TIM[f"make{j}"]}s loaded {TIM[f"load{j}"]}s gpu GiB',
            round(torch.cuda.memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else 0)
        t = time.time(); done = 0; last_j = j == len(parts) - 1
        for bi, (idx, ids, mask) in enumerate(bl):
            o = hf.run(ids=ids if j == 0 else None, mask=mask, embeds=None if j == 0 else edges[bi])
            for l, v in o['pooled'].items():
                R['mean'].setdefault(l, np.zeros((n, v.shape[-1]), np.float16))[idx] = v.numpy().astype(np.float16)
                R['last'].setdefault(l, np.zeros((n, v.shape[-1]), np.float16))[idx] = o['last'][l].numpy().astype(np.float16)
            edges[bi] = None if last_j else o['edge']
            done += len(idx)
            if bi % 100 == 0 or bi == len(bl) - 1:
                el = time.time() - t; log(f'part {j}: {done}/{n} rows {el:.0f}s ({el / max(done, 1):.3f} s/row/part)')
        if torch.cuda.is_available():
            torch.cuda.synchronize(); TIM[f'peak{j}_gib'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2); torch.cuda.reset_peak_memory_stats()
        TIM[f'run{j}'] = round(time.time() - t, 1)
        del hf, model; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if after_part:
            after_part(j)
    R['time'] = TIM
    return R


def cos_gate(mean63, ref):
    A = mean63.astype(np.float64); B = ref.astype(np.float64)
    A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True); M = A @ B.T
    return dict(diag=np.round(np.diag(M), 4).tolist(), best_per_ref=np.round(M.max(0), 4).tolist(), pass_=bool(M.max(0).min() >= 0.99))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--glob', default='model-*-of-*.safetensors')
    ap.add_argument('--config', required=True); ap.add_argument('--work', required=True); ap.add_argument('--train', required=True)
    ap.add_argument('--tokenizer', default=None); ap.add_argument('--check', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--rows', type=int, default=0, help='first N train rows only (0 = all)'); ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--df-max', type=float, default=75.0); ap.add_argument('--smoke', action='store_true', help='CPU, unquantized fp32 tiny model')
    a = ap.parse_args(argv)
    import torch
    from transformers import AutoTokenizer
    t0 = time.time(); log = lambda *x: print(f'[{time.time() - t0:7.1f}s]', *x, flush=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.base, local_files_only=True)
    assert tok.convert_ids_to_tokens(EOS) == '<|im_end|>', tok.convert_ids_to_tokens(EOS)
    tr = pd.read_csv(a.train)
    if a.rows:
        tr = tr.head(a.rows)
    texts = tr.text.fillna('').tolist(); shards = sorted(Path(a.base).glob(a.glob)); assert shards, a.base
    parts = S.PARTS; work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    log(f'rows {len(texts)} shards {len(shards)} parts {parts} df {df_used(work):.1f}%')

    def part_dir(j):
        d, gb = make_part(shards, a.config, work, j, parts); u = df_used(work); log(f'part {j} made {gb} GB, df {u:.1f}%')
        if u >= a.df_max:
            shutil.rmtree(d, ignore_errors=True); raise SystemExit(f'== H65 POOL FAIL: disk {u:.1f}% >= {a.df_max} after part {j} (part deleted)')
        return d
    dm = {'': 0} if torch.cuda.is_available() and not a.smoke else None
    R = pool_all(part_dir, parts, tok, texts, a.bs, log, quantized=not a.smoke, dtype=torch.float32 if a.smoke else None, device_map=dm,
                 after_part=lambda j: shutil.rmtree(work / f'part{j}', ignore_errors=True))
    head4 = [texts.index(x) for x in pd.read_csv(a.train).head(4).text.fillna('').tolist()] if len(texts) >= 4 else []
    C = cos_gate(R['mean'][63][head4], np.load(a.check, allow_pickle=False)) if head4 else {'pass_': None}
    arr = {f'{k}_{l}': v for k in ('mean', 'last') for l, v in R[k].items()}
    np.savez(a.out, ids=np.array(tr.id.astype(str).tolist()), layers=np.array(sorted(R['mean'])), eos=np.array(EOS), **arr)
    rec = dict(rows=len(texts), layers=sorted(int(l) for l in R['mean']), hidden=int(next(iter(R['mean'].values())).shape[1]), time=R['time'],
               C=C, total_s=round(time.time() - t0, 1), s_per_row=round(sum(v for k, v in R['time'].items() if k.startswith('run')) / len(texts), 4),
               nan=int(sum(int((~np.isfinite(v.astype(np.float32))).sum()) for v in arr.values())), gpu=torch.cuda.get_device_name(0) if dm else 'cpu')
    Path(a.out).with_suffix('.json').write_text(json.dumps(rec, indent=1))
    log(json.dumps({k: rec[k] for k in ('rows', 'hidden', 'time', 's_per_row', 'nan')}))
    print('== H65 POOL DONE', 'C', C.get('pass_'), C.get('best_per_ref'), 'rows', len(texts), 'nan', rec['nan'], flush=True)
    return rec


if __name__ == '__main__':
    main()
