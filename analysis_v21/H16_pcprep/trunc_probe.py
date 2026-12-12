"""v21-H16 카드 1 P0 (PC): A가 판독기 기반 모델을 keep 층만 쓰는데, from_pretrained가 안 쓰는 층(keep 위 · lm_head)까지 디스크에서 읽는가?

usage:
  python trunc_probe.py build --base DIR --keep 24 --out DIR        # keep 층 + embed + norm만 담은 사본(키 이름 · dtype · config 그대로)
  python trunc_probe.py evict DIR [DIR ...]                         # sync 뒤 posix_fadvise(DONTNEED)로 page cache 비움(root 필요 없음)
  python trunc_probe.py load --path DIR --keep 24 --out JSON [--feat NPZ] [--train CSV]
      A 셀 24 l24_predict와 같은 꼴(AutoConfig num_hidden_layers=keep, layer_types 자름, use_cache False, fp16, device_map {'':0})로 올리고
      /proc/self/io read_bytes 차 · 올리기 초 · 매개변수 sha256 · (GPU면) train 4글 L24 평균 특징을 남김
"""
import argparse, hashlib, json, os, sys, time


def io_read():
    for l in open('/proc/self/io'):
        if l.startswith('read_bytes:'):
            return int(l.split()[1])
    return -1


def shard_files(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.safetensors'))


def cmd_build(a):
    from safetensors import safe_open
    from safetensors.torch import save_file
    import shutil
    os.makedirs(a.out, exist_ok=True)
    idx = json.load(open(os.path.join(a.base, 'model.safetensors.index.json')))
    def keep_key(k):
        if k.startswith('lm_head.'):
            return False
        if k.startswith('model.layers.'):
            return int(k.split('.')[2]) < a.keep
        return True
    wm, kept_bytes, all_bytes = {}, 0, 0
    for sh in sorted(set(idx['weight_map'].values())):
        out = {}
        with safe_open(os.path.join(a.base, sh), framework='pt') as f:
            for k in f.keys():
                t = f.get_tensor(k)
                nb = t.numel() * t.element_size(); all_bytes += nb
                if keep_key(k):
                    out[k] = t.contiguous(); kept_bytes += nb; wm[k] = sh
        if out:
            save_file(out, os.path.join(a.out, sh), metadata={'format': 'pt'})
        del out
    json.dump({'metadata': {'total_size': kept_bytes}, 'weight_map': wm}, open(os.path.join(a.out, 'model.safetensors.index.json'), 'w'), indent=1)
    for f in os.listdir(a.base):
        if not f.endswith('.safetensors') and f != 'model.safetensors.index.json' and os.path.isfile(os.path.join(a.base, f)):
            shutil.copyfile(os.path.join(a.base, f), os.path.join(a.out, f))
    r = {'kept_tensor_bytes': kept_bytes, 'all_tensor_bytes': all_bytes, 'kept_keys': len(wm), 'all_keys': len(idx['weight_map']), 'keep': a.keep}
    json.dump(r, open(os.path.join(a.out, 'h16_build.json'), 'w'))
    print('BUILD', json.dumps(r), flush=True)


def cmd_evict(a):
    os.sync()
    n = 0
    for d in a.dirs:
        for p in shard_files(d):
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); n += 1
            finally:
                os.close(fd)
    print('EVICT files', n, flush=True)


def cmd_load(a):
    import numpy as np, torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    cfg = AutoConfig.from_pretrained(a.path); tc = cfg.text_config if hasattr(cfg, 'text_config') else cfg
    tc.num_hidden_layers = a.keep; tc.use_cache = False
    if getattr(tc, 'layer_types', None) is not None:
        tc.layer_types = tc.layer_types[:a.keep]
    r0, t0 = io_read(), time.time()
    dev = 'cuda'
    try:
        m = AutoModel.from_pretrained(a.path, config=cfg, dtype=torch.float16, device_map={'': 0}).eval()
    except Exception as e:  # 3060 12GB에 못 들어가면 CPU로(읽기 바이트 재기는 같음)
        print('GPU load failed, cpu:', repr(e)[:200], flush=True)
        import gc; gc.collect(); torch.cuda.empty_cache()
        r0, t0 = io_read(), time.time(); dev = 'cpu'
        m = AutoModel.from_pretrained(a.path, config=cfg, dtype=torch.float16, device_map='cpu').eval()
    if dev == 'cuda':
        torch.cuda.synchronize()
    load_s, rb = time.time() - t0, io_read() - r0
    h = hashlib.sha256(); n_par = 0
    for name, p in sorted(m.named_parameters()):
        h.update(name.encode()); h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()); n_par += p.numel()
    res = {'path': a.path, 'keep': a.keep, 'device': dev, 'load_s': round(load_s, 2), 'read_bytes': rb, 'param_sha256': h.hexdigest(),
           'n_params': n_par, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}
    if dev == 'cuda' and a.feat and a.train:
        import pandas as pd
        tok = AutoTokenizer.from_pretrained(a.path)
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        tx = pd.read_csv(a.train).text.astype(str).tolist()[:4]
        L = [2, 4, 6, 8, 12, 16, 20, 24]
        feats = []
        with torch.no_grad():
            for t in tx:
                ids = tok(t, truncation=True, max_length=384, return_tensors='pt')['input_ids'].to('cuda:0')
                hs = m(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
                feats.append(torch.cat([hs[l][0, 1:].float().mean(0).cpu() for l in L]).numpy())
        F = np.stack(feats); np.save(a.feat, F)
        res['feat_sha256'] = hashlib.sha256(F.tobytes()).hexdigest(); res['feat_finite'] = bool(np.isfinite(F).all())
    json.dump(res, open(a.out, 'w'), indent=1)
    print('LOAD', json.dumps(res), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('build'); b.add_argument('--base', required=True); b.add_argument('--keep', type=int, required=True); b.add_argument('--out', required=True)
    e = sp.add_parser('evict'); e.add_argument('dirs', nargs='+')
    l = sp.add_parser('load'); l.add_argument('--path', required=True); l.add_argument('--keep', type=int, required=True); l.add_argument('--out', required=True)
    l.add_argument('--feat', default=''); l.add_argument('--train', default='')
    a = ap.parse_args()
    {'build': cmd_build, 'evict': cmd_evict, 'load': cmd_load}[a.cmd](a)
