"""v22-H7 kernel builder (design.md 2장, ff81248): all train rows, Qwen tokenizer (store p1 tokenizer.json, sha 0997f410…) text only,
512 cut. Writes kernel_h7/{ntl-v22-h7-qwen24t.ipynb, kernel-metadata.json}.

    out/venv_torch/venv/bin/python analysis_v22/H7_qwen24t/make_h7.py [--slug-suffix b]
"""
import argparse, base64, hashlib, json, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
TOK = Path(os.environ.get('H7_TOKENIZER', '/tmp/claude-1001/s/990478321794/scratchpad/q24/meta/tokenizer.json'))
GUARD_S, READER_DEADLINE_S = 2400, 2100


def counts():
    from tokenizers import Tokenizer
    assert hashlib.sha256(TOK.read_bytes()).hexdigest() == '0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3'
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv', dtype={'id': str})
    tk = Tokenizer.from_file(str(TOK))
    n = [min(512, len(e.ids)) for e in tk.encode_batch([t if isinstance(t, str) else '' for t in tr.text], add_special_tokens=False)]
    return len(n), int(sum(n))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--slug-suffix', default='')
    ap.add_argument('--single', action='store_true', help='1-T4 script kernel (design 8장)'); a = ap.parse_args()
    name = 'ntl-v22-h7-qwen24t' + a.slug_suffix; kd = HERE / ('kernel_h7' + a.slug_suffix)
    if a.single:
        guard, dead, att = 3300, 3000, "((100_000, 4096, 'fp16', 1), (50_000, 2048, 'fp32', 0))"
    else:
        guard, dead, att = GUARD_S, READER_DEADLINE_S, "((200_000, 4096, 'fp16', 1), (70_000, 2048, 'fp32', 0))"
    n, ntok = counts()
    reader = (HERE / 'qwen_reader.py').read_bytes(); rsha = hashlib.sha256(reader).hexdigest()
    src = (HERE / 'nb_h7.py').read_text()
    for k, v in (('@@GUARD_S@@', guard), ('@@READER_DEADLINE_S@@', dead), ('@@ATTEMPTS@@', att), ('@@N_EXPECT@@', n), ('@@TOK_EXPECT@@', ntok),
                 ('@@READER_B64@@', base64.b64encode(reader).decode()), ('@@READER_SHA@@', rsha)):
        src = src.replace(k, str(v))
    assert '@@' not in src
    nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(True)}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'},
                       'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook',
                                  'isGpuEnabled': True}},
          'nbformat': 4, 'nbformat_minor': 4}
    kd.mkdir(exist_ok=True)
    code = f'{name}.py' if a.single else f'{name}.ipynb'
    (kd / code).write_text(src if a.single else json.dumps(nb, indent=1))
    meta = {'id': f'blkbeansoymilk/{name}', 'title': name, 'code_file': code, 'language': 'python', 'kernel_type': 'script' if a.single else 'notebook',
            'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False, 'keywords': [],
            'dataset_sources': [], 'kernel_sources': [], 'competition_sources': ['name-that-llm'],
            'model_sources': [f'rameshln/ntl-qwen24t-q2-store/PyTorch/q2-g64-p{i}/1' for i in (1, 2, 3)], 'machine_shape': 'NvidiaTeslaT4'}
    (kd / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    nsha = hashlib.sha256((kd / code).read_bytes()).hexdigest()
    print(f'{kd.name} written: rows {n} tokens {ntok}, reader sha {rsha[:12]}, ipynb sha {nsha[:12]}, notebook {len(src)} chars')


if __name__ == '__main__':
    main()
