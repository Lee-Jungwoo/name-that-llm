"""v22-H5 P0-1 kernel builder (design.md 2장): rows = H74 600 rows, then the rest of train in RandomState(5) order, cut at
sum(n_tok + 1) <= 184,000 (GLM-5.3 tokenizer = Flash tokenizer, 512 cut; checked against siddhant flash:n_tok).
Writes kernel_flash/{ntl-v22-h5-flashint4.ipynb, kernel-metadata.json}, ids_flash.json.

    out/venv_torch/venv/bin/python analysis_v22/H5_engine/make_h5f.py
"""
import base64, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
SIDD = ROOT / 'out/v21/H35/ext/sidd_code'
NAME = 'ntl-v22-h5-flashint4'; KD = HERE / 'kernel_flash'
GUARD_S, LIMIT, SEED = 3000, 184_000, 5


def order():
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv', dtype={'id': str})
    first = (ROOT / 'analysis_v21/H74_streamprobe/rows_h74.txt').read_text().split()
    assert len(first) == 600 and set(first) <= set(tr.id)
    rest = np.array([i for i in tr.id if i not in set(first)])
    ids = first + [str(x) for x in np.random.RandomState(SEED).permutation(rest)]
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(SIDD / 'glm53__tokenizer.json'))
    text = tr.set_index('id').text
    n_tok = np.array([min(512, len(e.ids)) for e in tk.encode_batch([str(t) if isinstance(t, str) else '' for t in text.loc[ids]], add_special_tokens=False)])
    sd = pd.read_parquet(SIDD / 'pb_train_int4_d9.parquet').set_index('id')
    assert (sd.loc[ids, 'flash:n_tok'].to_numpy() == n_tok).all(), 'token counts differ from the siddhant table'
    n = int(np.count_nonzero(np.cumsum(n_tok + 1) <= LIMIT))
    return ids, n, int(np.cumsum(n_tok + 1)[n - 1])


def main():
    ids, n, posn = order()
    reader = (HERE / 'flash_reader.py').read_bytes(); rsha = hashlib.sha256(reader).hexdigest()
    src = (HERE / 'nb_h5f.py').read_text()
    src = (src.replace('@@GUARD_S@@', str(GUARD_S)).replace('@@IDS_B64@@', base64.b64encode(json.dumps(ids).encode()).decode())
           .replace('@@N_EXPECT@@', str(n)).replace('@@READER_B64@@', base64.b64encode(reader).decode()).replace('@@READER_SHA@@', rsha))
    assert '@@' not in src
    nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(True)}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'},
                       'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook', 'isGpuEnabled': True}},
          'nbformat': 4, 'nbformat_minor': 4}
    KD.mkdir(exist_ok=True)
    (KD / f'{NAME}.ipynb').write_text(json.dumps(nb, indent=1))
    meta = {'id': f'blkbeansoymilk/{NAME}', 'title': NAME, 'code_file': f'{NAME}.ipynb', 'language': 'python', 'kernel_type': 'notebook',
            'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False, 'keywords': [],
            'dataset_sources': ['siddhantrajhans/name-that-llm-pipeline-code'], 'kernel_sources': [], 'competition_sources': ['name-that-llm'],
            'model_sources': [f'rameshln/ntl-glm53-flash-int4-store/PyTorch/int4-g64-p{i}/1' for i in (1, 2, 3)], 'machine_shape': 'NvidiaTeslaT4'}
    (KD / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    (HERE / 'ids_flash.json').write_text(json.dumps({'ids': ids[:n], 'n': n, 'positions': posn, 'seed': SEED, 'reader_sha': rsha}))
    print(f'{KD.name} written: rows {n} (positions {posn} <= {LIMIT}), reader sha {rsha[:12]}, notebook {len(src)} chars')


if __name__ == '__main__':
    main()
