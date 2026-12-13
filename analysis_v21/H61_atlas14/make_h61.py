"""v21-H61 P0 kernel builder: nb_h61.py + ids_h61.json + sha pins → kernel_p0/ (ipynb, kernel-metadata.json).
    .venv/bin/python -I analysis_v21/H61_atlas14/make_h61.py
Inputs (all public, Apache-2.0 / Qwen Apache-2.0): siddhantrajhans/name-that-llm-pipeline-code (atlas_member2.py, atl_ref16_14g.npz),
siddhantrajhans/name-that-llm-pipeline-weights (atl14_stage1.safetensors), model qwen-lm/qwen-3/Transformers/14b-base/1, competition train.csv."""
import base64, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIDD = ROOT / 'out/v21/H35/ext/sidd_code'
STATE = ROOT / 'out/v21/H61/dl/atl14_stage1.safetensors'
KD = HERE / 'kernel_p0'
NAME = 'ntl-v21-h61-atlas14g'
GUARD_S = 3300   # 55 min: notebook kills the scorer; the scorer's own --budget = GUARD_S − elapsed − 240


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    pins = {'atlas_member2.py': sha(SIDD / 'atlas_member2.py'), 'atl14_stage1.safetensors': sha(STATE), 'atl_ref16_14g.npz': sha(SIDD / 'atl_ref16_14g.npz')}
    ids = json.loads((HERE / 'ids_h61.json').read_text()); ids = dict(ref=ids['ref'], gem=ids['gem'])
    src = (HERE / 'nb_h61.py').read_text()
    src = (src.replace('@@GUARD_S@@', str(GUARD_S)).replace('@@SHA_JSON@@', json.dumps(pins))
           .replace('@@IDS_B64@@', base64.b64encode(json.dumps(ids).encode()).decode()))
    assert '@@' not in src
    compile(src, NAME, 'exec')
    nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(True)}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'},
                       'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook', 'isGpuEnabled': True}},
          'nbformat': 4, 'nbformat_minor': 4}
    KD.mkdir(exist_ok=True)
    body = json.dumps(nb, indent=1)
    (KD / f'{NAME}.ipynb').write_text(body)
    meta = {'id': f'blkbeansoymilk/{NAME}', 'title': NAME, 'code_file': f'{NAME}.ipynb', 'language': 'python', 'kernel_type': 'notebook',
            'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False, 'keywords': [],
            'dataset_sources': ['siddhantrajhans/name-that-llm-pipeline-code', 'siddhantrajhans/name-that-llm-pipeline-weights'],
            'kernel_sources': [], 'competition_sources': ['name-that-llm'],
            'model_sources': ['qwen-lm/qwen-3/Transformers/14b-base/1'], 'machine_shape': 'NvidiaTeslaT4'}
    (KD / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(dict(kernel=NAME, ipynb_sha=hashlib.sha256(body.encode()).hexdigest()[:16], n_ref=len(ids['ref']), n_gem=len(ids['gem']),
                          pins={k: v[:16] for k, v in pins.items()}, guard_s=GUARD_S)))


if __name__ == '__main__':
    main()
