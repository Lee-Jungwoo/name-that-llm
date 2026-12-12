"""v21-H35 P0 kernel builder: train ids in priority order + nb_h35.py → kernel_p0/{ntl-v21-h35-p0.ipynb, kernel-metadata.json}, ids.json.

    .venv/bin/python analysis_v21/H35_kimi/make_h35.py

Order (design.md 3): candidates = A_w top-3 holds kimi-k3 (547 rows), closest first by |A_kimi − max other| (ll_member_k3 order),
then the true kimi-k3 rows outside the candidates (37 rows, for AUC only). Labels are not sent: the order uses A_w only
for candidates; the 37 extra rows are chosen by label but carry no label in the kernel (ids only).
"""
import base64, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H12_gptclm'))
import judge_h12 as H  # noqa: E402
from judge_h12 import J, LABELS  # noqa: E402

HERE = Path(__file__).resolve().parent
KD = HERE / 'kernel_p0'
SLUG = 'blkbeansoymilk/ntl-v21-h35-p0'
SIDD = ROOT / 'out/v21/H35/ext/sidd_code'
FILES = ('kimi_reader.py', 'kimi_stage.py', 'kimi_prefix.txt')
MODEL_VER = {f'int3-t4-p{i}': 1 for i in range(7)} | {'int3-t4-p7': 2}
GUARD_S, BUDGET_S = 4500, 4200


def order():
    tr, _, y, fold = J.load_base(); A = H.a_w(tr); k = LABELS.index('kimi-k3')
    cand = np.flatnonzero((np.argsort(-A, 1)[:, :3] == k).any(1))
    mg = np.abs(A[cand, k] - np.delete(A[cand], k, 1).max(1))
    cand = cand[np.argsort(mg, kind='stable')]
    extra = np.setdiff1d(np.flatnonzero(y == k), cand)
    ids = [str(tr.id.iloc[i]) for i in np.concatenate([cand, extra])]
    return ids, len(cand), len(extra)


def main():
    ids, nc, ne = order()
    sha = {f: hashlib.sha256((SIDD / f).read_bytes()).hexdigest() for f in FILES}
    src = (HERE / 'nb_h35.py').read_text()
    src = (src.replace('@@GUARD_S@@', str(GUARD_S)).replace('@@BUDGET_S@@', str(BUDGET_S))
           .replace('@@IDS_B64@@', base64.b64encode(json.dumps(ids).encode()).decode()).replace('@@SHA_JSON@@', json.dumps(sha)))
    assert '@@' not in src
    nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(True)}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'},
                       'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook', 'isGpuEnabled': True}},
          'nbformat': 4, 'nbformat_minor': 4}
    KD.mkdir(exist_ok=True)
    (KD / 'ntl-v21-h35-p0.ipynb').write_text(json.dumps(nb, indent=1))
    meta = {'id': SLUG, 'title': 'ntl-v21-h35-p0', 'code_file': 'ntl-v21-h35-p0.ipynb', 'language': 'python', 'kernel_type': 'notebook',
            'is_private': True, 'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False, 'keywords': [],
            'dataset_sources': ['siddhantrajhans/name-that-llm-pipeline-code'], 'kernel_sources': [], 'competition_sources': ['name-that-llm'],
            'model_sources': [f'andy2709/kimi-k3-int3-t4/PyTorch/{k}/{v}' for k, v in MODEL_VER.items()], 'machine_shape': 'NvidiaTeslaT4'}
    (KD / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    (HERE / 'ids.json').write_text(json.dumps({'ids': ids, 'n_cand': nc, 'n_extra': ne}))
    print(f'kernel_p0 written: {len(ids)} ids ({nc} candidates + {ne} true kimi outside), inputs {1 + 1 + len(MODEL_VER)}, sha {[(k, v[:12]) for k, v in sha.items()]}')


if __name__ == '__main__':
    main()
