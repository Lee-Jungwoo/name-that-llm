"""v20-H3: 바꿔 끼운 A 커널 AN8 빌드만(push 없음).

    .venv/bin/python analysis_v20/H3_prep/make_an8.py

Av20c(`analysis_v19/H3_pool20/kernel_Av20c/`, ntl-v19-h3-av20c v1, LB 0.729) 사본에서 셀 8 `NATIVE` 경로 문자열 하나와
kernel-metadata `dataset_sources` 한 줄(우리 `blkbeansoymilk/ntl-native-q8-v20h2`)만 바꾼다. slug·title·code_file은 새 이름.
공개 lightningv08 assets는 GSQ·prefit·qwen 묶음 때문에 그대로 둔다(우리 폴더 이름이 달라 NATIVE glob은 우리 것만 잡음).
"""
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / 'analysis_v19/H3_pool20/kernel_Av20c'
OLD_SLUG, NEW_SLUG = 'ntl-v19-h3-av20c', 'ntl-v20-h3-an8'
OLD_DIR, NEW_DIR = 'ntl-native-q8-multidepth-fivefold-0679', 'ntl-native-q8-v20h2'
NEW_DS = 'blkbeansoymilk/ntl-native-q8-v20h2'
OLD_LINE = f"NATIVE = os.path.dirname(first('/kaggle/input/**/{OLD_DIR}/manifest.json'))"


def main():
    raw = (SRC / f'{OLD_SLUG}.ipynb').read_text()
    nb = json.loads(raw)
    src8 = ''.join(nb['cells'][8]['source'])
    assert src8.count(OLD_LINE) == 1 and raw.count(OLD_DIR) == 1, 'cell 8 NATIVE line not unique'
    # 바이트 수준 바꿈: ipynb 원문에서 그 문자열 한 곳만
    new_raw = raw.replace(f'**/{OLD_DIR}/manifest.json', f'**/{NEW_DIR}/manifest.json', 1)
    nb2 = json.loads(new_raw)
    changed = [i for i, (a, b) in enumerate(zip(nb['cells'], nb2['cells'])) if a != b]
    assert changed == [8] and len(nb['cells']) == len(nb2['cells']) == 38, changed
    meta = json.loads((SRC / 'kernel-metadata.json').read_text())
    meta2 = dict(meta, id=f'blkbeansoymilk/{NEW_SLUG}', title=NEW_SLUG, code_file=f'{NEW_SLUG}.ipynb',
                 dataset_sources=meta['dataset_sources'] + [NEW_DS])
    assert 'docker_image' not in meta2 and meta2['is_private'] is True
    n_in = len(meta2['dataset_sources']) + len(meta2['kernel_sources']) + len(meta2['model_sources'])
    assert n_in <= 50, n_in
    out = HERE / 'kernel_AN8'
    out.mkdir(exist_ok=True)
    (out / f'{NEW_SLUG}.ipynb').write_text(new_raw)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta2, indent=2) + '\n')
    d_nb = list(difflib.unified_diff(raw.splitlines(), new_raw.splitlines(), f'Av20c/{OLD_SLUG}.ipynb', f'AN8/{NEW_SLUG}.ipynb', lineterm='', n=0))
    m_old = (SRC / 'kernel-metadata.json').read_text().splitlines()
    m_new = (out / 'kernel-metadata.json').read_text().splitlines()
    d_meta = list(difflib.unified_diff(m_old, m_new, 'Av20c/kernel-metadata.json', 'AN8/kernel-metadata.json', lineterm='', n=0))
    rec = dict(slug=meta2['id'], base=str(SRC.relative_to(ROOT)), base_ipynb_sha256=hashlib.sha256(raw.encode()).hexdigest(),
               ipynb_sha256=hashlib.sha256(new_raw.encode()).hexdigest(), ipynb_bytes=(len(raw.encode()), len(new_raw.encode())),
               changed_cells=changed, inputs=n_in, new_dataset=NEW_DS, native_dir=NEW_DIR)
    (out / 'make_record.json').write_text(json.dumps(rec, indent=1) + '\n')
    rb, nb_ = raw.encode(), new_raw.encode()
    pos = rb.index(f'**/{OLD_DIR}/'.encode()) + 3
    o, n = OLD_DIR.encode(), NEW_DIR.encode()
    ident = rb[:pos] == nb_[:pos] and rb[pos:pos + len(o)] == o and nb_[pos:pos + len(n)] == n and rb[pos + len(o):] == nb_[pos + len(n):]
    assert ident
    byte_line = (f'bytes: ipynb {len(rb)} -> {len(nb_)} ({len(nb_) - len(rb):+d}); one replacement at byte offset {pos}: '
                 f'{rb[pos - 20:pos + len(o) + 14]!r} -> {nb_[pos - 20:pos + len(n) + 14]!r}; '
                 f'other {pos} + {len(rb) - pos - len(o)} bytes identical: {ident}')
    rec['byte_diff'] = byte_line
    (out / 'make_record.json').write_text(json.dumps(rec, indent=1) + '\n')
    (HERE / 'logs' / 'an8_diff.txt').write_text('\n'.join([byte_line, ''] + d_meta + ['', '(ipynb unified diff, one JSON line = cell 8 source)'] + d_nb) + '\n')
    print(json.dumps(rec, indent=1))
    print('\n'.join(d_nb + d_meta))


if __name__ == '__main__':
    main()
