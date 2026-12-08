"""v18-H7 (가): 공개 노트북 코드 셀을 lightningv08 V22(공개 0.730, A 원본)와 비교합니다.

읽기만 합니다(노트북 코드, `kaggle kernels pull -m`로 받은 것). 출력: 노트북마다
- 첫 마크다운 셀 앞부분(주장 점수·바꾼 것 설명)
- 입력 slug 차이(kernel-metadata.json)
- V22에 없는 코드 셀 / 바뀐 셀의 줄 단위 차이(짧은 것만 원문, 긴 것은 줄 수)
쓰는 법: .venv/bin/python -I analysis_v18/H7_beyond73/nb_diff.py <노트북 폴더> [...] > 로그
"""
import difflib
import glob
import hashlib
import json
import os
import re
import sys

BASE = 'out/v18/H6/pull/v_lightningv08_0-730-qwen3-8-27b-pb115-54-feature-glm-vote_22'
PAYLOAD = re.compile(r'"[A-Za-z0-9+/=]{2000,}"')   # base64 묶음(V1_PAYLOAD 등)은 해시로만 비교


def cells(folder):
    nb = json.load(open(glob.glob(os.path.join(folder, '*.ipynb'))[0]))
    meta = json.load(open(os.path.join(folder, 'kernel-metadata.json')))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    md = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']
    return code, md, meta


def norm(src):
    return PAYLOAD.sub(lambda m: '"<b64 %s>"' % hashlib.sha256(m.group(0).encode()).hexdigest()[:12], src)


def head_key(src):
    first = src.strip().split('\n', 1)[0]
    return first[:80]


def sources(meta):
    return set(meta.get('dataset_sources', [])) | set(meta.get('kernel_sources', [])) | set(meta.get('model_sources', []))


def main():
    bcode, _, bmeta = cells(BASE)
    bnorm = [norm(c) for c in bcode]
    bset = {hashlib.sha256(c.encode()).hexdigest(): i for i, c in enumerate(bnorm)}
    bkeys = {head_key(c): i for i, c in enumerate(bnorm)}
    for folder in sys.argv[1:]:
        code, md, meta = cells(folder)
        print('=' * 100)
        print('##', meta.get('id'), '| title:', meta.get('title'), '| code cells', len(code), '(V22', len(bcode), ')')
        if md:
            print('  md0:', re.sub(r'\s+', ' ', md[0])[:900])
        s, b = sources(meta), sources(bmeta)
        print('  inputs +', sorted(s - b), ' -', sorted(b - s))
        same = 0
        for i, c in enumerate(code):
            n = norm(c)
            h = hashlib.sha256(n.encode()).hexdigest()
            if h in bset:
                same += 1
                continue
            j = bkeys.get(head_key(n))
            if j is None:
                # 가장 비슷한 V22 셀
                ratios = [(difflib.SequenceMatcher(None, n[:3000], bn[:3000]).quick_ratio(), k) for k, bn in enumerate(bnorm)]
                r, j = max(ratios)
                if r < 0.6:
                    print(f'  [new cell {i}] {len(n)} chars: ' + re.sub(r'\s+', ' ', n)[:700])
                    continue
            d = [x for x in difflib.unified_diff(bnorm[j].split('\n'), n.split('\n'), lineterm='', n=0) if x[:1] in '+-' and x[:3] not in ('+++', '---')]
            print(f'  [cell {i} ~ V22 cell {j}] {len(d)} changed lines')
            for x in d[:40]:
                print('     ', x[:220])
            if len(d) > 40:
                print('      ...')
        print(f'  same as V22: {same}/{len(code)} code cells')


if __name__ == '__main__':
    main()
