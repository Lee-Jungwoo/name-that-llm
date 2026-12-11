"""v20-H12 stage 1 풀: Open Pool 판 20(245,586행) 중 flag_kb_proxy·flag_train_prompt_regen 뺌, train·test와 글 키(NFKC·공백·casefold sha256)
겹침 뺌, 빈 글·키 중복 뺌 → 행 전부(클래스 자르기 없음 = 공개 cl6 레시피 POOL_PER_CLASS None). 베이스부터라 nlm_pool_v2·v5 겹침은 남김
(tpul24 77,820행은 이 집합의 부분집합). + fold_B0.csv 복사. 출력 폴더는 비공개 데이터셋 blkbeansoymilk/ntl-v20h12-data로 올림(upload_data.sh).

    .venv/bin/python -I analysis_v20/H12_tpu2/make_pool.py
"""
import argparse, hashlib, shutil, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H2_cellretrain'))
from pool_overlap import key  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pool', default=str(ROOT / 'out/v20/T/pool20/ntl_open_pool.parquet'))
    p.add_argument('--out', default=str(ROOT / 'out/v20/H12/ds'))
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(open(a.pool, 'rb').read()).hexdigest(); print('pool sha256', sha)
    assert sha.startswith('135ab360'), 'not Open Pool v20'
    p20 = pd.read_parquet(a.pool, columns=['text', 'model', 'prompt_group', 'source_dataset', 'max_sim_train_prompt',
                                           'flag_kb_proxy', 'flag_train_prompt_regen'])
    assert len(p20) == 245586
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
    k_tr = set(tr.text.map(key)); k_te = set(te.text.map(key))
    p20['key'] = p20.text.map(key)
    fl = p20.flag_kb_proxy.astype(bool) | p20.flag_train_prompt_regen.astype(bool)
    print(f'flag_kb_proxy {int(p20.flag_kb_proxy.astype(bool).sum())} | flag_train_prompt_regen {int(p20.flag_train_prompt_regen.astype(bool).sum())} | '
          f'train/test key overlap {int(p20.key.isin(k_tr | k_te).sum())}')
    cand = p20[~fl & ~p20.key.isin(k_tr | k_te)]
    cand = cand[cand.text.astype(str).str.strip().str.len() > 0].drop_duplicates('key')
    assert not cand.source_dataset.astype(str).str.contains('ystsuji').any()
    assert set(cand.model) == set(tr.model), set(cand.model) ^ set(tr.model)
    pick = cand.sort_values(['model', 'max_sim_train_prompt', 'key'], ascending=[True, False, True]).copy()
    pick['prompt_group'] = pick.prompt_group.fillna('').astype(str).str.strip()
    pick.loc[pick.prompt_group.isin(['', 'nan', 'None']), 'prompt_group'] = 'solo:' + pick.key
    pick = pick[['text', 'model', 'prompt_group', 'source_dataset', 'max_sim_train_prompt', 'key']].reset_index(drop=True)
    assert not pick.key.isin(k_tr | k_te).any() and not pick.text.isin(set(tr.text) | set(te.text)).any()   # 점검: train·test 글 겹침 0
    h11 = ROOT / 'out/v20/H11/ds/pool_h11.parquet'
    if h11.exists():
        k11 = set(pd.read_parquet(h11, columns=['key']).key); print(f'tpul24 pool rows inside: {len(k11 & set(pick.key))} / {len(k11)}')
    pick.to_parquet(out / 'pool_h12.parquet', index=False)
    fb = pd.read_csv(ROOT / 'out/v20/H7/judge/fold_B0.csv')
    assert len(fb) == 2699 and set(fb.id) == set(tr.id) and 'text' not in fb.columns
    shutil.copy(ROOT / 'out/v20/H7/judge/fold_B0.csv', out / 'fold_B0.csv')
    g = pick.prompt_group.value_counts()
    print(f'saved {out}/pool_h12.parquet: {len(pick)} rows | per class:\n{pick.model.value_counts().to_string()}')
    print(f'prompt groups {len(g)} | size>=2: {int((g >= 2).sum())} groups / {int(g[g >= 2].sum())} rows | largest {int(g.max())}')
    print('sources:', pick.source_dataset.value_counts().head(10).to_dict())
    for f in ('pool_h12.parquet', 'fold_B0.csv'):
        print(f, 'sha256', hashlib.sha256(open(out / f, 'rb').read()).hexdigest())


if __name__ == '__main__':
    main()
