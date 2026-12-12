"""v20-H20 학습 행 고르기(design.md 1(c), 결과 전 고정 규칙).

    .venv/bin/python analysis_v20/H20_sibclm/rows_gem.py [--classes gemini] [--per 4000] [--dev 100] [--out out/v20/H20/ds]

pool 판 20 + adisak(H18 행, reroute 뺀 것) → 규칙대로 거름 → 묶음 8%를 dev로 먼저 뗌(클래스당 dev행) →
출처(pool source_dataset · adisak)마다 후보 클래스 C_s = 그 출처 행이 max(30, 0.2 × 가장 많은 클래스) 이상인 클래스(2종 이상),
클래스당 수 = min(행, 2 × C_s 최소) (출처 안 비율 2:1 상한) → 클래스마다 전체 합이 per(4,000)를 넘으면 그 클래스 수를 모든 출처에서
같은 비율로 줄임. 출처 안 행은 패널 크기 큰 순(같으면 RandomState(0)).
학습 CE는 행의 cands(= C_s) 안에서만 계산합니다(출처 단서 막기, sanpier 완전 패널의 대응). 대회 train 글은 넣지 않습니다.
출력: <out>/rows_gem.parquet (text, model, split, src, group, panel_k, cands), <out>/rows_gem.json (수 · sha256)
"""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
FAM = {'gemini': ['gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'],
       'claude': ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5']}
POOL = ROOT / 'data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet'
ADISAK = ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet'
TRAIN = ROOT / 'data/name-that-llm/train.csv'
COS = 0.3
MIN_PER_SRC = 30
MINOR, RATIO = 0.2, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--classes', default='gemini'); ap.add_argument('--per', type=int, default=4000); ap.add_argument('--dev', type=int, default=100)
    ap.add_argument('--out', default=str(ROOT / 'out/v20/H20/ds'))
    a = ap.parse_args()
    G = FAM[a.classes]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rep = {'classes': G, 'per_class_cap': a.per, 'dev': a.dev}

    p = pd.read_parquet(POOL); assert len(p) == 245586, len(p)
    p = p[p.model.isin(G)].copy(); rep['pool_all'] = p.model.value_counts().reindex(G).tolist()
    kb = p.flag_kb_proxy_after_ruling.fillna(False).astype(bool); near = (p.max_sim_train_prompt >= COS) | (p.max_cos_train >= COS)
    rep['pool_kb_after_ruling'], rep['pool_near'] = int(kb.sum()), int((near & ~kb).sum())
    p = p[~kb & ~near]
    p = pd.DataFrame({'text': p.text.astype(str), 'model': p.model, 'src': 'pool:' + p.source_dataset.astype(str),
                      'group': 'pool:' + p.source_dataset.astype(str) + '|' + p.prompt_group.astype(str)})

    d = pd.read_parquet(ADISAK); d = d[d.model.isin(G)].copy(); rep['adisak_all'] = d.model.value_counts().reindex(G).tolist()
    tr = pd.read_csv(TRAIN)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(pd.concat([tr.text, d.text]).astype(str))
    Xt, Xd = vec.transform(tr.text.astype(str)), vec.transform(d.text.astype(str))
    mx = np.zeros(len(d))
    for s in range(0, len(d), 2000):
        mx[s:s + 2000] = (Xd[s:s + 2000] @ Xt.T).max(1).toarray().ravel()
    rep['adisak_near_train_text'] = int((mx >= COS).sum())
    d = d[mx < COS]
    d = pd.DataFrame({'text': d.text.astype(str), 'model': d.model, 'src': 'adisak', 'group': 'adisak|' + d.prompt_group.astype(str)})

    r = pd.concat([p, d], ignore_index=True)
    r = r[r.text.str.strip().str.len() > 0].drop_duplicates('text').reset_index(drop=True)
    r['panel_k'] = r.groupby('group').model.transform('nunique')
    rs = np.random.RandomState(0)
    # dev: 묶음 8%를 먼저 뗌(학습과 겹치지 않음), 그 안에서 클래스당 dev행
    gs = np.array(sorted(r.group.unique())); dev_g = set(gs[rs.rand(len(gs)) < 0.08])
    dv = r[r.group.isin(dev_g)].sample(frac=1.0, random_state=1)
    dv = dv.groupby('model', group_keys=False).head(a.dev).assign(split='dev', cands='|'.join(G))
    r = r[~r.group.isin(dev_g)].copy()
    # 출처마다 후보 클래스 C_s(그 출처에 30행 이상, 2종 이상, q·|C| 최대)와 클래스당 같은 수 q_s → 그 출처 행의 CE는 C_s 안에서만
    r['u'] = rs.rand(len(r))
    plan = {}
    for src, s in r.groupby('src'):
        av = s.model.value_counts()
        C = [c for c in G if av.get(c, 0) >= max(MIN_PER_SRC, MINOR * av.max())]
        if len(C) >= 2:
            m = min(av[c] for c in C)
            plan[src] = [C, {c: int(min(av[c], RATIO * m)) for c in C}]
    tot_c = {c: sum(q.get(c, 0) for _, q in plan.values()) for c in G}
    sc = {c: min(1.0, a.per / tot_c[c]) if tot_c[c] else 0.0 for c in G}
    picked = []
    for src, (C, q) in sorted(plan.items()):
        s = r[(r.src == src) & r.model.isin(C)].sort_values(['panel_k', 'u'], ascending=[False, True])
        take = {c: int(np.floor(q[c] * sc[c])) for c in C}
        if sum(v > 0 for v in take.values()) < 2:
            continue
        Cs = [c for c in C if take[c] > 0]
        picked.append(pd.concat([s[s.model == c].head(take[c]) for c in Cs]).assign(split='train', cands='|'.join(Cs)))
        plan[src].append(take)
    o = pd.concat(picked + [dv], ignore_index=True)[['text', 'model', 'split', 'src', 'group', 'panel_k', 'cands']]
    assert not set(o[o.split == 'dev'].group) & set(o[o.split == 'train'].group)
    assert all(m in c.split('|') for m, c in zip(o.model, o.cands))
    t = o[o.split == 'train']
    rep['avail_after_filters'] = r.model.value_counts().reindex(G).tolist()
    rep['plan_src_classes_q_taken'] = {k: v for k, v in plan.items()}
    rep['class_scale'] = sc
    rep['train'] = t.model.value_counts().reindex(G).fillna(0).astype(int).tolist()
    rep['dev'] = o[o.split == 'dev'].model.value_counts().reindex(G).tolist()
    rep['train_cands'] = t.cands.value_counts().to_dict()
    rep['train_adisak_share'] = t.groupby('model').src.apply(lambda x: round(float((x == 'adisak').mean()), 3)).to_dict()
    # 쌍별 감독 행: 두 클래스가 같은 후보 집합에 든 학습 행 수
    rep['pair_rows'] = {f'{G[i]}~{G[j]}': int(t[t.cands.str.contains(G[i], regex=False) & t.cands.str.contains(G[j], regex=False)].model.isin([G[i], G[j]]).sum())
                        for i in range(len(G)) for j in range(i + 1, len(G))}
    o.to_parquet(out / 'rows_gem.parquet', index=False)
    rep['sha256'] = hashlib.sha256((out / 'rows_gem.parquet').read_bytes()).hexdigest()
    rep['rows'] = len(o)
    (out / 'rows_gem.json').write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == '__main__':
    main()
