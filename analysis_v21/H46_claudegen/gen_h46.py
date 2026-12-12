"""v21-H46: Anthropic Message Batches API로 Claude 5종 예시 글 만들기(공개 프롬프트만, 키는 api.py가 런타임에 읽음).

    .venv/bin/python -I analysis_v21/H46_claudegen/gen_h46.py prompts            # 공개 프롬프트 표 → out/v21/H46/prompts.parquet
    .venv/bin/python -I analysis_v21/H46_claudegen/gen_h46.py sanity             # 실시간 1건/라벨(설정 400 검사)
    .venv/bin/python -I analysis_v21/H46_claudegen/gen_h46.py submit <tag> <p0> <p1> [label ...]   # 프롬프트 [p0, p1) × 라벨 배치
    .venv/bin/python -I analysis_v21/H46_claudegen/gen_h46.py poll <tag>          # 상태; ended면 결과 → gen_<tag>.parquet
    .venv/bin/python -I analysis_v21/H46_claudegen/gen_h46.py cost                # 모든 배치 토큰 · 비용 합
"""
import json, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import api  # noqa: E402

OUT = ROOT / 'out/v21/H46'; OUT.mkdir(parents=True, exist_ok=True)
BLOG = OUT / 'batches.jsonl'
LABELS = ['claude-fable-5', 'claude-opus-5', 'claude-sonnet-5', 'claude-opus-4-8', 'claude-opus-4-6']
# /v1/models 12-13 07:1x: 다섯 라벨 모두 같은 id가 있음(근사 라벨 없음). 설정 = kaanefekeles README 파일럿에서 고른 값.
SETTINGS = {
    'claude-fable-5': {'output_config': {'effort': 'low'}},
    'claude-opus-4-8': {'thinking': {'type': 'adaptive'}, 'output_config': {'effort': 'low'}},
    'claude-opus-4-6': {},
    'claude-sonnet-5': {},
    'claude-opus-5': {},
}
MAX_TOKENS = 8000
PRICE = {'claude-fable-5': (10, 50), 'claude-opus-5': (5, 25), 'claude-opus-4-8': (5, 25), 'claude-opus-4-6': (5, 25), 'claude-sonnet-5': (2, 10)}  # $/MTok 입력·출력
BATCH_DISC = 0.5
TEMPLATE = '{p}\n\nWrite a single paragraph of about {n} words, with no title or headings.'
STOP_ERR = ('billing', 'credit', 'insufficient', 'quota', 'spend', 'limit')


def log(*a):
    print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


# ---------- 프롬프트 ----------
def build_prompts(seed=46):
    T = pd.read_parquet(ROOT / 'data/open-pool-v13/prompts.parquet', columns=['prompt_canon', 'prompt_text'])
    P = pd.read_parquet(ROOT / 'out/v20/T/pool22/ntl_open_pool.parquet',
                        columns=['prompt_canon', 'source_dataset', 'source_license', 'flag_near_train_prompt', 'flag_train_prompt_regen'])
    P = P[P.prompt_canon.notna()]
    g = P.groupby('prompt_canon').agg(srcs=('source_dataset', lambda s: '|'.join(sorted(set(map(str, s))))),
                                      lics=('source_license', lambda s: '|'.join(sorted(set(map(str, s))))),
                                      near=('flag_near_train_prompt', 'max'), regen=('flag_train_prompt_regen', 'max'))
    m = T.merge(g, left_on='prompt_canon', right_index=True, how='inner')
    n0 = len(m)
    t = m.prompt_text.fillna('').str.strip()
    bad_fmt = t.str.contains(r'\bwords?\b|paragraph|heading|bullet|markdown|\blist', case=False, regex=True)
    person = t.str.contains(r'\b(?:I|me|my|you|your)\b', regex=True)   # kaanef: 1 · 2인칭 요구 프롬프트는 뺌
    nw = t.str.split().str.len()
    keep = ~(m.near.fillna(False).astype(bool) | m.regen.fillna(False).astype(bool) | bad_fmt | person | (nw < 6) | (nw > 60)
             | m.srcs.str.contains('ystsuji|kaanefekeles', case=False))
    m = m[keep.values].copy(); m['prompt_text'] = m.prompt_text.str.strip()
    m = m.drop_duplicates('prompt_text')
    # 공개 train 프롬프트 재구성(pjmathematician, out/v21/H30)과 닮은 것 뺌 — 로컬 계산만
    from sklearn.feature_extraction.text import TfidfVectorizer
    R = pd.read_csv(ROOT / 'out/v21/H30/pub_prompts/train_prompts_reconstructed.csv').inferred_prompt.fillna('').values
    V = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(np.r_[m.prompt_text.values, R])
    S = (V.transform(m.prompt_text.values) @ V.transform(R).T).max(1).toarray().ravel()
    m['max_cos_trainrec'] = S; n1 = len(m); m = m[S < 0.5]
    m = m.sample(frac=1.0, random_state=seed).reset_index(drop=True); m['pidx'] = np.arange(len(m))
    m.to_parquet(OUT / 'prompts.parquet', index=False)
    log(f'prompts: 표 {n0} → 깃발 · 형식 · 인칭 · 길이 · ystsuji/kaanef 출처 · 중복 뺀 뒤 {n1} → train 재구성 cos<0.5 {len(m)}')
    from collections import Counter
    log('출처 상위', Counter(s for L in m.srcs for s in L.split('|')).most_common(12))
    log('라이선스', Counter(s for L in m.lics for s in L.split('|')).most_common(8))


# ---------- 요청 ----------
def make_requests(tag, p0, p1, labels):
    pr = pd.read_parquet(OUT / 'prompts.parquet').iloc[p0:p1]
    import zlib; rs = np.random.RandomState(zlib.crc32(f"{tag}-{p0}-{p1}".encode()))
    reqs, meta = [], []
    for _, r in pr.iterrows():
        for lab in labels:
            n = int(round(np.exp(rs.uniform(np.log(40), np.log(250)))))
            cid = f'{tag}-{int(r.pidx):05d}-{LABELS.index(lab)}'
            msg = TEMPLATE.format(p=r.prompt_text, n=n)
            params = dict(model=lab, max_tokens=MAX_TOKENS, messages=[{'role': 'user', 'content': msg}], **SETTINGS[lab])
            reqs.append({'custom_id': cid, 'params': params})
            meta.append(dict(custom_id=cid, model=lab, pidx=int(r.pidx), prompt_canon=r.prompt_canon, prompt=r.prompt_text,
                             n_target=n, user_message=msg, api_settings=json.dumps(SETTINGS[lab], sort_keys=True),
                             prompt_srcs=r.srcs, prompt_lics=r.lics))
    return reqs, pd.DataFrame(meta)


def is_stop(js):
    s = json.dumps(js).lower(); return any(k in s for k in STOP_ERR)


def sanity():
    pr = pd.read_parquet(OUT / 'prompts.parquet').iloc[:1]
    reqs, meta = make_requests('sanity', 0, 1, LABELS); rows = []
    for q, mt in zip(reqs, meta.to_dict('records')):
        st, js = api.call('POST', '/v1/messages', q['params'])
        if st != 200:
            log('sanity 오류', mt['model'], st, js.get('error', {}).get('type'), js.get('error', {}).get('message', '')[:200])
            if is_stop(js): log('크레딧/한도 오류 → 멈춤'); break
            continue
        u = js['usage']; txt = ''.join(b.get('text', '') for b in js['content'] if b['type'] == 'text')
        rows.append(dict(mt, text=txt, stop_reason=js['stop_reason'], input_tokens=u['input_tokens'], output_tokens=u['output_tokens'], api_model=js['model'], batch=False))
        ci, co = PRICE[mt['model']]
        log(f"sanity {mt['model']}: {st} stop {js['stop_reason']} in {u['input_tokens']} out {u['output_tokens']} words {len(txt.split())}/{mt['n_target']} "
            f"cost ${(u['input_tokens'] * ci + u['output_tokens'] * co) / 1e6:.4f}(실시간)")
    pd.DataFrame(rows).to_parquet(OUT / 'gen_sanity.parquet', index=False)


def submit(tag, p0, p1, labels):
    reqs, meta = make_requests(tag, p0, p1, labels)
    meta.to_parquet(OUT / f'meta_{tag}.parquet', index=False)
    st, js = api.call('POST', '/v1/messages/batches', {'requests': reqs}, timeout=600)
    if st != 200:
        log('배치 만들기 오류', st, js.get('error', {})); sys.exit(2)
    rec = dict(tag=tag, id=js['id'], n=len(reqs), p0=p0, p1=p1, labels=labels, created=js.get('created_at'), status=js['processing_status'])
    with open(BLOG, 'a') as f: f.write(json.dumps(rec) + '\n')
    log('배치 만듦', rec)


def batches():
    return [json.loads(l) for l in open(BLOG)] if BLOG.exists() else []


def clean(t):
    t = t.replace('**', ''); return re.sub(r'\s+', ' ', t).strip()


def poll(tag):
    rec = [b for b in batches() if b['tag'] == tag][-1]
    st, js = api.call('GET', f"/v1/messages/batches/{rec['id']}")
    if st != 200: log('상태 오류', st, js); return 'error'
    log(tag, js['processing_status'], js['request_counts'])
    if js['processing_status'] != 'ended': return js['processing_status']
    import urllib.request
    req = urllib.request.Request(js['results_url'], headers={'x-api-key': api._key(), 'anthropic-version': '2023-06-01'})
    lines = urllib.request.urlopen(req, timeout=600).read().decode().splitlines()
    (OUT / f'raw_{tag}.jsonl').write_text('\n'.join(lines) + '\n')
    meta = pd.read_parquet(OUT / f'meta_{tag}.parquet').set_index('custom_id'); rows = []; errs = {}
    for ln in lines:
        r = json.loads(ln); cid = r['custom_id']; res = r['result']
        if res['type'] != 'succeeded':
            k = res['type'] + ':' + str(res.get('error', {}).get('error', {}).get('type', ''))
            errs[k] = errs.get(k, 0) + 1; continue
        msg = res['message']; u = msg['usage']; txt = ''.join(b.get('text', '') for b in msg['content'] if b['type'] == 'text')
        rows.append(dict(meta.loc[cid].to_dict(), custom_id=cid, raw_text=txt, text=clean(txt), stop_reason=msg['stop_reason'], api_model=msg['model'],
                         input_tokens=u['input_tokens'], output_tokens=u['output_tokens'],
                         cache_read=u.get('cache_read_input_tokens', 0) or 0, cache_write=u.get('cache_creation_input_tokens', 0) or 0, batch=True))
    D = pd.DataFrame(rows)
    D['words'] = D.text.str.split().str.len()
    bad = (D.stop_reason != 'end_turn') | (D.words < 20) | D.raw_text.str.contains(r'\n\s*\n|^#', regex=True) \
        | D.text.str.contains(r"^(?:I can't|I cannot|I'm sorry|I won't)", regex=True) | D.text.str.contains(r'single paragraph of about', case=False)
    D['keep'] = ~bad
    D.to_parquet(OUT / f'gen_{tag}.parquet', index=False)
    c = cost_of(D)
    log(f'{tag}: 성공 {len(D)} · 오류 {errs} · 남김 {int(D.keep.sum())}; 라벨별 남김 {D[D.keep].model.value_counts().to_dict()}')
    log(f'{tag}: 토큰 · 비용(배치 50 %) {json.dumps(c)}')
    if any(any(k in e.lower() for k in STOP_ERR) for e in errs): log('크레딧/한도 오류 → 다음 배치 내지 않음')
    return 'ended'


def cost_of(D):
    out = {}
    for m, g in D.groupby('model'):
        ci, co = PRICE[m]; i, o = int(g.input_tokens.sum()), int(g.output_tokens.sum())
        usd = (i * ci + o * co) / 1e6 * (BATCH_DISC if g.batch.all() else 1.0)
        out[m] = dict(n=len(g), in_tok=i, out_tok=o, out_per=round(o / len(g), 1), usd=round(usd, 4), usd_per=round(usd / len(g), 5))
    out['total_usd'] = round(sum(v['usd'] for v in out.values()), 4)
    return out


def cost():
    tot = 0.0
    for f in sorted(OUT.glob('gen_*.parquet')):
        c = cost_of(pd.read_parquet(f)); tot += c['total_usd']; log(f.name, json.dumps(c))
    log(f'합 ${tot:.2f}')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'prompts': build_prompts()
    elif a[0] == 'sanity': sanity()
    elif a[0] == 'submit': submit(a[1], int(a[2]), int(a[3]), a[4:] or LABELS)
    elif a[0] == 'poll': print(poll(a[1]))
    elif a[0] == 'cost': cost()
