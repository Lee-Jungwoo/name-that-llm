"""v20-H17 (a): 받은 후보 데이터셋의 표 파일을 모두 읽어 (글, 대회 라벨) 행을 뽑고, 판 22 · train · test 글 키 겹침을 셉니다.
    nice -n 10 .venv/bin/python -I analysis_v20/H17_datasurvey/scan.py
입력: out/v20/H17/dl/<owner>__<slug>/ (Kaggle), out/v20/H17/hfdl/<owner>__<name>/ (HF). git 밖.
출력: out/v20/H17/rows.parquet (ds, file, key, model, text), out/v20/H17/scan_files.csv (파일마다 열 고른 결과), 로그는 stdout.
라벨 맞추기 규칙(map_label): 소문자 → 앞 공급자 접두사(anthropic/, openai/, google/, z-ai/, zai-org/, moonshotai/, qwen/, x-ai/ 등) 뺌
  → '_' · ' ' → '-' → 'claude-opus-4.6' 류 점 → '-'(claude만) → 끝 날짜(-20xxxxxx) · ':free' 뺌
  → 18개 이름과 정확히 같으면 그 라벨; 'gemini-3.1-pro' → 'gemini-3.1-pro-preview'; 'qwen3.8-max-preview' → 'qwen3.8-max'.
  그 밖(예: 'claude', 'gemini-flash', 'gpt-5.6', 숫자만)은 맞추지 않음(뺌).
"""
import glob, gzip, hashlib, io, json, os, re, sys, unicodedata
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LAB = sorted(pd.read_csv(ROOT / 'data/name-that-llm/train.csv').model.unique())
LABSET = set(LAB)
PFX = re.compile(r'^(anthropic|openai|google|google-ai|vertex|vertex-ai|z-ai|zai|zai-org|zhipuai|thudm|moonshotai|moonshot|qwen|alibaba|x-ai|openrouter)[/:]')


def key(t):
    return hashlib.sha256(" ".join(unicodedata.normalize("NFKC", str(t)).split()).casefold().encode()).hexdigest()


def map_label(v):
    if v is None or (isinstance(v, float) and v != v):
        return None
    s = str(v).strip().lower()
    s = PFX.sub('', s); s = PFX.sub('', s)
    s = s.replace('_', '-').replace(' ', '-')
    s = re.sub(r':free$|:thinking$', '', s)
    s = re.sub(r'-20\d{6}$|-20\d\d-\d\d-\d\d$', '', s)
    if s.startswith('claude'):
        s = re.sub(r'(\d)\.(\d)', r'\1-\2', s)
    if s in LABSET:
        return s
    if s == 'gemini-3.1-pro':
        return 'gemini-3.1-pro-preview'
    if s == 'qwen3.8-max-preview':
        return 'qwen3.8-max'
    return None


TEXTN = ['text', 'passage', 'response', 'output', 'completion', 'generation', 'content', 'answer', 'body', 'generated_text', 'response_text']
LABN = ['model', 'label', 'llm', 'model_name', 'source_model', 'target_model', 'generator', 'model_id', 'author', 'class', 'target', 'lab_model', 'requested_model', 'canonical_model', 'label_name', 'model_label']


def read_any(p):
    n = p.lower()
    if n.endswith('.parquet'):
        return pd.read_parquet(p)
    if n.endswith('.feather'):
        return pd.read_feather(p)
    if n.endswith('.csv') or n.endswith('.csv.gz'):
        return pd.read_csv(p, low_memory=False, on_bad_lines='skip')
    if n.endswith('.tsv'):
        return pd.read_csv(p, sep='\t', low_memory=False, on_bad_lines='skip')
    if n.endswith('.jsonl') or n.endswith('.jsonl.gz'):
        op = gzip.open if n.endswith('.gz') else open
        rows = []
        with op(p, 'rt') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
        return pd.json_normalize(rows, max_level=1) if rows else pd.DataFrame()
    if n.endswith('.json'):
        if os.path.getsize(p) < 2000:
            return pd.DataFrame()
        d = json.load(open(p))
        if isinstance(d, dict):
            for v in d.values():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    d = v; break
        if isinstance(d, list) and d and isinstance(d[0], dict):
            return pd.json_normalize(d, max_level=1)
        return pd.DataFrame()
    return pd.DataFrame()


def pick(df):
    """(text_col, label_col, n_mapped) — 라벨 열은 맞는 행이 가장 많은 열, 글 열은 평균 길이 가장 긴 문자열 열(이름 우선)."""
    obj = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c].dtype)]
    if not obj:
        return None, None, 0
    best_l, best_n = None, 0
    for c in obj:
        sample = df[c].head(5000)
        if sample.map(lambda x: isinstance(x, str) and len(x) < 80).mean() < 0.9:
            continue
        m = sample.map(map_label).notna().sum()
        if m > best_n:
            best_l, best_n = c, m
    if best_l is None:
        return None, None, 0
    lens = {}
    for c in obj:
        if c == best_l:
            continue
        s = df[c].head(3000)
        if s.map(lambda x: isinstance(x, str)).mean() < 0.5:
            continue
        lens[c] = s.map(lambda x: len(x) if isinstance(x, str) else 0).mean()
    if not lens:
        return None, best_l, 0
    named = [c for c in lens if str(c).lower().split('.')[-1] in TEXTN and lens[c] > 150]
    tc = max(named, key=lambda c: lens[c]) if named else max(lens, key=lens.get)
    if lens[tc] < 150:
        return None, best_l, 0
    return tc, best_l, int(df[best_l].map(map_label).notna().sum())


def main():
    files = []
    for base, kind in [(ROOT / 'out/v20/H17/dl', 'kaggle'), (ROOT / 'out/v20/H17/hfdl', 'hf')]:
        for p in sorted(glob.glob(str(base / '**/*'), recursive=True)):
            if os.path.isfile(p) and re.search(r'\.(csv|parquet|jsonl|json|tsv|feather)(\.gz)?$', p, re.I) and os.path.getsize(p) > 2000:
                rel = os.path.relpath(p, base); ds = rel.split('/')[0].replace('__', '/', 1)
                files.append((kind, ds, rel.split('/', 1)[1], p))
    print('files', len(files), flush=True)
    out, info = [], []
    for kind, ds, fn, p in files:
        try:
            df = read_any(p)
        except Exception as e:
            info.append((kind, ds, fn, -1, None, None, 0, 'ERR ' + str(e)[:60])); continue
        if df is None or len(df) == 0:
            info.append((kind, ds, fn, 0, None, None, 0, 'empty')); continue
        df.columns = [str(c) for c in df.columns]
        tc, lc, nm = pick(df)
        info.append((kind, ds, fn, len(df), tc, lc, nm, ''))
        if tc and nm:
            sub = pd.DataFrame({'text': df[tc], 'model': df[lc].map(map_label)})
            sub = sub[sub.model.notna() & sub.text.map(lambda x: isinstance(x, str) and len(x.strip()) > 0)]
            sub['key'] = sub.text.map(key); sub['ds'] = ds; sub['file'] = fn; sub['kind'] = kind
            out.append(sub[['ds', 'file', 'kind', 'key', 'model', 'text']])
        del df
    I = pd.DataFrame(info, columns=['kind', 'ds', 'file', 'rows', 'text_col', 'label_col', 'n_mapped', 'note'])
    I.to_csv(ROOT / 'out/v20/H17/scan_files.csv', index=False)
    R = pd.concat(out, ignore_index=True)
    R.to_parquet(ROOT / 'out/v20/H17/rows.parquet')
    print('files with mapped rows', int((I.n_mapped > 0).sum()), '| mapped rows', len(R), '| unique keys', R.key.nunique())
    print('### scan 끝')


if __name__ == '__main__':
    main()
