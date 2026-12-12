"""v21-H47: Kaggle Model Proxy 도우미. 키는 out/v21/H47/.env.kbench에서 런타임에만 읽고 출력 · 저장하지 않는다."""
import json, os, sys, urllib.request, urllib.error

ENV = os.environ.get('KB_ENV', 'out/v21/H47/.env.kbench')


def load_env(path=ENV):
    d = {}
    for ln in open(path):
        ln = ln.strip()
        if ln and not ln.startswith('#') and '=' in ln:
            k, v = ln.split('=', 1)
            d[k] = v.strip().strip('"').strip("'")
    return d


def _req(method, path, body=None, timeout=300):
    e = load_env()
    url = e['MODEL_PROXY_URL'].rstrip('/') + '/openapi' + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method, headers={
        'Authorization': 'Bearer ' + e['MODEL_PROXY_API_KEY'], 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f:
            return f.status, json.loads(f.read().decode())
    except urllib.error.HTTPError as err:
        txt = err.read().decode(errors='replace')[:2000]
        return err.code, {'error_text': txt}


def models():
    return _req('GET', '/models')


def chat(model, messages, **kw):
    body = dict(model=model, messages=messages, **kw)
    return _req('POST', '/chat/completions', body)


if __name__ == '__main__':
    st, js = models()
    print('status', st)
    print(json.dumps(js, indent=1)[:20000])
