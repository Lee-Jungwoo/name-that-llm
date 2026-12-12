"""v21-H46 Anthropic API 얇은 래퍼. 키는 런타임에 .env에서 ANTHROPIC_API_KEY 한 값만 읽음(출력 · 로그 · 저장 안 함)."""
import json, time, urllib.request, urllib.error
ENV = '/home/ubuntu/develop/jungwoo/cau/26_2/capstone/promptguard-data/.env'
_K = None


def _key():
    global _K
    if _K is None:
        for ln in open(ENV, encoding='utf-8'):
            if ln.startswith('ANTHROPIC_API_KEY='):
                _K = ln.split('=', 1)[1].strip().strip('"').strip("'"); break
    return _K


def call(method, path, body=None, timeout=300):
    req = urllib.request.Request('https://api.anthropic.com' + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={'x-api-key': _key(), 'anthropic-version': '2023-06-01', 'content-type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read())
        except Exception: return e.code, {'error': {'type': 'http', 'message': str(e)}}


def models():
    out, after = [], None
    while True:
        st, js = call('GET', '/v1/models?limit=100' + (f'&after_id={after}' if after else ''))
        if st != 200: return st, js
        out += js['data']
        if not js.get('has_more'): return 200, out
        after = js['last_id']
