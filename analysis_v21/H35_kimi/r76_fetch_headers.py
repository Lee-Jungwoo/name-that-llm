"""v21-H35 R76: Kimi-K3 INT3 저장소(andy2709/kimi-k3-int3-t4, 8 instance)의 머리만 서버로 받기.

- 작은 파일(< 2 MB, safetensors 아님): 통째로 받음(config.json, model.safetensors.index.json, manifest.json, tiktoken.model 등).
- *.safetensors: 스트림으로 앞 8바이트(머리 길이 n) + n바이트(JSON 머리)만 읽고 연결을 끊음 → 가중치 본문은 받지 않음.
출력: out/v21/H35/ext/kimi_meta/<instance>/{<작은 파일>, headers/<shard>.json}, 받은 바이트 합계를 끝에 출력.

    .venv/bin/python -I analysis_v21/H35_kimi/r76_fetch_headers.py out/v21/H35/ext/kimi_meta
"""
import json, os, struct, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.models.types.model_api_service import ApiDownloadModelInstanceVersionRequest, ApiListModelInstanceVersionFilesRequest
from kagglesdk.models.types.model_enums import ModelFramework

OWNER, MODEL = 'andy2709', 'kimi-k3-int3-t4'
INST = [f'int3-t4-p{i}' for i in range(8)]
VER = {f'int3-t4-p{i}': 1 for i in range(7)} | {'int3-t4-p7': 2}   # kaggle models get (12-13 05:3x): p7 is version 2
SMALL = 4 << 20   # tiktoken.model 2.8 MB


def main(out):
    api = KaggleApi(); api.authenticate(); got = 0; t0 = time.time()
    meta = json.load(open(os.path.join(os.path.dirname(out.rstrip('/')), 'model-metadata.json'))) if os.path.exists(os.path.join(os.path.dirname(out.rstrip('/')), 'model-metadata.json')) else None
    with api.build_kaggle_client() as kc:
        for inst in INST:
            d = os.path.join(out, inst); os.makedirs(os.path.join(d, 'headers'), exist_ok=True)
            files, tok = [], None
            while True:
                rq = ApiListModelInstanceVersionFilesRequest(); rq.owner_slug, rq.model_slug, rq.instance_slug, rq.version_number = OWNER, MODEL, inst, VER[inst]
                rq.framework = ModelFramework.MODEL_FRAMEWORK_PY_TORCH; rq.page_size = 200
                if tok: rq.page_token = tok
                r = kc.models.model_api_client.list_model_instance_version_files(rq)
                files += [(f.name, int(f.size)) for f in r.files]; tok = r.next_page_token
                if not tok: break
            json.dump(files, open(os.path.join(d, 'files.json'), 'w'), indent=0)
            for name, size in files:
                is_st = name.endswith('.safetensors')
                if not is_st and size > SMALL:
                    continue
                dst = os.path.join(d, 'headers', name + '.json') if is_st else os.path.join(d, name)
                if os.path.exists(dst): continue
                rq = ApiDownloadModelInstanceVersionRequest(); rq.owner_slug, rq.model_slug, rq.instance_slug, rq.version_number = OWNER, MODEL, inst, VER[inst]
                rq.framework = ModelFramework.MODEL_FRAMEWORK_PY_TORCH; rq.path = name
                for k in range(8):
                    try:
                        resp = kc.models.model_api_client.download_model_instance_version(rq); break
                    except Exception as e:
                        if '429' not in str(e) or k == 7: raise
                        time.sleep(30 * (k + 1))
                time.sleep(1.0)
                try:
                    if is_st:
                        b8 = resp.raw.read(8); n = struct.unpack('<Q', b8)[0]
                        assert n < (64 << 20), (name, n)
                        h = b''
                        while len(h) < n:
                            c = resp.raw.read(n - len(h))
                            if not c: break
                            h += c
                        assert len(h) == n, (name, len(h), n)
                        open(dst, 'wb').write(h); got += 8 + n
                    else:
                        data = resp.content; open(dst, 'wb').write(data); got += len(data)
                finally:
                    resp.close()
            print(f'{inst}: {len(files)} files, cumulative {got/1e6:.1f} MB, {time.time()-t0:.0f} s', flush=True)
    print(f'R76_FETCH_DONE {got} bytes')


if __name__ == '__main__':
    main(sys.argv[1])
