"""v21-H56 R76: rameshln/ntl-glm53-flash-int4-store(3 instance) 작은 파일 + safetensors 머리만 받기(본문 0바이트).

    .venv/bin/python -I analysis_v21/H56_kimint4/r76_flash_fetch.py out/v21/H56/ext/flash_meta
"""
import json, os, struct, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.models.types.model_api_service import ApiDownloadModelInstanceVersionRequest, ApiListModelInstanceVersionFilesRequest
from kagglesdk.models.types.model_enums import ModelFramework

OWNER, MODEL = 'rameshln', 'ntl-glm53-flash-int4-store'
INST = [f'int4-g64-p{i}' for i in (1, 2, 3)]
SMALL = 1 << 20
HDR_PICK = {'top.safetensors', 'layer_000.safetensors', 'layer_003.safetensors', 'layer_044.safetensors'}


def main(out):
    api = KaggleApi(); api.authenticate(); got = 0
    with api.build_kaggle_client() as kc:
        for inst in INST:
            d = os.path.join(out, inst); os.makedirs(os.path.join(d, 'headers'), exist_ok=True)
            files, tok = [], None
            while True:
                rq = ApiListModelInstanceVersionFilesRequest(); rq.owner_slug, rq.model_slug, rq.instance_slug, rq.version_number = OWNER, MODEL, inst, 1
                rq.framework = ModelFramework.MODEL_FRAMEWORK_PY_TORCH; rq.page_size = 200
                if tok: rq.page_token = tok
                r = kc.models.model_api_client.list_model_instance_version_files(rq)
                files += [(f.name, int(f.size)) for f in r.files]; tok = r.next_page_token
                if not tok: break
            json.dump(files, open(os.path.join(d, 'files.json'), 'w'), indent=0)
            for name, size in files:
                is_st = name.endswith('.safetensors')
                if is_st and name not in HDR_PICK: continue
                if not is_st and size > SMALL: continue
                dst = os.path.join(d, 'headers', name + '.json') if is_st else os.path.join(d, name)
                if os.path.exists(dst): continue
                rq = ApiDownloadModelInstanceVersionRequest(); rq.owner_slug, rq.model_slug, rq.instance_slug, rq.version_number = OWNER, MODEL, inst, 1
                rq.framework = ModelFramework.MODEL_FRAMEWORK_PY_TORCH; rq.path = name
                resp = kc.models.model_api_client.download_model_instance_version(rq); time.sleep(1.0)
                try:
                    if is_st:
                        n = struct.unpack('<Q', resp.raw.read(8))[0]; assert n < (64 << 20)
                        h = b''
                        while len(h) < n:
                            c = resp.raw.read(n - len(h))
                            if not c: break
                            h += c
                        open(dst, 'wb').write(h); got += 8 + n
                    else:
                        data = resp.content; open(dst, 'wb').write(data); got += len(data)
                finally:
                    resp.close()
            print(f'{inst}: {len(files)} files, cumulative {got/1e6:.2f} MB', flush=True)
    print(f'R76_FETCH_DONE {got} bytes')


if __name__ == '__main__':
    main(sys.argv[1])
