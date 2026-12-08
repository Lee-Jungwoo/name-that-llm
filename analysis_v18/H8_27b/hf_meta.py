"""v18-H8: 공식 Qwen/Qwen3.8-27B의 HF 메타데이터만 읽습니다(가중치는 받지 않음).
config·index·README 머리, 모델 API(라이선스·gated·sha), 18개 safetensors의 머리(header, HTTP range)로 키별 정확한 모양을 얻어
hf_meta/meta.json에 씁니다. Qwen 조직의 3.8·27B·Base 판 목록도 적습니다.
사용: python3 -I hf_meta.py <출력 폴더>"""
import json, struct, sys, urllib.request
from pathlib import Path

REPO, REV = "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "python-urllib"}


def get(url, rng=None):
    h = dict(UA)
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
        return r.read()


api = json.loads(get(f"https://huggingface.co/api/models/{REPO}?blobs=true"))
cfg = json.loads(get(f"https://huggingface.co/{REPO}/resolve/{REV}/config.json"))
idx = json.loads(get(f"https://huggingface.co/{REPO}/resolve/{REV}/model.safetensors.index.json"))
readme = get(f"https://huggingface.co/{REPO}/resolve/{REV}/README.md").decode()
(OUT / "config.json").write_text(json.dumps(cfg, indent=1))
lfs = {s["rfilename"]: (s.get("lfs") or {}).get("sha256") for s in api.get("siblings", [])}
size = {s["rfilename"]: s.get("size") for s in api.get("siblings", [])}
shapes, dtypes, shard_of = {}, {}, {}
for shard in sorted(set(idx["weight_map"].values())):
    u = f"https://huggingface.co/{REPO}/resolve/{REV}/{shard}"
    n = struct.unpack("<Q", get(u, (0, 7)))[0]
    hdr = json.loads(get(u, (8, 8 + n - 1)))
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        shapes[k], dtypes[k], shard_of[k] = v["shape"], v["dtype"], shard
    print(f"{shard}: 키 {sum(1 for k in hdr if k != '__metadata__')}개, 크기 {size.get(shard)}, sha256 {lfs.get(shard)}", flush=True)
assert set(shapes) == set(idx["weight_map"]), "index와 safetensors 머리 키가 다름"
orgs = {}
for q in ("3.8", "27B", "Base"):
    orgs[q] = [m["id"] for m in json.loads(get(f"https://huggingface.co/api/models?author=Qwen&search={q}&limit=200"))]
lines = [l for l in readme.splitlines() if any(w in l for w in ("license", "post-trained", "Training Stage", "Layers", "Hidden", "Gated", "Feed Forward", "Intermediate", "Token Embedding", "Context Length", "Heads", "Head Dimension", "Rotary"))]
meta = dict(repo=REPO, revision=REV, api_sha=api.get("sha"), last_modified=api.get("lastModified"), gated=api.get("gated"), private=api.get("private"),
            license=[t for t in api.get("tags", []) if t.startswith("license:")], pipeline_tag=api.get("pipeline_tag"), library=api.get("library_name"),
            total_size=idx["metadata"]["total_size"], files={k: dict(size=size.get(k), sha256=lfs.get(k)) for k in sorted(size)},
            shapes=shapes, dtypes=sorted(set(dtypes.values())), shard_of=shard_of, readme_lines=lines, qwen_org_search=orgs)
(OUT / "meta.json").write_text(json.dumps(meta, indent=0, ensure_ascii=False))
print(f"api sha {api.get('sha')} (고정 revision {REV}, 같음 {api.get('sha') == REV}) | gated {api.get('gated')} | {meta['license']} | pipeline {meta['pipeline_tag']} | "
      f"키 {len(shapes)}개 | dtype {meta['dtypes']} | 합 {idx['metadata']['total_size'] / 1e9:.2f}GB")
print("README:", *lines, sep="\n  ")
for q, ids in orgs.items():
    print(f"Qwen 조직 검색 '{q}':", ", ".join(ids))
