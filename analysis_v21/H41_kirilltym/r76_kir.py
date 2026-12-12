"""v21-H41 R76: kirilltym V27 input checks on CPU (no weight bodies).

Reuses the header records of v21-H35 (Kimi, out/v21/H35/ext/kimi_meta) and v21-H36 (GLM INT4, out/v21/H36/r76),
and fetches only: ATLAS adapter safetensors header (stream, first 8 + n bytes), kprobe_d9_69_c01.npz (1.2 MB).
Checks the hashes / layouts that kirilltym's own verify functions (kimi_plan.verify_inputs, paired_reader.assets,
atlas_duel.read_config / attach, duel_apply) demand, against what the public stores hold now.

    .venv/bin/python -I analysis_v21/H41_kirilltym/r76_kir.py   (log: logs/r76_kir.log)
"""
import ast
import csv
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NB = HERE / "nbfiles"
EXT = ROOT / "out/v21/H41/ext"
KIMI = ROOT / "out/v21/H35/ext/kimi_meta"
INT4 = ROOT / "out/v21/H36/r76"
SIDD = ROOT / "out/v21/H29/ext/sidd"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def consts(path, names):
    tree = ast.parse(Path(path).read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                try:
                    out[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return out


def fetch():
    """ATLAS adapter header + kprobe npz. Returns bytes fetched."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    api = KaggleApi()
    api.authenticate()
    got = 0
    EXT.mkdir(parents=True, exist_ok=True)
    jobs = [("harshitakumari256", "ntl-atlas-bundle", "atlas_trainable.safetensors", EXT / "atlas/atlas_trainable.header.json", True),
            ("siddhantrajhans", "name-that-llm-pipeline-weights", "kprobe_d9_69_c01.npz", EXT / "kprobe_d9_69_c01.npz", False)]
    with api.build_kaggle_client() as kc:
        for owner, slug, name, dst, header in jobs:
            if dst.exists():
                continue
            rq = ApiDownloadDatasetRequest()
            rq.owner_slug, rq.dataset_slug, rq.file_name = owner, slug, name
            resp = kc.datasets.dataset_api_client.download_dataset(rq)
            try:
                if header:
                    n = struct.unpack("<Q", resp.raw.read(8))[0]
                    assert n < (64 << 20), n
                    h = b""
                    while len(h) < n:
                        c = resp.raw.read(n - len(h))
                        if not c:
                            break
                        h += c
                    assert len(h) == n
                    dst.write_bytes(h)
                    got += 8 + n
                else:
                    data = resp.content
                    dst.write_bytes(data)
                    got += len(data)
            finally:
                resp.close()
    return got


def main():
    got = fetch()
    print(f"fetched {got} bytes (headers / small files only)")

    # ---- Kimi-K3 INT3 (andy2709/kimi-k3-int3-t4) vs kimi_plan.verify_inputs
    kp = consts(NB / "kimi_plan.py", {"PART_HASHES", "ARTIFACTS", "KIMI_POSITIONS", "GLM_POSITIONS_FOR_KIMI", "PROBE_LAYER", "PROBE_WEIGHT"})
    shards = {}
    for i, want in enumerate(kp["PART_HASHES"]):
        d = KIMI / f"int3-t4-p{i}"
        man = json.loads((d / "manifest.json").read_text())
        files = dict(json.loads((d / "files.json").read_text()))
        st = {k: v for k, v in files.items() if k.endswith(".safetensors")}
        bad = [k for k, v in st.items() if man.get(k, {}).get("bytes") != v or k in shards]
        shards.update(st)
        check(f"K1 Kimi p{i} manifest sha256 = kirilltym PART_HASHES[{i}]", sha(d / "manifest.json") == want, want[:16])
        check(f"K2 Kimi p{i} shard sizes = manifest bytes, no duplicate", not bad, f"{len(st)} shards, bad {bad[:2]}")
        if i == 0:
            check("K3 Kimi config.json · tiktoken.model sha256 = manifest", all(sha(d / n) == man[n]["sha256"] for n in ("config.json", "tiktoken.model")))
    check("K4 Kimi 94 unique shards model-00001..00094", set(shards) == {f"model-{i:05}-of-00094.safetensors" for i in range(1, 95)}, len(shards))
    dt = consts(NB / "kimi_reader.py", {"DT"})
    kdt = set()
    for p in KIMI.glob("int3-t4-p*/headers/*.json"):
        h = json.loads(p.read_text())
        kdt |= {v["dtype"] for k, v in h.items() if k != "__metadata__"}
    src = (NB / "kimi_reader.py").read_text()
    names = {"BF16", "F16", "F32", "I32"}
    check("K5 Kimi tensor dtypes in store ⊆ kimi_reader DT (v21-H2 key-type lesson)", kdt <= names and all(f'"{n}"' in src for n in names), sorted(kdt))
    for name, want in kp["ARTIFACTS"].items():
        p = EXT / name if name.endswith(".npz") else SIDD / name
        check(f"K6 artifact {name} sha256 = kirilltym", p.is_file() and sha(p) == want, want[:16])
    sd = (SIDD / "kimi_reader.py").read_text()
    check("K7 kimi_reader DT same as siddhant v1 (H35 R76 PASS base)", "'I32': torch.int32" in sd and "'BF16'" in sd)
    print(f"   Kimi budget: KIMI_POSITIONS {kp['KIMI_POSITIONS']}, GLM_POSITIONS_FOR_KIMI {kp['GLM_POSITIONS_FOR_KIMI']}, probe layer {kp['PROBE_LAYER']} weight {kp['PROBE_WEIGHT']}")

    # ---- GLM-5.3 INT4 (rameshln/ntl-glm53-int4-store) vs paired_reader.assets
    pr = consts(NB / "paired_reader.py", {"TOKENIZER_SHA256", "FEATURES", "PREFIX", "TOKEN_LIMIT", "MAX_TEXT_TOKENS", "STREAM_PLAN", "FIT_RESERVE", "GPT_RESERVE"})
    import re
    blk = re.search(r"DIGESTS = \{(.*?)\}", (NB / "paired_reader.py").read_text(), re.S).group(1)
    pr["DIGESTS"] = {pr[k]: v for k, v in re.findall(r'(FEATURES|PREFIX): "([0-9a-f]{64})"', blk)}
    names = []
    for i in range(1, 7):
        with open(INT4 / f"files_p{i}.csv") as f:
            names += [r["name"] for r in csv.DictReader(f)]
    layers = sorted(int(n[6:-12]) for n in names if n.startswith("layer_") and n.endswith(".safetensors"))
    check("G1 INT4 78 decoder layers + one top.safetensors across p1..p6", layers == list(range(78)) and names.count("top.safetensors") == 1, f"{len(layers)} layers")
    for fn, want in [("pb_train_int4_d9.parquet", pr["DIGESTS"]["pb_train_int4_d9.parquet"]), ("glm_prefix_ids.txt", pr["DIGESTS"]["glm_prefix_ids.txt"])]:
        check(f"G2 {fn} sha256 = kirilltym DIGESTS", sha(SIDD / fn) == want, want[:16])
    check("G3 GLM tokenizer sha256 = kirilltym TOKENIZER_SHA256 (sidd glm53__tokenizer.json, H36: same as store)", sha(SIDD / "glm53__tokenizer.json") == pr["TOKENIZER_SHA256"], pr["TOKENIZER_SHA256"][:16])
    gdt = set()
    for p in INT4.glob("hdr_*.json"):
        h = json.loads(p.read_text())
        gdt |= {v["dtype"] for k, v in h.items() if k != "__metadata__"}
    gsrc = (NB / "glm_reader.py").read_text()
    check("G4 INT4 header dtypes ⊆ glm_reader GDT", all(f'"{d}"' in gsrc for d in gdt), sorted(gdt))
    print(f"   INT4 plan: TOKEN_LIMIT {pr['TOKEN_LIMIT']}, MAX_TEXT_TOKENS {pr['MAX_TEXT_TOKENS']}, STREAM_PLAN {pr['STREAM_PLAN']} s, FIT_RESERVE {pr['FIT_RESERVE']} s, GPT_RESERVE {pr['GPT_RESERVE']} s")

    # ---- ATLAS 4B (harshitakumari256/ntl-atlas-bundle v1) vs atlas_duel / duel_apply
    ad = consts(NB / "atlas_duel.py", {"FILE_HASHES"})
    A = EXT / "atlas"
    cfg = json.loads((A / "atlas_config.json").read_text())
    check("A1 atlas_config.json sha256 = kirilltym", sha(A / "atlas_config.json") == "7fc2a48025875946756bac4936221ea05440b6a107b445db94a4540412f43adc")
    check("A2 oof_all.parquet sha256 = kirilltym", sha(A / "oof_all.parquet") == "59088858785c577abc4d8f4f0a007cc3576521ccb9bfd41c22797e6373236798")
    check("A3 config n_prefix 8, r 16, max_len 384, append_eos, 18 labels", cfg["n_prefix"] == 8 and cfg["r"] == 16 and cfg["max_len"] == 384 and cfg["append_eos"] and len(set(cfg["labels"])) == 18)
    h = json.loads((A / "atlas_trainable.header.json").read_text())
    t = {k: v for k, v in h.items() if k != "__metadata__"}
    L, targets = cfg["base_spec"]["num_hidden_layers"], cfg["targets"]
    want = set()
    for i in range(L):
        for tg in targets:
            mod = "mlp" if tg in ("down_proj", "gate_proj", "up_proj") else "self_attn"
            for x in "AB":
                want.add(f"lm.model.layers.{i}.{mod}.{tg}.lora_{x}")
    want.add("prefix")
    end = max(v["data_offsets"][1] for v in t.values())
    n_hdr = len((A / "atlas_trainable.header.json").read_bytes())
    check("A4 adapter keys = lm.<Linear path>.lora_{A,B} for 36 layers × 5 targets + prefix (atlas_duel.attach)", set(t) == want, f"{len(t)} keys, missing {sorted(want - set(t))[:2]}, extra {sorted(set(t) - want)[:2]}")
    check("A5 prefix shape (18, 8, 2560)", t.get("prefix", {}).get("shape") == [18, 8, 2560], t.get("prefix", {}).get("shape"))
    check("A6 adapter file size 518,202,304 = 8 + header + tensor end (duel_apply)", 8 + n_hdr + end == 518202304, 8 + n_hdr + end)
    print(f"   ATLAS adapter dtypes {sorted({v['dtype'] for v in t.values()})}; sha256 of the adapter body not checked (not downloaded): kirilltym expects a5af76fc6bc5f465… (atlas_duel FILE_HASHES)")
    print("== R76 KIR " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
