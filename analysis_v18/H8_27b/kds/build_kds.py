"""v18-H8 R30 (design.md 11.2): 공식 Qwen/Qwen3.8-27B(rev 37561816, Apache-2.0)의 언어 몸통 앞 32층 + 임베딩 + 마지막 norm을
세 조각으로 뽑아 우리 계정 비공개 Kaggle 저장소에 올립니다(expq cpu 작업, 저장소 루트에서). 남이 학습한 가중치 없음.

| 조각 | 내용 | 원본 조각 | 올릴 곳 |
| p1 | embed_tokens + 층 0~7 + config·토크나이저 | 1·2·3 | 데이터셋 blkbeansoymilk/ntl-qwen38-27b-t32-p1 |
| p2 | 층 8~19 | 4·5·6 | 데이터셋 blkbeansoymilk/ntl-qwen38-27b-t32-p2 |
| p3 | 층 20~31 + norm | 6·7·8·9·16 | Model blkbeansoymilk/ntl-qwen38-27b-t32 / transformers / p3 |

- 원본 조각은 하나씩 받아(curl, revision 고정) HF LFS sha256과 대조 → 필요한 텐서만 뽑음 → 바로 지움. 서버 디스크 최대 약 15GB.
- 키는 `model.language_model.` 접두를 뗌(prep_text_ckpt.py와 같음). 텐서 바이트는 복사만, 쓴 뒤 다시 읽어 텐서마다 md5 대조.
- 조각(part)이 다 차면 index_<part>.json·manifest_<part>.json·LICENSE·NOTICE와 함께 올리고 ready·파일 수를 확인한 뒤 로컬 폴더를 지웁니다.
- 이어 하기: out/v18/H8/kds/<part>.uploaded 가 있으면 그 조각은 건너뜁니다.
사용: python build_kds.py [조각 이름 …]   (기본 p1 p2 p3)"""
import hashlib, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO, REV = "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
OWNER, MODEL = "blkbeansoymilk", "ntl-qwen38-27b-t32"
K = ".venv/bin/kaggle"
META = json.load(open("analysis_v18/H8_27b/hf_meta/meta.json"))
W = Path("out/v18/H8/kds")
PFX = "model.language_model."
FILE_B = 2.0e9  # 출력 safetensors 파일 하나 크기(탐침이 파일마다 다른 읽기 길을 쓰도록 2GB씩)
PARTS = {  # 이름: (층 범위, 다른 키, 올릴 곳)
    "p1": (range(0, 8), {"embed_tokens.weight"}, ("dataset", f"{OWNER}/ntl-qwen38-27b-t32-p1")),
    "p2": (range(8, 20), set(), ("dataset", f"{OWNER}/ntl-qwen38-27b-t32-p2")),
    # 12-08: 탐침 1차에서 비공개 데이터셋 첫 읽기 26.90GB 환산 2.4분 → S1 답대로 p3도 데이터셋(앞 판 Model p3 v1은 남겨 둠, expq 허용 목록 밖)
    "p3": (range(20, 32), {"norm.weight"}, ("dataset", f"{OWNER}/ntl-qwen38-27b-t32-p3")),
}
SMALL = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
         "generation_config.json", "LICENSE"]
SHA_SMALL = {"tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"}
t0 = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - t0) / 60:5.1f}분]", *a, flush=True)


def run(cmd, check=True):
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode != 0:
        msg = "\n".join(ln for ln in out.splitlines() if "%|" not in ln and "MB/s]" not in ln)
        log(f"명령 실패 {cmd} (종료 코드 {r.returncode}): {msg[-1500:]}")
        print("== H8 KDS FAIL ==", flush=True)
        sys.exit(1)
    return out


def part_of(r):
    m = re.match(r"layers\.(\d+)\.", r)
    for p, (lay, extra, _) in PARTS.items():
        if (m and int(m.group(1)) in lay) or r in extra:
            return p
    return None


def get(name, dst):
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
    for t in range(4):
        r = subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "3", "-o", str(dst), url])
        if r.returncode == 0:
            return
        log(f"다시 받기 {name} ({t + 1})")
        time.sleep(15)
    log(f"받기 실패 {name}")
    print("== H8 KDS FAIL ==", flush=True)
    sys.exit(1)


def sha256(p):
    return run(["sha256sum", str(p)]).split()[0]


def tb(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


want_parts = sys.argv[1:] or list(PARTS)
W.mkdir(parents=True, exist_ok=True)
free = shutil.disk_usage(".").free / 1e9
log(f"### v18-H8 KDS 시작 ({run(['git', 'rev-parse', '--short', 'HEAD'])}) {REPO}@{REV} 조각 {want_parts} | 디스크 빈 곳 {free:.1f}GB")
if free < 18:
    log(f"디스크 빈 곳 {free:.1f}GB < 18GB")
    print("== H8 KDS FAIL ==", flush=True)
    sys.exit(1)

# 1) 작은 파일 + config(텍스트 몸통 꼴, prep_text_ckpt.py와 같은 변환)
small = W / "small"
small.mkdir(exist_ok=True)
for f in SMALL:
    if not (small / f).exists():
        get(f, small / f)
for f, want in SHA_SMALL.items():
    g = sha256(small / f)
    assert g == want, (f, g)
cfg = json.load(open(small / "config.json"))
tc = dict(cfg["text_config"])
assert tc.get("model_type") == "qwen3_5_text" and tc["num_hidden_layers"] == 64, tc.get("model_type")
tc["architectures"] = ["Qwen3_5TextModel"]
tc.setdefault("tie_word_embeddings", cfg.get("tie_word_embeddings", False))
log(f"작은 파일 {SMALL} 받음, tokenizer.json sha256 = HF LFS, text config {tc['model_type']} 층 {tc['num_hidden_layers']}")

# 2) 키 → 조각 배정
wmap = META["shard_of"]
keys = {p: [] for p in PARTS}
for k, sh in wmap.items():
    if k.startswith(PFX) and (p := part_of(k[len(PFX):])):
        keys[p].append(k)
need = {p: sorted({wmap[k] for k in ks}) for p, ks in keys.items()}
for p in PARTS:
    nb = sum(math.prod(META["shapes"][k]) * 2 for k in keys[p])
    log(f"{p}: 키 {len(keys[p])}개, {nb / 1e9:.2f}GB, 원본 조각 {need[p]} -> {PARTS[p][2]}")
assert sum(len(v) for v in keys.values()) == len({k for v in keys.values() for k in v})
lay_all = {int(m.group(1)) for v in keys.values() for k in v if (m := re.match(re.escape(PFX) + r"layers\.(\d+)\.", k))}
assert lay_all == set(range(32)), lay_all

todo = [p for p in want_parts if not (W / f"{p}.uploaded").exists()]
for p in want_parts:
    if p not in todo:
        log(f"{p}: 이미 올림({W / f'{p}.uploaded'}) — 건너뜀")
order = sorted({s for p in todo for s in need[p]})
state = {p: dict(buf={}, buf_b=0, n=0, md5={}, wm={}, bytes=0, params=0, done_src=set()) for p in todo}


def flush(p):
    s = state[p]
    if not s["buf"]:
        return
    s["n"] += 1
    name = f"{p}-{s['n']:05d}.safetensors"
    save_file(s["buf"], str(W / p / name), metadata={"format": "pt"})
    for k in s["buf"]:
        s["wm"][k] = name
    s["buf"], s["buf_b"] = {}, 0


def upload(p):
    d = W / p
    s = state[p]
    flush(p)
    bad = []
    for n in sorted(set(s["wm"].values())):
        with safe_open(d / n, "pt") as g:
            bad += [k for k in g.keys() if hashlib.md5(tb(g.get_tensor(k))).hexdigest() != s["md5"][k]]
    exp = {k[len(PFX):] for k in keys[p]}
    ok = not bad and set(s["wm"]) == exp
    log(f"{p}: 파일 {s['n']}개, 키 {len(s['wm'])}/{len(exp)}, 파라미터 {s['params']:,} ({s['bytes'] / 1e9:.3f}GB), 다시 읽어 텐서 md5 대조 "
        f"{'모두 같음' if ok else f'다름 {bad[:3]}'}")
    if not ok:
        print("== H8 KDS FAIL ==", flush=True)
        sys.exit(1)
    json.dump({"metadata": {"total_size": s["bytes"], "part": p, "source": f"{REPO}@{REV}"}, "weight_map": dict(sorted(s["wm"].items()))},
              open(d / f"index_{p}.json", "w"), indent=1)
    json.dump(dict(part=p, source=f"{REPO}@{REV}", src_sha256={x: META["files"][x]["sha256"] for x in need[p]}, params=s["params"],
                   bytes=s["bytes"], tensor_md5=dict(sorted(s["md5"].items()))), open(d / f"manifest_{p}.json", "w"), indent=0)
    shutil.copy2(small / "LICENSE", d / "LICENSE")
    if p == "p1":
        json.dump(tc, open(d / "config.json", "w"), indent=1)
        for f in SMALL:
            if f not in ("config.json", "LICENSE"):
                shutil.copy2(small / f, d / f)
    (d / "NOTICE.txt").write_text(
        f"Part {p} of the first 32 decoder layers (+ embed_tokens / final norm) of the language model of Qwen/Qwen3.8-27B by the Qwen team, Alibaba Cloud,\n"
        f"licensed under the Apache License, Version 2.0 (see LICENSE). Source: https://huggingface.co/{REPO} , revision {REV} .\n"
        "Modifications: tensors were selected (vision tower, MTP, lm_head and layers 32-63 removed) and the key prefix 'model.language_model.' was dropped;\n"
        "tensor bytes are copied unmodified (source shard sha256 and per-tensor md5 checked, see manifest). Shared privately for offline inference of\n"
        "our own LoRA adapters trained from scratch on our data. No third-party fine-tuned weights.\n")
    kind, ref = PARTS[p][2]
    nfiles = len([x for x in d.iterdir() if not x.name.endswith("-metadata.json")])
    tu = time.time()
    if kind == "dataset":
        json.dump({"title": ref.split("/")[1], "id": ref, "isPrivate": True, "licenses": [{"name": "other"}]},
                  open(d / "dataset-metadata.json", "w"), indent=1)
        if "ready" in run([K, "datasets", "status", ref], check=False).lower():
            run([K, "datasets", "version", "-p", str(d), "-m", f"v18-H8 {p} {REV[:8]} {time.strftime('%F %T')}"])
        else:
            run([K, "datasets", "create", "-q", "-p", str(d)])  # -u 없음 = 비공개
        log(f"{p}: 올리기 명령 끝 {(time.time() - tu) / 60:.1f}분 -> {ref}")
        st = ""
        for _ in range(180):
            st = run([K, "datasets", "status", ref], check=False).splitlines()[-1:]
            st = st[0] if st else ""
            if "ready" in st.lower():
                break
            time.sleep(30)
        log(f"{p}: status {st}")
        time.sleep(20)
        files = run([K, "datasets", "files", ref, "--page-size", "100"], check=False)
    else:
        owner, model, fw, inst = ref.split("/")
        mg = run([K, "models", "get", f"{owner}/{model}"], check=False).lower()
        log(f"models get {owner}/{model}: {mg[:120]!r}")
        if "error" in mg or "not found" in mg:  # 없으면 403 Forbidden
            md = W / "model_meta"
            md.mkdir(exist_ok=True)
            json.dump({"ownerSlug": owner, "title": model, "slug": model, "subtitle": "Qwen3.8-27B text trunk, first 32 layers (private, unmodified tensors)",
                       "isPrivate": True, "description": "Private copy of tensors from Qwen/Qwen3.8-27B (Apache-2.0), see NOTICE.txt in each variation.",
                       "publishTime": "", "provenanceSources": f"https://huggingface.co/{REPO}"}, open(md / "model-metadata.json", "w"), indent=1)
            log("model create:", run([K, "models", "create", "-p", str(md)])[-300:])
        json.dump({"ownerSlug": owner, "modelSlug": model, "instanceSlug": inst, "framework": fw, "overview": f"part {p}, see NOTICE.txt",
                   "usage": "", "licenseName": "Apache 2.0", "fineTunable": False, "trainingData": [], "modelInstanceType": "ExternalVariant",  # Unspecified + externalBaseModelUrl이면 서버가 거절(12-08)
                   "baseModelInstanceId": 0, "externalBaseModelUrl": f"https://huggingface.co/{REPO}"},
                  open(d / "model-instance-metadata.json", "w"), indent=1)
        out = run([K, "models", "instances", "create", "-q", "-p", str(d)], check=False)
        log(f"{p}: instances create {(time.time() - tu) / 60:.1f}분: {out[-400:]}")
        if "error" in out.lower():  # 종료 코드 0이어도 "Model instance creation error: …"가 있으면 실패(12-08)
            print("== H8 KDS FAIL ==", flush=True)
            sys.exit(1)
        files = ""
        for _ in range(180):
            files = run([K, "models", "instances", "versions", "files", ref + "/1", "--page-size", "100"], check=False)  # instances files는 404(12-08)
            if sum(1 for ln in files.splitlines() if re.search(r"\.(safetensors|json|txt)\b|LICENSE", ln)) >= nfiles:
                break
            time.sleep(30)
    m = sum(1 for ln in files.splitlines() if re.search(r"\.(safetensors|json|txt)\b|LICENSE|jinja|merges", ln))
    log(f"{p}: 올라간 파일 {m} / 로컬 {nfiles} | 올리기 합 {(time.time() - tu) / 60:.1f}분\n{files}")
    if m < nfiles:
        print("== H8 KDS FAIL ==", flush=True)
        sys.exit(1)
    (W / f"{p}.uploaded").write_text(f"{ref} {time.strftime('%F %T')} files {nfiles} bytes {s['bytes']}\n")
    shutil.rmtree(d)
    log(f"{p}: 올림 {ref}, 로컬 {d} 지움 | 디스크 빈 곳 {shutil.disk_usage('.').free / 1e9:.1f}GB")
    del state[p]


for p in todo:
    if (W / p).exists():
        shutil.rmtree(W / p)
    (W / p).mkdir()
raw = W / "raw"
raw.mkdir(exist_ok=True)
for sh in order:
    f = raw / sh
    ts = time.time()
    get(sh, f)
    g = sha256(f)
    if g != META["files"][sh]["sha256"]:
        log(f"{sh} sha256 {g} != HF LFS {META['files'][sh]['sha256']}")
        print("== H8 KDS FAIL ==", flush=True)
        sys.exit(1)
    log(f"받음 {sh} {f.stat().st_size / 1e9:.2f}GB, sha256 = HF LFS ({time.time() - ts:.0f}초)")
    with safe_open(f, "pt") as gg:
        for p in list(state):
            for k in keys[p]:
                if wmap[k] != sh:
                    continue
                t = gg.get_tensor(k)
                nk = k[len(PFX):]
                s = state[p]
                s["md5"][nk] = hashlib.md5(tb(t)).hexdigest()
                s["buf"][nk] = t
                b = t.numel() * t.element_size()
                s["buf_b"] += b
                s["bytes"] += b
                s["params"] += t.numel()
                if s["buf_b"] >= FILE_B:
                    flush(p)
            if sh in need[p]:
                state[p]["done_src"].add(sh)
    f.unlink()
    for p in list(state):
        if state[p]["done_src"] >= set(need[p]):
            upload(p)
shutil.rmtree(raw, ignore_errors=True)
log(f"### v18-H8 KDS 끝: {sorted(x.name for x in W.glob('*.uploaded'))} | 디스크 빈 곳 {shutil.disk_usage('.').free / 1e9:.1f}GB")
print("== H8 KDS DONE ==", flush=True)
