# VM 안에서(vm_chain.py가 부름): 베이스 mistralai/Mistral-7B-v0.3(revision 고정, Apache-2.0, gated 아님)을 받고
# safetensors 3개 sha256과 config·tokenizer md5를 확인합니다(T0). 값은 v16-H6 design.md 2.1(HF LFS sha256, 서버에서 받은 파일 md5)과 같습니다.
# consolidated.safetensors(mistral-inference용 중복본 14.5GB)·tokenizer.model*·params.json은 받지 않습니다. 이미 확인했으면 건너뜁니다. 다르면 종료 코드 1.
import hashlib, os, subprocess, sys, time

BASE, REPO, REV = "/content/models/Mistral-7B-v0.3", "mistralai/Mistral-7B-v0.3", "caa1feb0e54d415e2df31207e5f4e273e33509b1"
SHA = {
    "model-00001-of-00003.safetensors": "2d7de8eb9bd554cccc999649fd5a3a28a44d09042879d6c1cedd13f59c86f7a8",
    "model-00002-of-00003.safetensors": "79a5f871a0fbb7919f263d78caff0d4d3b7a1d444552db3011ada70f48fd5ee4",
    "model-00003-of-00003.safetensors": "ba7ae59358f726f5f5bc5264fd8a3aec907f42e6009d7b22454007d18723616a",
}
MD5 = {"config.json": "b1811e369ae5813f2ae353955b27e666", "tokenizer.json": "32d192f59838957494261e9ae868506b",
       "tokenizer_config.json": "c4103b11a988818d399e4082a1bd7d5c", "model.safetensors.index.json": "ac14f025bc4b3e405c40d4f90e29a9d2"}
os.environ["HF_HUB_DISABLE_XET"] = "1"  # v15-H3: Xet 내려받기가 멈춘 적이 있어 끔
t = time.time()
if not os.path.exists(BASE + "/.v16h6_sha_ok"):
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REV, local_dir=BASE,
                      allow_patterns=list(SHA) + list(MD5) + ["special_tokens_map.json", "generation_config.json", "LICENSE*", "README.md"])
    print(f"베이스 받음: {REPO} revision {REV} -> {BASE} | {(time.time() - t) / 60:.1f}분", flush=True)
    for n, w in SHA.items():
        g = subprocess.run(["sha256sum", f"{BASE}/{n}"], capture_output=True, text=True).stdout.split()[0]
        if g != w:
            print(f"== V16H6 BASE FAIL == {n} sha256 {g} != {w}", flush=True)
            sys.exit(1)
    for n, w in MD5.items():
        g = hashlib.md5(open(f"{BASE}/{n}", "rb").read()).hexdigest()
        if g != w:
            print(f"== V16H6 BASE FAIL == {n} md5 {g} != {w}", flush=True)
            sys.exit(1)
    open(BASE + "/.v16h6_sha_ok", "w").write(REV)
print(f"T0 베이스 {REPO} revision {open(BASE + '/.v16h6_sha_ok').read()}: safetensors {len(SHA)}개 sha256, config·tokenizer·index md5 같음 | {(time.time() - t) / 60:.1f}분", flush=True)
print("== V16H6 BASE OK ==", flush=True)
