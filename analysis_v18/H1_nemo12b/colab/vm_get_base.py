# VM 안에서(vm_chain.py가 부름): 베이스 mistralai/Mistral-Nemo-Base-2407(revision 고정, Apache-2.0, gated 아님)을 받고
# safetensors 5개 sha256과 config·tokenizer·index md5를 확인합니다(T0). 값은 v18-H1 design.md 2장(HF LFS sha256, 서버에서 받은 파일 md5)과 같습니다.
# consolidated.safetensors(mistral-inference용 중복본 24.5GB)·tekken.json·params.json·vocab.json·merges.txt는 받지 않습니다. index는 고치지 않습니다.
# 이미 확인했으면 건너뜁니다. 다르면 종료 코드 1. (v16-H6 colab/vm_get_base.py 복사, 베이스만 바꿈)
import hashlib, os, subprocess, sys, time

BASE, REPO, REV = "/content/models/Mistral-Nemo-Base-2407", "mistralai/Mistral-Nemo-Base-2407", "a4477a2f977929a969745b69bbd62e03043551a5"
SHA = {
    "model-00001-of-00005.safetensors": "eec5a6769f00db431145e2d23f070c9b52d983ec2cc5c8423e40da457f2e02b9",
    "model-00002-of-00005.safetensors": "ffa55e7838878f709eb8ed3ce5590fbc1e384a8a3a7024e94837471d0851bfb9",
    "model-00003-of-00005.safetensors": "0ab376be011eeab6d182d884339c0f08284ee599cfa12c71a9fbd5bc53530326",
    "model-00004-of-00005.safetensors": "c68d3b30ca0ec5058d171feeb7a4948b9a2b5f9a9b86979ae28bcdfa3dd2deb2",
    "model-00005-of-00005.safetensors": "9fbf19ab2fab63d26fcfb1a9fbf018088b40d83126954745d8ac067bfec7d735",
}
MD5 = {"config.json": "030a052d77d64a50e1cdf1434524dec6", "tokenizer.json": "88a6e1962e1802221b8644408db43609",
       "tokenizer_config.json": "148ffb1d2dd29801d6eb8839f9200430", "special_tokens_map.json": "e60ae4706e691cf378545ad0bd042f6f",
       "model.safetensors.index.json": "878c9d3e2f7fa2ceab2c40e3d15ff34a"}
os.environ["HF_HUB_DISABLE_XET"] = "1"  # v15-H3: Xet 내려받기가 멈춘 적이 있어 끔
t = time.time()
if not os.path.exists(BASE + "/.v18h1_sha_ok"):
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REV, local_dir=BASE, allow_patterns=list(SHA) + list(MD5) + ["generation_config.json", "README.md"])
    print(f"베이스 받음: {REPO} revision {REV} -> {BASE} | {(time.time() - t) / 60:.1f}분", flush=True)
    for n, w in SHA.items():
        g = subprocess.run(["sha256sum", f"{BASE}/{n}"], capture_output=True, text=True).stdout.split()[0]
        if g != w:
            print(f"== V18H1 BASE FAIL == {n} sha256 {g} != {w}", flush=True)
            sys.exit(1)
    for n, w in MD5.items():
        g = hashlib.md5(open(f"{BASE}/{n}", "rb").read()).hexdigest()
        if g != w:
            print(f"== V18H1 BASE FAIL == {n} md5 {g} != {w}", flush=True)
            sys.exit(1)
    open(BASE + "/.v18h1_sha_ok", "w").write(REV)
print(f"T0 베이스 {REPO} revision {open(BASE + '/.v18h1_sha_ok').read()}: safetensors {len(SHA)}개 sha256, config·tokenizer·index md5 같음 | {(time.time() - t) / 60:.1f}분", flush=True)
print("== V18H1 BASE OK ==", flush=True)
