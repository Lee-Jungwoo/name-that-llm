# 재는 일 v15-R15 (v15-R9b colab/vm_get_base.py 복사, 표시 문자열만 R15로). VM 안에서(vm_chain.py가 부름): 베이스 Qwen/Qwen3-8B-Base(revision 고정)를 받고 safetensors 5개 sha256과 config·tokenizer md5를 확인합니다(T0).
# 값은 out/v15/H3/s2_feas.json 기록(= R3 make_r3_run.py의 BASE_SHA·BASE_MD5)과 같습니다. 이미 확인했으면 건너뜁니다. 다르면 종료 코드 1.
import hashlib, os, subprocess, sys, time

BASE, REPO, REV = "/content/models/Qwen3-8B-Base", "Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
SHA = {
    "model-00001-of-00005.safetensors": "9983f1b9ef2f60e7c3730d9bc11ada914e6ec630639b5b020a89bd158cd0446b",
    "model-00002-of-00005.safetensors": "9aa12339835bf7a093d3d0b0a0d2d77f8538301cfc7f8e7ec7a585858ebf7a1f",
    "model-00003-of-00005.safetensors": "c7dd5a191c8da555def0714550375b3c0117751add408fcdda0c2a79ac0186bc",
    "model-00004-of-00005.safetensors": "ad8b708792105133e03fe19e2d56c89c709f677f01285f8b3ede8947d59fd9fe",
    "model-00005-of-00005.safetensors": "fbf24915d47ea030bb68ab0b9488f4515a907185baa6dc26837c9c3f2326a550",
}
MD5 = {"config.json": "182547cc7bded056a3781d6484686f41", "tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd"}
os.environ["HF_HUB_DISABLE_XET"] = "1"  # v15-H3: Xet 내려받기가 멈춘 적이 있어 끔
t = time.time()
if not os.path.exists(BASE + "/.r15_sha_ok"):
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REV, local_dir=BASE)
    print(f"베이스 받음: {REPO} revision {REV} -> {BASE} | {(time.time() - t) / 60:.1f}분", flush=True)
    for n, w in SHA.items():
        g = subprocess.run(["sha256sum", f"{BASE}/{n}"], capture_output=True, text=True).stdout.split()[0]
        if g != w:
            print(f"== R15 BASE FAIL == {n} sha256 {g} != {w}", flush=True)
            sys.exit(1)
    for n, w in MD5.items():
        g = hashlib.md5(open(f"{BASE}/{n}", "rb").read()).hexdigest()
        if g != w:
            print(f"== R15 BASE FAIL == {n} md5 {g} != {w}", flush=True)
            sys.exit(1)
    open(BASE + "/.r15_sha_ok", "w").write(REV)
print(f"T0 베이스 {REPO} revision {open(BASE + '/.r15_sha_ok').read()}: safetensors {len(SHA)}개 sha256, config·tokenizer md5 같음 | {(time.time() - t) / 60:.1f}분", flush=True)
print("== R15 BASE OK ==", flush=True)
