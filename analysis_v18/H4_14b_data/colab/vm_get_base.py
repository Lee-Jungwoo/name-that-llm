# v18-H4 Colab: v18-H9 colab/vm_get_base.py 그대로 (같은 베이스 Qwen/Qwen3-14B-Base revision 0b0bd373, H4 PC 설계 2장과 같은 sha256).
# VM 안에서 vm_chain.py가 부릅니다: 베이스 Qwen/Qwen3-14B-Base(공식 원본)를 revision 고정으로 받고 sha256·md5를 PC 설계 2.1절 값과 비교합니다(다르면 종료 코드 1).
# 남이 학습한 가중치는 받지 않습니다. 이미 확인한 VM이면(.h6c_sha_ok) 다시 받지 않습니다. (실험 v15-H6c에서 만든 것, H8 그대로 씀)
import hashlib, os, subprocess, sys, time

BASE, REPO, REV = "/content/models/Qwen3-14B-Base", "Qwen/Qwen3-14B-Base", "0b0bd3732e2c374d483664439ea334928b65f304"
SHA = {  # analysis_v15/H6_qwen14b/design.md 2.1절 (= HF LFS 메타데이터)
    "model-00001-of-00008.safetensors": "fd1c6d2cf56f0a67d4d1491e8fee36cc6e5bfd6a114ab4e61667a63763662b3a",
    "model-00002-of-00008.safetensors": "92dbde5d38ecb4fb25b405d1c4d46907481317be6646e8492a22463b48fd09a5",
    "model-00003-of-00008.safetensors": "60945918edc6fb2eca950ca2d6d350020f31b805d02b7cac53cd1fac96c1a804",
    "model-00004-of-00008.safetensors": "dc3757a85266e177e57719b334052137d881f4d5a586a4a239c5844c00f9fbb5",
    "model-00005-of-00008.safetensors": "10d1be9a383fd3371f00916d26484a263c08649bfc59ba94a7afe78ae86285ce",
    "model-00006-of-00008.safetensors": "c046e2c218ad550b8a535ce001b258913c5d956e243d01c2a67acc8c4bca8294",
    "model-00007-of-00008.safetensors": "27a80e8c324120762187ae76b8cb4983e332b6843645d79137cefe964b19ed2a",
    "model-00008-of-00008.safetensors": "73bcc7f129c1884540a8ea079cd5e8b3ec07f4cd66bf1b5a71d3d2c276af160f",
}
MD5 = {"config.json": "9a3272cf83c518f1cc588455979ec570", "model.safetensors.index.json": "00e27550cbdb95dee362d8c12e3d333a",
       "tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b",
       "vocab.json": "613b8e4a622c4a2c90e9e1245fc540d6", "merges.txt": "72dacf1de43bc354dc3c521e44ed0b24"}
t = time.time()
if os.path.exists(BASE + "/.h6c_sha_ok") and open(BASE + "/.h6c_sha_ok").read() == REV:
    print(f"T0 베이스 {REPO} revision {REV}: 이 VM에서 이미 확인함 ({BASE})", flush=True)
    sys.exit(0)
os.environ["HF_HUB_DISABLE_XET"] = "1"  # v15-H3: Xet 내려받기가 멈춘 적이 있어 끔
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
from huggingface_hub import snapshot_download  # noqa: E402

snapshot_download(REPO, revision=REV, local_dir=BASE, allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE"], max_workers=8)
print(f"베이스 받음: {REPO} revision {REV} -> {BASE} | {(time.time() - t) / 60:.1f}분 | {subprocess.run(['du', '-sh', BASE], capture_output=True, text=True).stdout.strip()}", flush=True)
procs = {n: subprocess.Popen(["sha256sum", f"{BASE}/{n}"], stdout=subprocess.PIPE, text=True) for n in SHA}  # 8개를 함께
bad = []
for n, want in SHA.items():
    got = procs[n].communicate()[0].split()[0]
    if got != want:
        bad.append((n, got))
for n, want in MD5.items():
    got = hashlib.md5(open(f"{BASE}/{n}", "rb").read()).hexdigest()
    if got != want:
        bad.append((n, got))
if bad:
    print(f"T0 실패: 베이스 파일 해시가 PC 설계 2.1절과 다릅니다 {bad} == H8 FAIL ==", flush=True)
    sys.exit(1)
open(BASE + "/.h6c_sha_ok", "w").write(REV)
print(f"T0 베이스 {REPO} revision {REV}: safetensors {len(SHA)}개 sha256, config·index·tokenizer·vocab·merges md5가 PC 설계 2.1절과 같음 | 합 {(time.time() - t) / 60:.1f}분", flush=True)
