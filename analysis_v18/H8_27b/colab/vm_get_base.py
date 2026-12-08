# VM 안에서 vm_chain.py가 부릅니다 (실험 v18-H8 design.md 3장): 공식 Qwen/Qwen3.8-27B(post-trained, Base 판 없음)를 revision 고정으로
# 언어 몸통 앞 32층·임베딩이 든 조각 1~9번과 마지막 norm이 든 16번(조각 10개, 31.8GB)만 받고 HF LFS sha256과 대조한 뒤(다르면 종료 코드 1),
# prep_text_ckpt.py로 앞 32층 텍스트 몸통 /content/models/Qwen3.8-27B-text32 를 만듭니다(텐서 바이트 복사·md5 대조).
# 남이 학습한 가중치·Kaggle 사본은 받지 않습니다. 이미 만든 VM이면(.h8x_ok) 다시 하지 않습니다. 받은 원본 조각은 뽑은 뒤 지웁니다(VM 디스크).
import hashlib, os, subprocess, sys, time

REPO, REV, N = "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", 32
RAW, OUT = "/content/models/Qwen3.8-27B-raw", "/content/models/Qwen3.8-27B-text32"
SHA = {  # analysis_v18/H8_27b/hf_meta/meta.json (= HF LFS 메타데이터, 12-08 조회)
    "model-00001-of-00018.safetensors": "ba0ce20aae489ad196733da5064bcdf159a1fe84f53336648196e1ebb7751b1c",
    "model-00002-of-00018.safetensors": "06a148c01bfbe3faa14a5f184a7ff29a706f7ae1c8b2705d2058e26d17a001fb",
    "model-00003-of-00018.safetensors": "2e1bf62cbcd406eaa64b60d10353e1f0ef4039d0976e56f05cabe953454f9968",
    "model-00004-of-00018.safetensors": "511e34063187882659753c4d93f3859f93c019fd438d8813071921c81d9a3f1a",
    "model-00005-of-00018.safetensors": "635cb53446dc74f219740fc59e18b774f877b803b9722e289ca62575a6efa701",
    "model-00006-of-00018.safetensors": "0bc5214fac607f0e6cc92eec3789d4b8559410ef9fce66621ba8158e8410dae0",
    "model-00007-of-00018.safetensors": "80b0c49033e9a0d5762562aa12f4acdb7f54da586f3d0110f28c48d91cf07892",
    "model-00008-of-00018.safetensors": "7192c5b66185d3592927daabee1cc19e6f6e0ce75988ee20e824b624765fda79",
    "model-00009-of-00018.safetensors": "af3c48cc37af44f3db6ae0579baf019180d48d9c527caa0a1f03ff85813a56d8",
    # 12-08 고침(design 11.2): 언어 몸통 마지막 norm.weight는 16번 조각에 있음. 없으면 prep_text_ckpt.py가 T0에서 실패.
    "model-00016-of-00018.safetensors": "73cb9a1089fb6155cb648609478d6633be8a5c7d9ca5a05bc8925ce8a553cefe",
}
SHA_SMALL = {"tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"}
t = time.time()
if os.path.exists(OUT + "/.h8x_ok") and open(OUT + "/.h8x_ok").read() == REV:
    print(f"T0 몸통 {REPO} revision {REV} 앞 {N}층: 이 VM에서 이미 만듦 ({OUT})", flush=True)
    sys.exit(0)
os.environ["HF_HUB_DISABLE_XET"] = "1"  # v15-H3: Xet 내려받기가 멈춘 적이 있어 끔
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
from huggingface_hub import snapshot_download  # noqa: E402

snapshot_download(REPO, revision=REV, local_dir=RAW, max_workers=8,
                  allow_patterns=list(SHA) + ["config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                                              "merges.txt", "chat_template.jinja", "generation_config.json", "LICENSE"])
print(f"몸통 조각 받음: {REPO} revision {REV} -> {RAW} | {(time.time() - t) / 60:.1f}분 | {subprocess.run(['du', '-sh', RAW], capture_output=True, text=True).stdout.strip()}", flush=True)
procs = {n: subprocess.Popen(["sha256sum", f"{RAW}/{n}"], stdout=subprocess.PIPE, text=True) for n in {**SHA, **SHA_SMALL}}
bad = [(n, g) for n, want in {**SHA, **SHA_SMALL}.items() if (g := procs[n].communicate()[0].split()[0]) != want]
if bad:
    print(f"T0 실패: 조각 sha256이 HF LFS 값과 다릅니다 {bad} == H8 FAIL ==", flush=True)
    sys.exit(1)
print(f"T0 조각 {len(SHA)}개·tokenizer.json sha256 = HF LFS | {(time.time() - t) / 60:.1f}분", flush=True)
rc = subprocess.run([sys.executable, "/content/run/prep_text_ckpt.py", RAW, OUT, str(N)]).returncode
if rc != 0:
    print(f"T0 실패: prep_text_ckpt.py 종료 코드 {rc} == H8 FAIL ==", flush=True)
    sys.exit(1)
subprocess.run(["rm", "-rf", RAW])  # 원본 조각(31.8GB)은 뽑은 뒤 지움(VM 디스크만)
open(OUT + "/.h8x_ok", "w").write(REV)
print(f"T0 몸통 {REPO} revision {REV}: 조각 {len(SHA)}개 sha256 같음, 앞 {N}층 텍스트 몸통 {OUT} 만듦(텐서 md5 대조) | 합 {(time.time() - t) / 60:.1f}분", flush=True)
