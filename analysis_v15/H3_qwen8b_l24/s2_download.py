# S2: Qwen/Qwen3-8B-Base 공식 원본 받기 (커밋 sha 고정). 로그 logs/s2_download.log
import time
from huggingface_hub import snapshot_download
REV = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
t = time.time()
p = snapshot_download("Qwen/Qwen3-8B-Base", revision=REV, local_dir="/home/linux/jw/models/Qwen3-8B-Base",
                      allow_patterns=["*.json", "*.safetensors", "tokenizer*", "merges.txt", "vocab.json", "LICENSE*", "README*"])
print("DONE", p, REV, round(time.time() - t, 1), "s", flush=True)
