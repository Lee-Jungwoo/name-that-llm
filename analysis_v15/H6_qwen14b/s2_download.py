# S2 v15-H6: Qwen/Qwen3-14B-Base 공식 원본 받기 (커밋 sha 고정). 로그 logs/s2_download.log
import time
from huggingface_hub import snapshot_download
REV = "0b0bd3732e2c374d483664439ea334928b65f304"
t = time.time()
p = snapshot_download("Qwen/Qwen3-14B-Base", revision=REV, local_dir="/home/linux/jw/models/Qwen3-14B-Base",
                      allow_patterns=["*.json", "*.safetensors", "tokenizer*", "merges.txt", "vocab.json", "LICENSE*", "README*"])
print("DONE", p, REV, round(time.time() - t, 1), "s", flush=True)
