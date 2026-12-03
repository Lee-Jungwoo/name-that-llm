# S2: meta-llama/Llama-3.1-8B 공식 base 받기 (original/ 제외). 로그 logs/s2_download.log
import time, sys
from huggingface_hub import snapshot_download
t=time.time()
p = snapshot_download("meta-llama/Llama-3.1-8B", local_dir="/home/linux/jw/models/Llama-3.1-8B",
    allow_patterns=["*.json","*.safetensors","tokenizer*","LICENSE*","USE_POLICY*","README*"],
    ignore_patterns=["original/*"])
print("DONE", p, round(time.time()-t,1), "s", flush=True)
