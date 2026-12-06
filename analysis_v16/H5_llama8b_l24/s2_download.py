# v16-H5 S2: meta-llama/Llama-3.1-8B 공식 base를 revision 고정으로 다시 받기 (original/ 제외, pth 안 받음).
# 로그 analysis_v16/H5_llama8b_l24/logs/s2_download.log
import time
from huggingface_hub import snapshot_download
REV = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
t = time.time()
p = snapshot_download("meta-llama/Llama-3.1-8B", revision=REV, local_dir="/home/linux/jw/models/Llama-3.1-8B",
    allow_patterns=["*.json", "*.safetensors", "tokenizer*", "LICENSE*", "USE_POLICY*", "README*"],
    ignore_patterns=["original/*"])
print("DONE", p, REV, round(time.time() - t, 1), "s", flush=True)
