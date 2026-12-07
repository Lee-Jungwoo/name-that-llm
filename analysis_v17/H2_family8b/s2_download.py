# v17-H2 S2: allenai/OLMo-2-1124-7B 공식 base를 revision 고정으로 받기 (safetensors·config·tokenizer·README(라이선스 표기)만).
# 저장소에 LICENSE 파일은 없음(HF 카드 license: apache-2.0). Instruct·SFT·DPO·GGUF 안 받음.
# 로그 analysis_v17/H2_family8b/logs/s2_download.log
import time
from huggingface_hub import snapshot_download
REV = "7df9a82518afdecae4e8c026b27adccc8c1f0032"
t = time.time()
p = snapshot_download("allenai/OLMo-2-1124-7B", revision=REV, local_dir="/home/linux/jw/models/OLMo-2-1124-7B",
    allow_patterns=["config.json", "model.safetensors.index.json", "*.safetensors", "tokenizer*", "special_tokens_map.json",
                    "vocab.json", "merges.txt", "LICENSE*", "README*"])
print("DONE", p, REV, round(time.time() - t, 1), "s", flush=True)
