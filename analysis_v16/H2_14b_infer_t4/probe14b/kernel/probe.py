import subprocess, time
print("PROBE START", time.strftime("%F %T"), flush=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout, flush=True)
import torch
print("cuda", torch.cuda.is_available(), torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
open("probe.log", "w").write("PROBE DONE\n")
print("PROBE DONE", time.strftime("%F %T"), flush=True)
import os
for root, dirs, files in os.walk("/kaggle/input"):
    if root.count(os.sep) <= 7:
        print("INPUT", root, len(files), "files", flush=True)
