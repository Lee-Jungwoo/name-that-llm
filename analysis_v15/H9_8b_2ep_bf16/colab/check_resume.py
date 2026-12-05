"""v15-H9 이어 하기 전 확인(S4가 세션을 닫기 전에 부름): 받아 둔 Stage 1 체크포인트의 스텝이 VM 로그의 마지막 "체크포인트 저장" 스텝과 같은지.
사용: <python> check_resume.py <out/v15/H9> <H9_<VM_START>.log>
출력 끝 줄: "RESUME OK ..." 또는 "RESUME WAIT ..."(아직 못 받음, 잠시 뒤 다시) 또는 "RESUME NONE ..."(Stage 1이 끝나 체크포인트가 필요 없음).
"""
import re, sys
from pathlib import Path

import torch

D, log = Path(sys.argv[1]), Path(sys.argv[2]).read_text(errors="replace")
saved = [int(a) for a in re.findall(r"^\[stage1\] 체크포인트 저장: (\d+)/\d+ 스텝", log, re.M)]
done = (D / "ntl_lora_v15h9_stage1.pt").exists() or re.search(r"^Stage 1 가중치 저장:|^T4 Stage 1 \(H9_STOP_AFTER_EP1\)", log, re.M)
ck = D / "ntl_lora_v15h9_stage1_ckpt.pt"
step = torch.load(ck, map_location="cpu", weights_only=False)["step"] if ck.exists() else None
pts = sorted(p.name for p in D.glob("ntl_lora_v15h9_fold*_s42.pt"))
print(f"로그 마지막 체크포인트 저장 {saved[-1] if saved else None} | 받은 체크포인트 스텝 {step} | Stage 1 끝 {bool(done)} "
      f"(Stage 1 가중치 받음 {(D / 'ntl_lora_v15h9_stage1.pt').exists()}) | 받은 fold 어댑터 {pts}")
if done and not (D / "ntl_lora_v15h9_stage1.pt").exists():
    print("RESUME WAIT Stage 1 가중치를 아직 못 받음")
elif done:
    print("RESUME NONE Stage 1 끝(체크포인트 필요 없음). fold 어댑터·조각만 확인")
elif saved and step == saved[-1]:
    print(f"RESUME OK 스텝 {step}")
else:
    print(f"RESUME WAIT 받은 체크포인트 {step} != 로그 {saved[-1] if saved else None}")
