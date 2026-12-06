#!/usr/bin/env bash
# v16-H7: 공용 CPU torch venv를 다시 만듭니다 (옛 out/v11/H4/smoke/venv가 12-07 02:0x쯤 폴더째 없어짐). S1 msg_73970194b7a8: 삭제 규칙에 안 걸리게
# out/venv_torch/venv에 만들고 README.txt를 두며, 옛 경로 out/v11/H4/smoke/venv는 그곳을 가리키는 심볼릭 링크로 둡니다.
# 판: torch 2.15.0(CPU), transformers 5.24.1 = 지난 smoke 로그의 판. 나머지는 공유 .venv와 같은 판. 그 경로에 이미 무엇이 있으면 건드리지 않고 멈춤.
set -euo pipefail
cd "$(dirname "$0")/../.."
V=out/venv_torch/venv
OLD=out/v11/H4/smoke/venv
df -h /home | tail -1
echo "### $(date '+%F %T') smoke venv 다시 만들기 시작"
mkdir -p out/venv_torch
exec 9>out/venv_torch/.build.lock; flock -n 9 || { echo "== VENV 실패 == 다른 만들기가 도는 중"; exit 1; }
[ -e "$V" ] && { echo "== VENV 실패 == $V가 이미 있음 (건드리지 않음)"; exit 1; }
[ -e "$OLD" ] && { echo "== VENV 실패 == $OLD가 이미 있음 (건드리지 않음)"; exit 1; }
mkdir -p out/venv_torch
echo "공용 torch venv(CPU, torch 2.15.0 + transformers 5.24.1), 지우지 말 것(S1 12-07). 옛 경로 out/v11/H4/smoke/venv는 여기를 가리키는 심볼릭 링크. 만든 스크립트 analysis_v16/H7_ens14b/rebuild_smoke_venv.sh" > out/venv_torch/README.txt
python3.12 -m venv "$V"
"$V/bin/python" -m pip install -q --upgrade pip
"$V/bin/python" -m pip install -q "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu || "$V/bin/python" -m pip install -q "torch==2.15.0"
"$V/bin/python" -m pip install -q "transformers==5.24.1" safetensors tokenizers sentencepiece "numpy==2.5.5" "pandas==3.1.1" "scipy==1.18.1" "scikit-learn==1.9.1" \
  "pyarrow==26.0.1" "matplotlib==3.11.2" "protobuf==7.36.2" "tqdm==4.70.1"
"$V/bin/python" -I -c "import torch, transformers, pandas, numpy, sklearn, scipy, pyarrow, sentencepiece, matplotlib; import pandas.io.formats.csvs; print('torch', torch.__version__, 'transformers', transformers.__version__, 'pandas', pandas.__version__, 'numpy', numpy.__version__)"
"$V/bin/python" -m pip freeze > out/v16/H7/smoke_venv_freeze.txt
du -sh "$V"
ln -s "$(pwd)/$V" "$OLD"
ls -la "$OLD"
"$OLD/bin/python" -I -c "import torch; print('옛 경로 링크로 torch', torch.__version__)"
echo "### smoke venv 다시 만듦"
