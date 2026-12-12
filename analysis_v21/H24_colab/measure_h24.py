"""v21-H24 판정: H22 판정 코드(measure_h22.py) 그대로, 결과 json만 out/v21/H24/<카드>에 씀(H22 파일 안 건드림).
  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H24_colab/measure_h24.py <enc_dir> <card> [--with_adk]"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H22_adkgpu'))
import measure_h22 as G  # noqa: E402
G.OUT = ROOT / 'out/v21/H24' / sys.argv[2]; G.OUT.mkdir(parents=True, exist_ok=True)
G.main(sys.argv[1], with_adk='--with_adk' in sys.argv)
