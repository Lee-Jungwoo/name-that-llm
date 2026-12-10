"""CPU smoke 실행기: accelerate가 없는 CPU에서 device_map 인자만 떼고 probe_v5.py를 그대로 돌린다(GPU 커널에는 안 씀)."""
import runpy, sys
import transformers
_orig = transformers.AutoModel.from_pretrained
transformers.AutoModel.from_pretrained = lambda *a, **k: _orig(*a, **{x: v for x, v in k.items() if x != 'device_map'})
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
