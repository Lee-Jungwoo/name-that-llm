"""v18-H5 학습 커널 폴더 만들기: 스크립트 커널은 파일 하나라 qemb_lib.py를 인라인합니다.
사용: python make_kernel.py <출력 폴더>  (기본 analysis_v18/H5_qemb_native/kernel_emb/build)
push는 하지 않습니다(S1 결정 12-08). push할 때는 expq kaggle 작업 + 출처 대조(우리 계정 데이터셋 + Qwen 공식 모델만).
"""
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else D / "kernel_emb/build"
out.mkdir(parents=True, exist_ok=True)
lib = (D / "qemb_lib.py").read_text(encoding="utf-8")
src = (D / "kernel_emb/ntl-v18-h5-qemb-emb.py").read_text(encoding="utf-8")
line = [x for x in src.splitlines() if x.startswith("import qemb_lib as Q")]
assert len(line) == 1, line
inline = ("import types as _types\nQ = _types.ModuleType('qemb_lib')\nexec(compile(" + repr(lib) + ", 'qemb_lib.py', 'exec'), Q.__dict__)\n"
          "sys.modules['qemb_lib'] = Q\n")
(out / "ntl-v18-h5-qemb-emb.py").write_text(src.replace(line[0], inline), encoding="utf-8")
meta = {
    "id": "blkbeansoymilk/ntl-v18-h5-qemb-emb",
    "title": "ntl-v18-h5-qemb-emb",
    "code_file": "ntl-v18-h5-qemb-emb.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": ["gpu"],
    "dataset_sources": ["blkbeansoymilk/ntl-open-pool-20261118"],
    "kernel_sources": [],
    "competition_sources": ["name-that-llm"],
    "model_sources": ["qwen-lm/qwen-3-embedding/Transformers/8b/1"],
    "machine_shape": "NvidiaTeslaT4",
}
json.dump(meta, open(out / "kernel-metadata.json", "w"), indent=2)
# 출처 대조: 우리 계정 데이터셋, Qwen 공식 모델만
assert all(s.startswith("blkbeansoymilk/") for s in meta["dataset_sources"]) and not meta["kernel_sources"]
assert all(s.startswith("qwen-lm/") for s in meta["model_sources"])
print(f"커널 폴더 {out}: {len(src.splitlines())}줄 + lib {len(lib.splitlines())}줄 인라인, 출처 대조 통과")
