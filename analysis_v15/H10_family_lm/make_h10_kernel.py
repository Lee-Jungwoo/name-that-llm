"""v15-H10: famlm.py 원문과 hf_manifest.json으로 Kaggle 노트북(kernel/ntl-v15-h10-famlm.ipynb)과 kernel-metadata.json을 만듭니다.

출처 대조: model_sources는 허용 목록의 Qwen3-8B-Base 하나, dataset_sources는 우리 계정 둘. 남이 학습한 가중치 없음(assert).
사용: .venv/bin/python -I analysis_v15/H10_family_lm/make_h10_kernel.py
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KD = HERE / "kernel"
KD.mkdir(exist_ok=True)
src = (HERE / "famlm.py").read_text(encoding="utf-8")
man = json.loads((HERE / "hf_manifest.json").read_text(encoding="utf-8"))
# 노트북에는 safetensors 목록만 (크기·sha256)
man_small = {k: dict(revision=v["revision"], files={f: d for f, d in v["files"].items() if f.endswith(".safetensors")}) for k, v in man.items()}
md = ("# v15-H10 가문 공식 오픈 모델 우도 특징 (토큰 값만 계산, 제출 없음)\n\n"
      "GLM-4-9B-0414 · Qwen3-8B-Base · gpt-oss-20b(공식 MXFP4)의 앞 256토큰 토큰별 log p·엔트로피·순위. "
      "train 2,699행 + 대리 6,295행. 설계: analysis_v15/H10_family_lm/design.md")
cells = [
    dict(cell_type="markdown", metadata={}, source=md),
    dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
         source="import json\nMANIFEST = json.loads(r'''" + json.dumps(man_small, ensure_ascii=False) + "''')\n\n" + src),
    dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
         source="try:\n    REPORT = main(manifest=MANIFEST)\nexcept BaseException:\n    traceback.print_exc()\n    print(FAIL, flush=True)\n"),
]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
nbp = KD / "ntl-v15-h10-famlm.ipynb"
nbp.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
meta = {
    "id": "blkbeansoymilk/ntl-v15-h10-famlm", "title": "ntl-v15-h10-famlm", "code_file": nbp.name, "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
    "keywords": ["gpu"],
    "dataset_sources": ["blkbeansoymilk/ntl-h41-proxy", "blkbeansoymilk/ntl-v15-r7-proxy-data"],
    "kernel_sources": [], "competition_sources": ["name-that-llm"],
    "model_sources": ["qwen-lm/qwen-3/Transformers/8b-base/1"],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
    "machine_shape": "NvidiaTeslaT4",
}
allow = json.loads((HERE.parents[1] / "tools/exp_queue/source_allowlist.json").read_text(encoding="utf-8"))
assert all(m in allow["base_models"] for m in [s.rsplit("/", 1)[0] for s in meta["model_sources"]]), "허용 목록 밖 모델"
assert all(d.split("/")[0] in allow["own_accounts"] for d in meta["dataset_sources"]) and not meta["kernel_sources"]
(KD / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"노트북 {nbp} md5 {hashlib.md5(nbp.read_bytes()).hexdigest()} | famlm.py md5 {hashlib.md5(src.encode()).hexdigest()} | 셀 {len(cells)}")
print(json.dumps(meta, ensure_ascii=False))
