"""v21-H41: build kernel_Avkir (whole copy of kirilltym V27) and kernel_Avkir31 (V31), and their expq requests (no network, no push).

Sources = `kaggle kernels pull -m kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets`, Apache 2.0 (notebook's last markdown cell):
  src/     V27 "GLM, Kimi and ATLAS on close calls", run 381952214, 12-12 21:18 UTC (12-13 06:18 KST), 35 inputs, sha256 3394f032…
  src_v31/ V31 "GLM family calibration from V30", run 381967601, 12-12 22:19 UTC (12-13 07:19 KST), 25 inputs (Kimi · ATLAS dropped)

Same rule as analysis_v20/H19_av734/make_av734.py, applied to a notebook that has no Open Pool:
  1. Open Pool: kirilltym attaches no pool and no code cell reads ntl_open_pool.parquet (check_avkir P1/P2). There is no
     pool slot to pin to our version 20, so no slug rename and no assert cell are needed. Every cell stays byte-for-byte.
  2. kernel-metadata.json: our id / title / code_file, is_private true; docker_image and id_no dropped. Sources (35 inputs:
     competition 1 + datasets 13 + notebook 1 + models 20) are kept exactly, including the pinned model versions (Kimi p7 = 2).
  3. ipynb metadata.kaggle trimmed to the 5-key block (spec_v21 addendum 2): accelerator nvidiaTeslaT4, isInternetEnabled false,
     language python, sourceType notebook, isGpuEnabled true (the source had isGpuEnabled false + dockerImageVersionId + dataSources).
The request is written but NOT queued: push / commit / submit wait for S1 (R64: public LB of V27 >= 0.736 must be visible first).

Use: .venv/bin/python -I analysis_v21/H41_kirilltym/make_avkir.py   (log: logs/make_avkir.log via tee)
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

OWNER = "blkbeansoymilk"
SRC_ID = "kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets"
VARIANTS = {
    "Avkir": dict(src=HERE / "src", sha256="3394f032e0d6204b6afaf661b11f94a885209cb9bf3490c1fd2b11133c9de960", version=27, run=381952214,
                  slug="ntl-v21-h41-avkir", n_inputs=35, job="v21_h41_avkir",
                  title="v21-H41 Avkir: kirilltym V27(IceFire Ember + GLM INT4 + Kimi INT3 + ATLAS 4B 결투, 입력 35) 통째 사본, "
                        "셀 바이트 그대로(pool 입력 없음), 메타만 우리 것. FAST_COMMIT 짧은 경로(예시 3행 id·길이·해시), hard 0.5h, T4×2. "
                        "push·제출은 S1(R64: V27 공개 LB ≥ 0.736 확인 뒤)"),
    "Avkir31": dict(src=HERE / "src_v31", sha256="759537ed413241a262d600b8c8bea80b6cb3373cd28c91ecbb3c232b4cda305b", version=31, run=381967601,
                    slug="ntl-v21-h41-avkir31", n_inputs=25, job="v21_h41_avkir31",
                    title="v21-H41 Avkir31: kirilltym V31(V26 INT4 GLM + DP + GLM 공통 offset 0.50, Kimi·ATLAS 뺌, 입력 25) 통째 사본, "
                          "셀 바이트 그대로(pool 입력 없음), 메타만 우리 것. FAST_COMMIT 짧은 경로, hard 0.5h, T4×2. "
                          "push·제출은 S1(R64: V31 공개 LB ≥ 0.736 확인 뒤)"),
}
KAGGLE_META = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}
REQUESTER = dict(requester_name="T1 v21-H41", requester_dispatch="ctx_0271051d399b")
DONE = "Public example only. Three placeholders check the file format."
FAIL = "Traceback (most recent call last)"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build(v, cfg):
    SRC, SLUG = cfg["src"], cfg["slug"]
    meta_s = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta_s["id"] == SRC_ID, meta_s["id"]
    nb_bytes = (SRC / meta_s["code_file"]).read_bytes()
    assert sha(nb_bytes) == cfg["sha256"], sha(nb_bytes)
    nb = json.loads(nb_bytes)
    old_kaggle = nb["metadata"].get("kaggle", {})
    nb["metadata"]["kaggle"] = dict(KAGGLE_META)
    meta = dict(meta_s)
    meta.update(id=f"{OWNER}/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", is_private=True)
    meta.pop("docker_image", None)
    meta.pop("id_no", None)
    d = HERE / f"kernel_{v}"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n_in = 1 + len(meta["dataset_sources"]) + len(meta["kernel_sources"]) + len(meta["model_sources"])
    assert n_in == cfg["n_inputs"], n_in
    rec = dict(variant=v, slug=meta["id"], base=str(SRC.relative_to(ROOT)), base_id=SRC_ID, base_version=cfg["version"], base_run=cfg["run"],
               base_ipynb_sha256=cfg["sha256"], cells=len(nb["cells"]), ipynb_sha256=sha(text.encode()),
               kaggle_meta_dropped=sorted(set(old_kaggle) - set(KAGGLE_META)), kaggle_meta_isGpuEnabled_src=old_kaggle.get("isGpuEnabled"),
               pool="none (no pool input, no pool read)", n_inputs=n_in, license="Apache-2.0 (notebook); each input keeps its own license")
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    r = dict(REQUESTER, kind="kaggle_kernel", title=cfg["title"], job_id=cfg["job"], kernel_dir=f"analysis_v21/H41_kirilltym/kernel_{v}",
             download_dir=f"out/v21/H41/kernel_out_{v}", outputs=[f"out/v21/H41/kernel_out_{v}/submission.parquet"],
             done_marker=DONE, fail_marker=FAIL, timeout_h=0.5)
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / f"req/{v.lower()}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errs, _ = expq.validate(r, expq.Config(repo_root=str(ROOT)))
    print(json.dumps(rec, ensure_ascii=False))
    print(f"{v} expq.validate errors: {errs}")
    return not errs


def main():
    ok = all([build(v, cfg) for v, cfg in VARIANTS.items()])
    print("== MAKE AVKIR " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
