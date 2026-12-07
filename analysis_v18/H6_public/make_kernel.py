"""v18-H6 커널 틀 만들기 (design 6.1·6.2). push는 하지 않는다(12-10 00:00 KST 전 금지, push는 expq가 함).

판 A : 받은 공개 노트북을 손대지 않고 우리 비공개 커널로 옮긴다. 메타데이터 id·title·code_file·is_private만 바꾸고
       id_no·docker_image를 뺀다(12-05 QUEUED 교훈). 노트북은 끝에 정리·완료 표시 셀 하나만 붙인다(코드 셀 0개 바꿈).
판 B : A + 우리 H11 판독기. V1 GLM 셀(첫 'V1_ENABLED' 셀) 앞에 셀 셋을 끼운다:
       %%writefile h6_h11.py(make_h11_reader.py 출력), %%writefile h6_mix.py, 실행 셀(커밋 실행 = 검증만, 채점 실행 = 시간 가드 추론 + 섞기).
       dataset_sources에 우리 H11 데이터셋을 더한다.

사용: .venv/bin/python analysis_v18/H6_public/make_kernel.py A|Ap|B [원본 폴더] [출력 폴더]
남의 노트북 코드는 Kaggle 기본 Apache 2.0이고, 출처는 끝 셀 주석과 sources.md에 적는다.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PULL = ROOT / "out/v18/H6/pull"
VARIANTS = {
    "A": dict(src=PULL / "v_lightningv08_0-730-qwen3-8-27b-pb115-54-feature-glm-vote_22", slug="ntl-v18-h6-a", out=HERE / "kernel_A",
              origin="lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote (version 22)"),
    "Ap": dict(src=PULL / "v_kozykappa_0-730-glm-queue-ramp-curly-free-glm-queue_25", slug="ntl-v18-h6-ap", out=HERE / "kernel_Ap",
               origin="kozykappa/0-730-glm-queue-ramp-curly-free-glm-queue (version 25)"),
    "B": dict(src=PULL / "v_lightningv08_0-730-qwen3-8-27b-pb115-54-feature-glm-vote_22", slug="ntl-v18-h6-b", out=HERE / "kernel_B",
              origin="lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote (version 22) + our H11 reader"),
}
OWNER = "blkbeansoymilk"
SOURCE_KEYS = ("dataset_sources", "kernel_sources", "model_sources", "competition_sources")
B_DATASETS = ["blkbeansoymilk/ntl-v15-h11-weights"]   # H11 fold 어댑터 5 · OOF · H11 학습 토크나이저 2 (v16-H7과 같은 비공개 데이터셋)
B_W = 0.10                 # design 6.2: 결과 전 고정 (B0 OOF가 다른 값을 고르면 이 상수만 바꿔 다시 만듦)
B_MAX_FOLDS = 3            # R22: ≥ 12B fold 3
B_STOP_H = 7.3             # H11은 노트북 시작 + 7.3시간 안에 끝낼 fold만 (V1 GLM에 8.8h까지 ≥ 1.5h 남김)

END_CELL = '''# === v18-H6 added cell (not part of the original notebook: {origin}) ===
# Lists /kaggle/working, keeps the submission file and small outputs (<= 200 MB each), deletes other files over 200 MB.
import os as _h6_os
_H6_W = "/kaggle/working"
_H6_FILE_MAX = 200 * 1024 ** 2
_h6_files = []
for _h6_root, _h6_dirs, _h6_fs in _h6_os.walk(_H6_W):
    for _h6_f in _h6_fs:
        _h6_p = _h6_os.path.join(_h6_root, _h6_f)
        try:
            _h6_files.append((_h6_p, _h6_os.lstat(_h6_p).st_size, _h6_os.path.islink(_h6_p)))
        except OSError:
            pass
print("== H6 working files before cleanup: %d files, %.3f GB ==" % (len(_h6_files), sum(s for _, s, _ in _h6_files) / 1024 ** 3))
_h6_subs = [p for p, s, l in _h6_files if _h6_os.path.dirname(p) == _H6_W and _h6_os.path.basename(p).startswith("submission.")]
for _h6_p, _h6_s, _h6_l in _h6_files:
    if _h6_p not in _h6_subs and not _h6_l and _h6_s > _H6_FILE_MAX:
        try:
            _h6_os.remove(_h6_p)
            print("H6 removed %14d %s" % (_h6_s, _h6_os.path.relpath(_h6_p, _H6_W)))
        except OSError as _h6_e:
            print("H6 could not remove", _h6_p, repr(_h6_e))
if _h6_subs:
    import pandas as _h6_pd
    for _h6_p in _h6_subs:
        _h6_df = _h6_pd.read_parquet(_h6_p) if _h6_p.endswith(".parquet") else _h6_pd.read_csv(_h6_p)
        print("H6 submission", _h6_os.path.basename(_h6_p), "shape", _h6_df.shape, "columns", list(_h6_df.columns))
        print(_h6_df.model.value_counts().to_string())
    print("== H6 KERNEL DONE ==")
else:
    print("== H6 FAIL: no submission ==")
'''

B_RUN_CELL = '''# === v18-H6 B (our cell): our H11 reader (Qwen3-14B-Base first 27 layers, our 5-fold LoRA) mixed into the stage-1 final logits ===
# Commit run: check path only (fold 0 adapter on its validation rows vs our saved OOF, test 3 rows). Scoring run: time-guarded folds, then mix.
import glob as _h6_glob, json as _h6_json, os as _h6_os, subprocess as _h6_sp, sys as _h6_sys, time as _h6_time
H6_W = {w!r}
H6_MAX_FOLDS = {max_folds!r}
H6_STOP_H = {stop_h!r}
_h6_t0 = _h6_time.time()
_h6_data = next(r for r in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm') if _h6_os.path.isfile(r + '/train.csv'))
_h6_base = sorted(_h6_glob.glob('/kaggle/input/models/*/qwen-3/transformers/14b-base/*/config.json') + _h6_glob.glob('/kaggle/input/qwen-3/transformers/14b-base/*/config.json'))
_h6_base = _h6_os.path.dirname(_h6_base[0]) if _h6_base else ''
_h6_out = '/kaggle/temp/h6_h11.npz'
_h6_os.makedirs('/kaggle/temp', exist_ok=True)
if FAST_COMMIT:
    _h6_cmd = [_h6_sys.executable, 'h6_h11.py', '--train-csv', _h6_data + '/train.csv', '--test-csv', _h6_data + '/test.csv', '--out', _h6_out,
               '--base', _h6_base, '--max-folds', '1']
else:
    _h6_deadline = NB_T0 + H6_STOP_H * 3600
    _h6_cmd = [_h6_sys.executable, 'h6_h11.py', '--train-csv', _h6_data + '/train.csv', '--test-csv', _h6_data + '/test.csv', '--out', _h6_out,
               '--base', _h6_base, '--max-folds', str(H6_MAX_FOLDS), '--deadline', str(_h6_deadline)]
print('H6 base', _h6_base, '| cmd', ' '.join(_h6_cmd[1:]), flush=True)
_h6_env = dict(_h6_os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
_h6_rc = _h6_sp.run(_h6_cmd, env=_h6_env).returncode
print('H6 h11 exit', _h6_rc, 'in', round(_h6_time.time() - _h6_t0), 's', flush=True)
_h6_rec = dict(rc=_h6_rc, applied=False)
try:
    import h6_mix
    if FAST_COMMIT:
        import numpy as _h6_np
        _h6_z = _h6_np.load(_h6_out)
        _h6_rec.update(status=str(_h6_z['status']), h11=_h6_json.loads(str(_h6_z['rec'])))
    else:
        _h6_rec.update(h6_mix.mix_into_final(FINAL_LOGITS, _h6_out, H6_W, OUT))
except Exception as _h6_e:
    _h6_rec['error'] = repr(_h6_e)[:400]
    print('H6 B mix skipped (A result kept):', repr(_h6_e), flush=True)
print('H6 B record', _h6_json.dumps(_h6_rec, ensure_ascii=False, default=str)[:3000], flush=True)
print('== H6 B DONE ==' if (_h6_rec.get('applied') or FAST_COMMIT) else '== H6 B SKIPPED (A kept) ==', flush=True)
'''


def code_cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def main():
    v = sys.argv[1]
    cfg = dict(VARIANTS[v])
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else cfg["src"]
    dst = Path(sys.argv[3]) if len(sys.argv) > 3 else cfg["out"]
    meta = json.loads((src / "kernel-metadata.json").read_text())
    nb = json.loads((src / meta["code_file"]).read_text())
    new = {k: val for k, val in meta.items() if k not in ("id_no", "docker_image")}
    new.update(id=f"{OWNER}/{cfg['slug']}", title=cfg["slug"], code_file=f"{cfg['slug']}.ipynb", is_private=True,
               enable_internet=False, enable_gpu=True, machine_shape=meta.get("machine_shape") or "NvidiaTeslaT4")
    empties = {}
    for k in SOURCE_KEYS:
        vals = new.get(k) or []
        empties[k] = sum(1 for x in vals if not str(x).strip())
        new[k] = [x for x in vals if str(x).strip()]
    assert not any(empties.values()), f"빈 slug가 있는 원본입니다(철회된 입력): {empties}"
    cells = list(nb["cells"])
    inserted = []
    if v == "B":
        new["dataset_sources"] = new["dataset_sources"] + [d for d in B_DATASETS if d not in new["dataset_sources"]]
        assert any("/14b-base/" in m for m in new["model_sources"]), "Qwen3-14B-Base 모델 입력이 없습니다."
        pos = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "V1_ENABLED" in "".join(c["source"]))
        h11 = (HERE / "h6_h11.py").read_text()
        mix = (HERE / "h6_mix.py").read_text()
        add = [code_cell("%%writefile h6_h11.py\n" + h11), code_cell("%%writefile h6_mix.py\n" + mix),
               code_cell(B_RUN_CELL.format(w=B_W, max_folds=B_MAX_FOLDS, stop_h=B_STOP_H))]
        cells[pos:pos] = add
        inserted = list(range(pos, pos + len(add)))
    cells.append(code_cell(END_CELL.format(origin=cfg["origin"])))
    nb["cells"] = cells
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.ipynb"):
        old.unlink()
    (dst / new["code_file"]).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (dst / "kernel-metadata.json").write_text(json.dumps(new, ensure_ascii=False, indent=2) + "\n")
    src_sha = hashlib.sha256((src / meta["code_file"]).read_bytes()).hexdigest()
    rec = dict(variant=v, origin=cfg["origin"], src=str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src), src_ipynb_sha256=src_sha,
               src_cells=len(nb["cells"]) - 1 - len(inserted), out_cells=len(nb["cells"]), inserted=inserted, dropped_meta=[k for k in ("id_no", "docker_image") if k in meta],
               docker_image_src=meta.get("docker_image"), n_sources={k: len(new[k]) for k in SOURCE_KEYS})
    if v == "B":
        rec.update(B_W=B_W, B_MAX_FOLDS=B_MAX_FOLDS, B_STOP_H=B_STOP_H, h6_h11_md5=hashlib.md5(h11.encode()).hexdigest(), h6_mix_md5=hashlib.md5(mix.encode()).hexdigest())
    (dst / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main()
