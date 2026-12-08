"""v18-H7 C′ 커널 틀 (design.md 4.2). push는 하지 않는다(12-10 00:00 KST 전 금지, push는 expq가 함).

C′ = A(lightningv08 V22) − q25_14 − DeBERTa + 우리 H11 fold k (w 2.0 = 뺀 두 칸의 가중 합).
A에서 바꾸는 것:
  1) 셀 22(%%writefile infer.py): 판독기 종류 'ext' 하나를 더함(h7_ext.ext_lp로 npz를 읽어 LP 한 칸). 다른 줄은 그대로.
  2) 셀 25(MODELS·infer 실행): q25_14·deb 두 칸을 빼고 {"name": "h11", "type": "ext", ..., "w": 2.0} 한 칸을 넣음. 다른 줄은 그대로.
  3) 셀 25 바로 앞에 셀 셋: %%writefile h6_h11.py(v18-H6 그대로), %%writefile h7_ext.py, 실행 셀(H11 fold k → /kaggle/temp/h6_h11.npz).
  4) 끝에 v18-H6 정리·완료 표시 셀(H6 END_CELL 그대로), dataset_sources에 우리 H11 데이터셋.
k는 design 4.2 시간 규칙의 셈값(result.md 2장): CP_FOLDS = 1. H11 실행이 실패하거나 fold 0개면 infer.py가 h11 칸을 MEMBER FAILED로
넘기고(= A − q25_14 − DeBERTa, "C′ 퇴화") 실행 셀 기록에 "C′ DEGENERATE"를 남긴다 → 제출하지 않음(design 4.2).

사용: .venv/bin/python analysis_v18/H7_beyond73/make_kernel_cp.py [원본 폴더] [출력 폴더]
남의 노트북 코드는 Kaggle 기본 Apache 2.0이고, 출처는 끝 셀 주석과 v18-H6 sources.md에 적는다.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H6 = ROOT / "analysis_v18/H6_public"
sys.path.insert(0, str(H6))
import make_kernel as mk  # noqa: E402  (v18-H6: END_CELL, code_cell, OWNER, SOURCE_KEYS, B_DATASETS)

SRC = ROOT / "out/v18/H6/pull/v_lightningv08_0-730-qwen3-8-27b-pb115-54-feature-glm-vote_22"
OUT = HERE / "kernel_Cp"
SLUG = "ntl-v18-h7-cp"
ORIGIN = "lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote (version 22), q25_14 + DeBERTa replaced by our H11 reader"

CP_W = 2.0          # design 4.2: 뺀 두 칸(q25_14 w 1.0 + DeBERTa w 1.0)의 가중 합
CP_FOLDS = 1        # design 4.2 시간 규칙 셈값 (result.md 2장)
CP_STOP_H = 1.5     # H11은 노트북 시작 + 1.5시간 안에 끝낼 fold만 (Stage 1 끝이 A보다 0.25h 넘게 늦지 않게; 넘으면 fold 0개 → 퇴화)
EXT_PATH = "/kaggle/temp/h6_h11.npz"

INFER_ANCHOR = "RUNNERS = {'l24': run_l24, 'enc': run_enc}"
INFER_NEW = '''def run_ext(spec):
    # v18-H7 C′ (ours): one reader member read from an npz written before this script (our H11), same form as an l24 member: log_softmax x w
    log('ext', spec['name'])
    import h7_ext
    LP[spec['name']] = h7_ext.ext_lp(spec['path'], test['id'].astype(str).tolist(), LABELS, spec.get('w', 1.0), log=log)


RUNNERS = {'l24': run_l24, 'enc': run_enc, 'ext': run_ext}'''

MODELS_OLD = '''        {"name": "q25_14", "type": "l24", "path": B25_14, "adapters": [Q25_14], "keep": Q25_14C['keep'], "layers": Q25_14C['layers'], "w": 1.0, "bs": 8,
         "max_len": Q25_14C['max_len'], "twin": 0.35, "no_final_norm": True, "eos_id": Q25_14C['eos_id']},
        {"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},
'''
MODELS_NEW = '''        {"name": "h11", "type": "ext", "path": %r, "w": %r},   # v18-H7 C′ (ours): q25_14 (w 1.0) + deb (w 1.0) replaced by our H11
''' % (EXT_PATH, CP_W)

RUN_CELL = '''# === v18-H7 C′ (our cell): our H11 reader (Qwen3-14B-Base first 27 layers, our 5-fold LoRA), written for infer.py's 'ext' member ===
# Commit run: check path only (fold 0 adapter on its validation rows vs our saved OOF, test 3 rows) + ext loader on the 3 rows.
# Scoring run: fold 0 .. CP_FOLDS-1 that finish by NB_T0 + CP_STOP_H hours. Fails -> infer.py drops the h11 member (C′ degenerate, not submitted).
import glob as _h7_glob, json as _h7_json, os as _h7_os, subprocess as _h7_sp, sys as _h7_sys, time as _h7_time
CP_FOLDS = {folds!r}
CP_STOP_H = {stop_h!r}
CP_W = {w!r}
_h7_t0 = _h7_time.time()
_h7_data = next(r for r in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm') if _h7_os.path.isfile(r + '/train.csv'))
_h7_base = sorted(_h7_glob.glob('/kaggle/input/models/*/qwen-3/transformers/14b-base/*/config.json') + _h7_glob.glob('/kaggle/input/qwen-3/transformers/14b-base/*/config.json'))
_h7_base = _h7_os.path.dirname(_h7_base[0]) if _h7_base else ''
_h7_out = {ext!r}
_h7_os.makedirs('/kaggle/temp', exist_ok=True)
_h7_cmd = [_h7_sys.executable, 'h6_h11.py', '--train-csv', _h7_data + '/train.csv', '--test-csv', _h7_data + '/test.csv', '--out', _h7_out, '--base', _h7_base]
_h7_cmd += ['--max-folds', '1'] if FAST_COMMIT else ['--max-folds', str(CP_FOLDS), '--deadline', str(NB_T0 + CP_STOP_H * 3600)]
print('H7 C′ base', _h7_base, '| cmd', ' '.join(_h7_cmd[1:]), flush=True)
_h7_rc = _h7_sp.run(_h7_cmd, env=dict(_h7_os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')).returncode
_h7_rec = dict(rc=_h7_rc, s=round(_h7_time.time() - _h7_t0), started_h=None if FAST_COMMIT else round((_h7_t0 - NB_T0) / 3600, 3))
try:
    import numpy as _h7_np, pandas as _h7_pd
    _h7_z = _h7_np.load(_h7_out)
    _h7_rec.update(status=str(_h7_z['status']), h11=_h7_json.loads(str(_h7_z['rec'])))
    if str(_h7_z['status']) == 'ok':
        _h7_sys.path.insert(0, _h7_os.getcwd())
        import h7_ext
        _h7_ids = _h7_pd.read_csv(_h7_data + '/test.csv').id.astype(str).tolist()
        _h7_lab = sorted(_h7_pd.read_csv(_h7_data + '/train.csv', usecols=['model']).model.unique())
        _h7_lp = h7_ext.ext_lp(_h7_out, _h7_ids, _h7_lab, CP_W)
        _h7_rec.update(ext_rows=int(len(_h7_lp)), ext_ok=bool(_h7_np.isfinite(_h7_lp).all()), folds=[int(v) for v in _h7_z['folds']])
except Exception as _h7_e:
    _h7_rec['error'] = repr(_h7_e)[:400]
print('H7 C′ record', _h7_json.dumps(_h7_rec, ensure_ascii=False, default=str)[:3000], flush=True)
print('== H7 CP H11 READY ==' if _h7_rec.get('ext_ok') else '== H7 CP DEGENERATE (h11 member will be dropped; do not submit) ==', flush=True)
'''


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    meta = json.loads((src / "kernel-metadata.json").read_text())
    nb = json.loads((src / meta["code_file"]).read_text())
    new = {k: v for k, v in meta.items() if k not in ("id_no", "docker_image")}
    new.update(id=f"{mk.OWNER}/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", is_private=True,
               enable_internet=False, enable_gpu=True, machine_shape=meta.get("machine_shape") or "NvidiaTeslaT4")
    for k in mk.SOURCE_KEYS:
        vals = new.get(k) or []
        assert all(str(x).strip() for x in vals), f"빈 slug: {k}"
        new[k] = list(vals)
    new["dataset_sources"] = new["dataset_sources"] + [d for d in mk.B_DATASETS if d not in new["dataset_sources"]]
    assert any("/14b-base/" in m for m in new["model_sources"]), "Qwen3-14B-Base 모델 입력이 없습니다."
    cells = list(nb["cells"])
    src_of = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]  # noqa: E731
    i_inf = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and src_of(c).startswith("%%writefile infer.py")]
    i_mod = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "MODELS = [" in src_of(c) and "'infer.py'" in src_of(c)]
    assert len(i_inf) == 1 and len(i_mod) == 1, (i_inf, i_mod)
    i_inf, i_mod = i_inf[0], i_mod[0]
    s_inf, s_mod = src_of(cells[i_inf]), src_of(cells[i_mod])
    assert s_inf.count(INFER_ANCHOR) == 1 and s_mod.count(MODELS_OLD) == 1, "원본 판이 다릅니다(고칠 자리 없음)."
    cells[i_inf] = mk.code_cell(s_inf.replace(INFER_ANCHOR, INFER_NEW))
    cells[i_mod] = mk.code_cell(s_mod.replace(MODELS_OLD, MODELS_NEW))
    h11 = (H6 / "h6_h11.py").read_text()
    ext = (HERE / "h7_ext.py").read_text()
    add = [mk.code_cell("%%writefile h6_h11.py\n" + h11), mk.code_cell("%%writefile h7_ext.py\n" + ext),
           mk.code_cell(RUN_CELL.format(folds=CP_FOLDS, stop_h=CP_STOP_H, w=CP_W, ext=EXT_PATH))]
    cells[i_mod:i_mod] = add
    inserted = list(range(i_mod, i_mod + len(add)))
    cells.append(mk.code_cell(mk.END_CELL.format(origin=ORIGIN)))
    nb["cells"] = cells
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.ipynb"):
        old.unlink()
    (dst / new["code_file"]).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (dst / "kernel-metadata.json").write_text(json.dumps(new, ensure_ascii=False, indent=2) + "\n")
    rec = dict(variant="Cp", origin=ORIGIN, src=str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
               src_ipynb_sha256=hashlib.sha256((src / meta["code_file"]).read_bytes()).hexdigest(),
               changed_src_cells=[i_inf, i_mod], inserted=inserted, out_cells=len(cells), CP_W=CP_W, CP_FOLDS=CP_FOLDS, CP_STOP_H=CP_STOP_H,
               h6_h11_md5=hashlib.md5(h11.encode()).hexdigest(), h7_ext_md5=hashlib.md5(ext.encode()).hexdigest(),
               dropped_meta=[k for k in ("id_no", "docker_image") if k in meta], n_sources={k: len(new[k]) for k in mk.SOURCE_KEYS})
    (dst / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main()
