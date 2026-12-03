"""v14-H39 복사본 만들기 (design 4.1).

받은 공개 노트북(out/v14/H39/pull/<R>/)을 손대지 않고 우리 비공개 커널 폴더(out/v14/H39/kernel/)로 옮긴다.
- kernel-metadata.json: id, title, code_file, is_private 만 바꾼다. id_no(원본 커널의 숫자 id)는 원본 커널을
  가리키므로 뺀다. 빈 문자열 입력 항목만 뺄 수 있다(뺀 것은 출력에 적는다). 나머지(입력·가속기·인터넷·
  machine_shape·docker_image)는 원본 그대로.
- 노트북: 앞 셀은 그대로 두고 맨 끝에 셀 하나(H39 정리·완료 표시)만 붙인다.

사용: .venv/bin/python -I analysis_v14/H39_top_rerun/make_copy.py <원본 폴더> <출력 폴더>
남의 노트북 원문은 out/ 아래에만 둔다(커밋하지 않음).
"""
import json
import sys
from pathlib import Path

NEW_ID = "blkbeansoymilk/ntl-v14-h39-rerun"
NEW_TITLE = "ntl-v14-h39-rerun"
NEW_CODE = "ntl-v14-h39-rerun.ipynb"
SOURCE_KEYS = ("dataset_sources", "kernel_sources", "model_sources", "competition_sources")

ADDED_CELL = '''# === v14-H39 added cell (not part of the original notebook) ===
# Lists /kaggle/working, keeps the submission file and small outputs (<= 200 MB each),
# deletes other files over 200 MB (server disk protection; predictions are already written).
import os as _h39_os
_H39_W = "/kaggle/working"
_H39_FILE_MAX = 200 * 1024 ** 2
_h39_files = []
for _h39_root, _h39_dirs, _h39_fs in _h39_os.walk(_H39_W):
    for _h39_f in _h39_fs:
        _h39_p = _h39_os.path.join(_h39_root, _h39_f)
        try:
            _h39_files.append((_h39_p, _h39_os.lstat(_h39_p).st_size, _h39_os.path.islink(_h39_p)))
        except OSError:
            pass
print("== H39 working files before cleanup: %d files, %.3f GB ==" % (
    len(_h39_files), sum(s for _, s, _ in _h39_files) / 1024 ** 3))
for _h39_p, _h39_s, _h39_l in sorted(_h39_files):
    print("%14d %s %s" % (_h39_s, "L" if _h39_l else "-", _h39_os.path.relpath(_h39_p, _H39_W)))
_h39_subs = [p for p, s, l in _h39_files
             if _h39_os.path.dirname(p) == _H39_W and _h39_os.path.basename(p).startswith("submission.")]
_h39_removed = []
for _h39_p, _h39_s, _h39_l in _h39_files:
    if _h39_p in _h39_subs or _h39_l:
        continue
    if _h39_s > _H39_FILE_MAX:
        try:
            _h39_os.remove(_h39_p)
            _h39_removed.append((_h39_p, _h39_s))
        except OSError as _h39_e:
            print("H39 could not remove", _h39_p, repr(_h39_e))
for _h39_p, _h39_s in _h39_removed:
    print("H39 removed %14d %s" % (_h39_s, _h39_os.path.relpath(_h39_p, _H39_W)))
_h39_left = sum(s for p, s, l in _h39_files if (p, s) not in _h39_removed and not l)
print("== H39 kept total: %.3f GB (target <= 2 GB) ==" % (_h39_left / 1024 ** 3))
if _h39_subs:
    for _h39_p in _h39_subs:
        try:
            import pandas as _h39_pd
            _h39_df = (_h39_pd.read_parquet(_h39_p) if _h39_p.endswith(".parquet") else _h39_pd.read_csv(_h39_p))
            print("H39 submission", _h39_os.path.basename(_h39_p), "shape", _h39_df.shape, "columns", list(_h39_df.columns))
            print(_h39_df.head(10).to_string())
        except Exception as _h39_e:
            print("H39 submission read problem:", repr(_h39_e))
    print("== H39 RERUN DONE ==")
else:
    print("== H39 FAIL: no submission ==")
'''


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    meta = json.loads((src / "kernel-metadata.json").read_text())
    nb_text = (src / meta["code_file"]).read_text()
    nb = json.loads(nb_text)

    new = dict(meta)
    dropped = {}
    if "id_no" in new:
        dropped["id_no"] = new.pop("id_no")
    new["id"] = NEW_ID
    new["title"] = NEW_TITLE
    new["code_file"] = NEW_CODE
    new["is_private"] = True
    empties = {}
    for k in SOURCE_KEYS:
        if k in new:
            vals = new[k]
            empties[k] = sum(1 for v in vals if not str(v).strip())
            new[k] = [v for v in vals if str(v).strip()]

    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": ADDED_CELL.splitlines(keepends=True),
    })
    dst.mkdir(parents=True, exist_ok=True)
    (dst / NEW_CODE).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (dst / "kernel-metadata.json").write_text(json.dumps(new, ensure_ascii=False, indent=2) + "\n")
    print(f"원본: {meta['id']} ({meta['code_file']}) -> {dst}/{NEW_CODE}")
    print(f"뺀 메타데이터 키: {sorted(dropped)} (id_no={dropped.get('id_no')})")
    print(f"뺀 빈 문자열 입력 수: {empties}")
    print(f"셀 수: 원본 {len(nb['cells']) - 1} -> 복사본 {len(nb['cells'])} (끝 셀 1개 추가)")


if __name__ == "__main__":
    main()
