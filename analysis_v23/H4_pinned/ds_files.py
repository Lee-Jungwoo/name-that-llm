"""v23-H4: full file list (name, size) of a dataset version via Kaggle API (paged). Args: owner/slug/version ... -> out/v23/H4/files_<slug>_v<n>.tsv"""
import sys
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi
OUT = Path(__file__).resolve().parents[2] / "out/v23/H4"
api = KaggleApi(); api.authenticate()
for ref in sys.argv[1:]:
    o, s, v = ref.split("/"); rows = []; tok = None
    while True:
        r = api.dataset_list_files(f"{o}/{s}/{v}", page_token=tok, page_size=200)
        rows += [(f.name, f.total_bytes if hasattr(f, "total_bytes") else f.size) for f in r.files]
        tok = r.next_page_token
        if not tok: break
    (OUT / f"files_{s}_v{v}.tsv").write_text("".join(f"{n}\t{b}\n" for n, b in sorted(rows)))
    print(ref, len(rows), "files")
