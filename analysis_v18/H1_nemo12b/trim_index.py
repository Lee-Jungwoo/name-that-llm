"""실험 v18-H1 (design.md 2·6장): Kaggle 데이터셋용 줄인 safetensors index.
앞 keep층(0 ~ keep-1)·임베딩만 남기고 층 keep~·norm·lm_head 키를 index에서 뺍니다. 남은 키가 하나도 없는 조각 파일 이름을 알려 줍니다(데이터셋에 넣지 않음).
원본 index는 고치지 않고 <index>.orig로 복사해 둡니다(이미 있으면 그대로). 파일 바이트(safetensors)는 건드리지 않습니다.
사용: <python> trim_index.py <모델 폴더> [keep=27]   -> 표준 출력 끝 줄 "TRIM OK 남은 키 N / 뺀 키 M / 필요 조각 [...] / 안 쓰는 조각 [...]"
"""
import json
import re
import shutil
import sys
from pathlib import Path


def trim(model_dir, keep=27):
    d = Path(model_dir)
    idx, orig = d / "model.safetensors.index.json", d / "model.safetensors.index.json.orig"
    if not orig.exists():
        shutil.copy(idx, orig)
    j = json.loads(orig.read_text())
    wm = j["weight_map"]

    def want(k):
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", k)
        if m:
            return int(m.group(1)) < keep
        return "embed_tokens" in k

    kept = {k: v for k, v in wm.items() if want(k)}
    files_all = sorted(set(wm.values()))
    files_need = sorted(set(kept.values()))
    out = dict(j, weight_map=kept)
    out["metadata"] = dict(j.get("metadata", {}), v18h1_trim=f"앞 {keep}층·임베딩만 (원본 {orig.name})")
    idx.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return dict(kept=len(kept), dropped=len(wm) - len(kept), need=files_need, unused=[f for f in files_all if f not in files_need])


if __name__ == "__main__":
    r = trim(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 27)
    print(f"TRIM OK 남은 키 {r['kept']} / 뺀 키 {r['dropped']} / 필요 조각 {r['need']} / 안 쓰는 조각 {r['unused']}")
