#!/usr/bin/env bash
# v15-H3s(b″): 우리가 학습한 H9(8B L18A bf16 2 epoch, Colab, v15-H9) fold 어댑터 5개와 OOF npz를
# 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v15-h9-weights로 올립니다 (expq cpu 작업, 저장소 루트에서). 남이 학습한 가중치는 없습니다.
# 올리기 전 점검: 어댑터 키 집합·cfg·라벨 = H3m seed 42 fold 0 어댑터(커널이 같은 판독기 셀로 읽음), seed 42·fold k, OOF 키·모양·ids·fold = H3m OOF.
# 임시 폴더 out/v15/H3s/h9ds는 하드 링크라 디스크를 더 쓰지 않습니다. 판정 입력이 생긴 뒤 지웁니다(result.md 삭제함).
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC=${H9_DIR:-out/v15/H9}
DIR=out/v15/H3s/h9ds
ID=blkbeansoymilk/ntl-v15-h9-weights
K=.venv/bin/kaggle
echo "### $(date '+%F %T') H3s H9 데이터셋 올리기 시작 ($(git rev-parse --short HEAD)) 원본 $SRC"
out/v11/H4/smoke/venv/bin/python -I - "$SRC" <<'PY'
import sys, numpy as np, torch
src = sys.argv[1]
ref = torch.load("out/v15/H3/run_main/ntl_lora_v15h3_fold0_s42.pt", map_location="cpu", weights_only=True, mmap=True)
KEYS = ("struct", "echo_input", "echo_sep", "keep_layers", "depths", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id", "lora_pool_mode")
for k in range(5):
    ck = torch.load(f"{src}/ntl_lora_v15h9_fold{k}_s42.pt", map_location="cpu", weights_only=True, mmap=True)
    n = sum(v.numel() for v in ck["state"].values())
    bad = [v for v in ck["state"].values() if v.is_floating_point() and not torch.isfinite(v.float()).all()]
    ok = (set(ck["state"]) == set(ref["state"]) and n == 8241170 and {x: ck["cfg"].get(x) for x in KEYS} == {x: ref["cfg"].get(x) for x in KEYS}
          and list(ck["labels"]) == list(ref["labels"]) and (int(ck["seed"]), int(ck["fold"])) == (42, k) and not bad)
    print(f"H9 fold {k}: 키 {len(ck['state'])}개, 파라미터 {n:,}, dtype {sorted({str(v.dtype) for v in ck['state'].values()})}, seed {ck['seed']} fold {ck['fold']} -> {ok}")
    assert ok, f"H9 fold {k} 어댑터가 H3m 판독기와 맞지 않습니다"
z, r = np.load(f"{src}/ntl_lora_v15h9_oof.npz"), np.load("out/v15/H3/oof.npz")
print("H9 OOF 키", z.files, "모양", z["oof"].shape)
assert z["oof"].shape == r["oof"].shape and np.isfinite(z["oof"]).all() and (z["ids"].astype(str) == r["ids"].astype(str)).all() and (z["y"] == r["y"]).all() \
    and (z["fold"] == r["fold"]).all() and [str(v) for v in z["labels"]] == [str(v) for v in r["labels"]], "H9 OOF가 H3m OOF와 행·fold·라벨이 다릅니다"
print("H9 점검 통과")
PY
rm -rf "$DIR"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p "$DIR"
for k in 0 1 2 3 4; do ln "$SRC/ntl_lora_v15h9_fold${k}_s42.pt" "$DIR/"; done
ln "$SRC/ntl_lora_v15h9_oof.npz" "$DIR/"
n=6
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-v15-h9-weights",
 "id": "blkbeansoymilk/ntl-v15-h9-weights",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"
[ "$(ls "$DIR" | wc -l)" = $((n + 1)) ] || { echo "== H3S DS 실패 == 파일 수가 $((n + 1))이 아님"; exit 1; }
(cd "$DIR" && md5sum *.pt *.npz) | tee out/v15/H3s/h9ds_md5.txt
du -shL "$DIR"
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -t -m "v15-H3s(b″) $(date '+%F %T')"
else
  $K datasets create -p "$DIR" -t   # -u를 주지 않으므로 비공개
fi
st=""
for i in $(seq 1 120); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 20
done
echo "$st" | grep -qi ready || { echo "== H3S DS 실패 == 데이터셋이 ready가 아님"; exit 1; }
sleep 20
$K datasets files $ID --page-size 50 | tee out/v15/H3s/h9ds_files.txt
m=$(grep -c "\.pt\|\.npz" out/v15/H3s/h9ds_files.txt || true)
[ "$m" = "$n" ] || { echo "== H3S DS 실패 == 올라간 파일 수 $m (기대 $n)"; exit 1; }
echo "### H3s H9 데이터셋 올림: $ID ($n개 파일)"
