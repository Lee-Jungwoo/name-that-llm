#!/usr/bin/env bash
# v17-H1 커널: 우리가 학습한 V17H1(14B L27A, H11 Stage 1 + 한 epoch, Colab bf16) fold 어댑터 5개와 OOF npz를
# 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v17-h1-weights로 올립니다 (expq cpu 작업, 저장소 루트에서). 남이 학습한 가중치는 없습니다.
# 토크나이저 파일은 H11 데이터셋(ntl-v15-h11-weights) 것을 커널이 그대로 씁니다(같은 몸통·같은 학습 토크나이저).
# 올리기 전 점검: 어댑터 키 108 x 2 + 깊이 8 x 2 + 머리 2, 학습 파라미터 14,974,994, cfg(L27A·깊이·echo·full 등) = H11 어댑터, 라벨·seed 42·fold k, 값 유한,
#                OOF(oof.npz → ntl_lora_v17h1_oof.npz) 키·모양·유한·ids·y·fold·라벨 = H3m OOF.
# 임시 폴더 out/v17/H1/v17ds는 하드 링크라 디스크를 더 쓰지 않습니다. 판정 입력이 생긴 뒤 지웁니다(result.md 삭제함). v16-H7 upload_h11_ds.sh 사본.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SRC=${V17_DIR:-out/v17/H1}
DIR=out/v17/H1/v17ds
ID=blkbeansoymilk/ntl-v17-h1-weights
K=.venv/bin/kaggle
echo "### $(date '+%F %T') v17-H1 V17H1 데이터셋 올리기 시작 ($(git rev-parse --short HEAD)) 원본 $SRC"
out/venv_torch/venv/bin/python -I - "$SRC" <<'PY'
import sys, numpy as np, torch
src = sys.argv[1]
ref = torch.load("out/v15/H11/run_main/ntl_lora_v15h11_fold0_s42.pt", map_location="cpu", weights_only=True, mmap=True)
SAME = ("struct", "keep_layers", "depths", "echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id", "lora_pool_mode")
for k in range(5):
    ck = torch.load(f"{src}/run_main/ntl_lora_v17h1_fold{k}_s42.pt", map_location="cpu", weights_only=True, mmap=True)
    st = ck["state"]
    n = sum(v.numel() for v in st.values())
    nA = sum(1 for x in st if x.endswith(".A.weight")); nB = sum(1 for x in st if x.endswith(".B.weight"))
    bad = [x for x, v in st.items() if v.is_floating_point() and not torch.isfinite(v.float()).all()]
    ok = (n == 14974994 and nA == nB == 108 and sum(1 for x in st if x.startswith("norms.")) == 16 and {"head.weight", "head.bias"} <= set(st)
          and set(st) == set(ref["state"]) and {x: ck["cfg"].get(x) for x in SAME} == {x: ref["cfg"].get(x) for x in SAME}
          and ck["cfg"].get("lora_file_tag") == "v17h1" and list(ck["labels"]) == list(ref["labels"]) and (int(ck["seed"]), int(ck["fold"])) == (42, k) and not bad)
    print(f"V17H1 fold {k}: 키 {len(st)}개 (A {nA}, B {nB}), 파라미터 {n:,}, dtype {sorted({str(v.dtype) for v in st.values()})}, seed {ck['seed']} fold {ck['fold']} "
          f"cfg {[ck['cfg'].get(x) for x in ('struct', 'keep_layers', 'depths', 'lora_pool_mode', 'lora_file_tag')]} 비유한 {bad[:3]} -> {ok}")
    assert ok, f"V17H1 fold {k} 어댑터가 커널 14B 판독기와 맞지 않습니다"
z, r = np.load(f"{src}/oof.npz"), np.load("out/v15/H3/oof.npz")
print("V17H1 OOF 키", z.files, "모양", z["oof"].shape)
assert z["oof"].shape == r["oof"].shape and np.isfinite(z["oof"]).all() and (z["ids"].astype(str) == r["ids"].astype(str)).all() and (z["y"] == r["y"]).all() \
    and (z["fold"] == r["fold"]).all() and [str(v) for v in z["labels"]] == [str(v) for v in r["labels"]], "V17H1 OOF가 H3m OOF와 행·fold·라벨이 다릅니다"
print(f"V17H1 단독 OOF 1순위 정확도 {(z['oof'].argmax(1) == z['y']).mean():.4f} | 점검 통과")
PY
rm -rf "$DIR"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p "$DIR"
for k in 0 1 2 3 4; do ln "$SRC/run_main/ntl_lora_v17h1_fold${k}_s42.pt" "$DIR/"; done
ln "$SRC/oof.npz" "$DIR/ntl_lora_v17h1_oof.npz"
n=6
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-v17-h1-weights",
 "id": "blkbeansoymilk/ntl-v17-h1-weights",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"
[ "$(ls "$DIR" | wc -l)" = $((n + 1)) ] || { echo "== V17 DS 실패 == 파일 수가 $((n + 1))이 아님"; exit 1; }
(cd "$DIR" && md5sum *.pt *.npz) | tee out/v17/H1/v17ds_md5.txt
du -shL "$DIR"
$K kernels list --mine --page-size 1 > /dev/null || { echo "== V17 DS 실패 == Kaggle 인증 안 됨"; exit 1; }
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -t -m "v17-H1 $(date '+%F %T')"
else
  $K datasets create -p "$DIR" -t   # -u를 주지 않으므로 비공개
fi
st=""
for i in $(seq 1 120); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 20
done
echo "$st" | grep -qi ready || { echo "== V17 DS 실패 == 데이터셋이 ready가 아님"; exit 1; }
sleep 20
$K datasets files $ID --page-size 50 | tee out/v17/H1/v17ds_files.txt
m=$(grep -c "\.pt\|\.npz" out/v17/H1/v17ds_files.txt || true)
[ "$m" = "$n" ] || { echo "== V17 DS 실패 == 올라간 파일 수 $m (기대 $n)"; exit 1; }
echo "### v17-H1 V17H1 데이터셋 올림: $ID ($n개 파일)"
