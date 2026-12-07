#!/usr/bin/env bash
# v18-H2: 우리가 학습한 v16-H5(Llama-3.1-8B base 앞 24층 L24A-Llama, PC 3060 nf4·bf16) fold 어댑터 5개와 OOF npz를
# 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v16-h5-weights로 올립니다 (expq cpu 작업, 저장소 루트에서). 남이 학습한 가중치는 없습니다.
# 몸통(공식 Llama-3.1-8B 사본)은 따로 이미 올린 blkbeansoymilk/ntl-llama31-8b-base를 씁니다.
# 올리기 전 점검: 어댑터 키 96 x 2 + 깊이 8 x 2 + 머리 2, 학습 파라미터 10,878,994, cfg(L24A-Llama·깊이·echo·BOS 128000·패딩 128001·full 등)·라벨·seed 42·fold k, 값 유한,
#                OOF(PC 산출 oof.npz → 데이터셋 이름 ntl_lora_v16h5_oof.npz) 키·모양·유한·ids·y·fold·라벨 = H3m OOF.
# 임시 폴더 out/v18/H2/h5ds는 하드 링크라 디스크를 더 쓰지 않습니다. 판정 입력이 생긴 뒤 지웁니다(result.md 삭제함).
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC=${H5_DIR:-out/v16/H5}
AD=$SRC/run_main; [ -s $AD/ntl_lora_v16h5_fold0_s42.pt ] || AD=$SRC
DIR=out/v18/H2/h5ds
ID=blkbeansoymilk/ntl-v16-h5-weights
K=.venv/bin/kaggle
echo "### $(date '+%F %T') v18-H2 H5 데이터셋 올리기 시작 ($(git rev-parse --short HEAD)) 어댑터 $AD, OOF $SRC"
out/venv_torch/venv/bin/python -I - "$AD" "$SRC" <<'PY'
import sys, numpy as np, torch
ad, src = sys.argv[1], sys.argv[2]
ref = torch.load("out/v15/H3/run_main/ntl_lora_v15h3_fold0_s42.pt", map_location="cpu", weights_only=True, mmap=True)
WANT = dict(struct="L24A-Llama", keep_layers=24, depths=[2, 4, 6, 8, 12, 16, 20, 24], echo_input=True, echo_sep="\n\n", lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_r=16, lora_alpha=32, max_len=384, bos_id=128000, pad_id=128001, lora_pool_mode="full")
for k in range(5):
    ck = torch.load(f"{ad}/ntl_lora_v16h5_fold{k}_s42.pt", map_location="cpu", weights_only=True, mmap=True)
    st = ck["state"]
    n = sum(v.numel() for v in st.values())
    nA = sum(1 for x in st if x.endswith(".A.weight")); nB = sum(1 for x in st if x.endswith(".B.weight"))
    bad = [x for x, v in st.items() if v.is_floating_point() and not torch.isfinite(v.float()).all()]
    got = {x: ck["cfg"].get(x) for x in WANT}
    ok = (n == 10878994 and nA == nB == 96 and sum(1 for x in st if x.startswith("norms.")) == 16 and {"head.weight", "head.bias"} <= set(st)
          and all(x.startswith(("trunk.", "norms.", "head.")) for x in st) and got == WANT
          and list(ck["labels"]) == list(ref["labels"]) and (int(ck["seed"]), int(ck["fold"])) == (42, k) and not bad)
    print(f"H5 fold {k}: 키 {len(st)}개 (A {nA}, B {nB}), 파라미터 {n:,}, dtype {sorted({str(v.dtype) for v in st.values()})}, seed {ck['seed']} fold {ck['fold']} "
          f"cfg {got if got != WANT else 'L24A 표와 같음'} 비유한 {bad[:3]} -> {ok}")
    assert ok, f"H5 fold {k} 어댑터가 커널 H5 판독기와 맞지 않습니다"
z, r = np.load(f"{src}/oof.npz"), np.load("out/v15/H3/oof.npz")
print("H5 OOF 키", z.files, "모양", z["oof"].shape)
assert z["oof"].shape == r["oof"].shape and np.isfinite(z["oof"]).all() and (z["ids"].astype(str) == r["ids"].astype(str)).all() and (z["y"] == r["y"]).all() \
    and (z["fold"] == r["fold"]).all() and [str(v) for v in z["labels"]] == [str(v) for v in r["labels"]], "H5 OOF가 H3m OOF와 행·fold·라벨이 다릅니다"
print(f"H5 단독 OOF 1순위 정확도 {(z['oof'].argmax(1) == z['y']).mean():.4f} | 점검 통과")
PY
rm -rf "$DIR"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p "$DIR"
for k in 0 1 2 3 4; do ln "$AD/ntl_lora_v16h5_fold${k}_s42.pt" "$DIR/"; done
ln "$SRC/oof.npz" "$DIR/ntl_lora_v16h5_oof.npz"
n=6
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-v16-h5-weights",
 "id": "blkbeansoymilk/ntl-v16-h5-weights",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"
[ "$(ls "$DIR" | wc -l)" = $((n + 1)) ] || { echo "== v18-H2 DS 실패 == 파일 수가 $((n + 1))이 아님"; exit 1; }
(cd "$DIR" && md5sum *.pt *.npz) | tee out/v18/H2/h5ds_md5.txt
du -shL "$DIR"
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -t -m "v18-H2 $(date '+%F %T')"
else
  $K datasets create -p "$DIR" -t   # -u를 주지 않으므로 비공개
fi
st=""
for i in $(seq 1 120); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 20
done
echo "$st" | grep -qi ready || { echo "== v18-H2 DS 실패 == 데이터셋이 ready가 아님"; exit 1; }
sleep 20
$K datasets files $ID --page-size 50 | tee out/v18/H2/h5ds_files.txt
m=$(grep -c "\.pt\|\.npz" out/v18/H2/h5ds_files.txt || true)
[ "$m" = "$n" ] || { echo "== v18-H2 DS 실패 == 올라간 파일 수 $m (기대 $n)"; exit 1; }
echo "### v18-H2 H5 데이터셋 올림: $ID ($n개 파일)"
