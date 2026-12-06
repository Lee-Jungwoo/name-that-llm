#!/usr/bin/env bash
# v16-H7: 우리가 학습한 H11(14B L27A bf16, Colab, v15-H11) fold 어댑터 5개와 OOF npz를
# (+ H11 학습 때 토크나이저 파일 두 개) 비공개 Kaggle 데이터셋 blkbeansoymilk/ntl-v15-h11-weights로 올립니다 (expq cpu 작업, 저장소 루트에서). 남이 학습한 가중치는 없습니다.
# 올리기 전 점검: 어댑터 키 108 x 2 + 깊이 8 x 2 + 머리 2, 학습 파라미터 14,974,994, cfg(L27A·깊이·echo·full 등)·라벨·seed 42·fold k, 값 유한,
#                OOF(oof.npz → ntl_lora_v15h11_oof.npz) 키·모양·유한·ids·y·fold·라벨 = H3m OOF.
# 임시 폴더 out/v16/H7/h11ds는 하드 링크라 디스크를 더 쓰지 않습니다. 판정 입력이 생긴 뒤 지웁니다(result.md 삭제함).
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC=${H11_DIR:-out/v15/H11}
DIR=out/v16/H7/h11ds
ID=blkbeansoymilk/ntl-v15-h11-weights
K=.venv/bin/kaggle
echo "### $(date '+%F %T') H7 H11 데이터셋 올리기 시작 ($(git rev-parse --short HEAD)) 원본 $SRC"
out/v11/H4/smoke/venv/bin/python -I - "$SRC" <<'PY'
import sys, numpy as np, torch
src = sys.argv[1]
ref = torch.load("out/v15/H3/run_main/ntl_lora_v15h3_fold0_s42.pt", map_location="cpu", weights_only=True, mmap=True)
SAME = ("echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id", "lora_pool_mode")
WANT = dict(struct="L27A", keep_layers=27, depths=[2, 4, 6, 8, 12, 16, 20, 27])
for k in range(5):
    ck = torch.load(f"{src}/run_main/ntl_lora_v15h11_fold{k}_s42.pt", map_location="cpu", weights_only=True, mmap=True)
    st = ck["state"]
    n = sum(v.numel() for v in st.values())
    nA = sum(1 for x in st if x.endswith(".A.weight")); nB = sum(1 for x in st if x.endswith(".B.weight"))
    bad = [x for x, v in st.items() if v.is_floating_point() and not torch.isfinite(v.float()).all()]
    ok = (n == 14974994 and nA == nB == 108 and sum(1 for x in st if x.startswith("norms.")) == 16 and {"head.weight", "head.bias"} <= set(st)
          and all(x.startswith(("trunk.", "norms.", "head.")) for x in st)
          and {x: ck["cfg"].get(x) for x in SAME} == {x: ref["cfg"].get(x) for x in SAME} and {x: ck["cfg"].get(x) for x in WANT} == WANT
          and list(ck["labels"]) == list(ref["labels"]) and (int(ck["seed"]), int(ck["fold"])) == (42, k) and not bad)
    print(f"H11 fold {k}: 키 {len(st)}개 (A {nA}, B {nB}), 파라미터 {n:,}, dtype {sorted({str(v.dtype) for v in st.values()})}, seed {ck['seed']} fold {ck['fold']} "
          f"cfg {[ck['cfg'].get(x) for x in ('struct', 'keep_layers', 'depths', 'lora_pool_mode')]} 비유한 {bad[:3]} -> {ok}")
    assert ok, f"H11 fold {k} 어댑터가 커널 14B 판독기와 맞지 않습니다"
z, r = np.load(f"{src}/oof.npz"), np.load("out/v15/H3/oof.npz")
print("H11 OOF 키", z.files, "모양", z["oof"].shape)
assert z["oof"].shape == r["oof"].shape and np.isfinite(z["oof"]).all() and (z["ids"].astype(str) == r["ids"].astype(str)).all() and (z["y"] == r["y"]).all() \
    and (z["fold"] == r["fold"]).all() and [str(v) for v in z["labels"]] == [str(v) for v in r["labels"]], "H11 OOF가 H3m OOF와 행·fold·라벨이 다릅니다"
print(f"H11 단독 OOF 1순위 정확도 {(z['oof'].argmax(1) == z['y']).mean():.4f} | 점검 통과")
PY
rm -rf "$DIR"   # 이 작업이 만드는 임시 폴더만 지움
mkdir -p "$DIR"
for k in 0 1 2 3 4; do ln "$SRC/run_main/ntl_lora_v15h11_fold${k}_s42.pt" "$DIR/"; done
ln "$SRC/oof.npz" "$DIR/ntl_lora_v15h11_oof.npz"
# H11 학습 때 토크나이저 파일 두 개(HF Qwen/Qwen3-14B-Base 공식 revision 0b0bd373, md5 = H11 vm_get_base.py MD5). 커널이 Kaggle 14B tokenizer_config.json 대신 씀 (S1 msg_e924b28f49f9).
TOKD=${H11_TOKD:-out/v15/H9/smoke/tok8b}
echo "3f99a313c3754208a7f3acfccadc53cd  $TOKD/tokenizer.json
5a655ca7878bcd7dd398020de8f7df9b  $TOKD/tokenizer_config.json" | md5sum -c - || { echo "== H7 DS 실패 == H11 토크나이저 md5가 다름"; exit 1; }
cp "$TOKD/tokenizer.json" "$DIR/ntl_v15h11_tokenizer.json"
cp "$TOKD/tokenizer_config.json" "$DIR/ntl_v15h11_tokenizer_config.json"
n=8
cat > "$DIR/dataset-metadata.json" <<'JSON'
{
 "title": "ntl-v15-h11-weights",
 "id": "blkbeansoymilk/ntl-v15-h11-weights",
 "isPrivate": true,
 "licenses": [{"name": "other"}]
}
JSON
.venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['isPrivate'] is True and d['id']==sys.argv[2]; print('isPrivate true:', d['id'])" "$DIR/dataset-metadata.json" "$ID"
ls -la "$DIR"
[ "$(ls "$DIR" | wc -l)" = $((n + 1)) ] || { echo "== H7 DS 실패 == 파일 수가 $((n + 1))이 아님"; exit 1; }
(cd "$DIR" && md5sum *.pt *.npz *.json | grep -v dataset-metadata) | tee out/v16/H7/h11ds_md5.txt
du -shL "$DIR"
if $K datasets status $ID 2>/dev/null | grep -qi ready; then
  $K datasets version -p "$DIR" -t -m "v16-H7 $(date '+%F %T')"
else
  $K datasets create -p "$DIR" -t   # -u를 주지 않으므로 비공개
fi
st=""
for i in $(seq 1 120); do
  st=$($K datasets status $ID 2>&1 | tail -1 || true); echo "[$(date +%T)] status $st"
  echo "$st" | grep -qi ready && break; sleep 20
done
echo "$st" | grep -qi ready || { echo "== H7 DS 실패 == 데이터셋이 ready가 아님"; exit 1; }
sleep 20
$K datasets files $ID --page-size 50 | tee out/v16/H7/h11ds_files.txt
m=$(grep -c "\.pt\|\.npz\|ntl_v15h11_tokenizer" out/v16/H7/h11ds_files.txt || true)
[ "$m" = "$n" ] || { echo "== H7 DS 실패 == 올라간 파일 수 $m (기대 $n)"; exit 1; }
echo "### H7 H11 데이터셋 올림: $ID ($n개 파일)"
