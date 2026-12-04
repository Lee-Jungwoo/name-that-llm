import sys, hashlib, re
import numpy as np, pandas as pd
sys.path.insert(0, "tools/eval")
from proxy_boot import paired_group_boot
norm = lambda t: hashlib.sha1(re.sub(r"\s+", " ", t.lower()).strip().encode()).hexdigest()
p = pd.read_parquet("out/v14/H41/proxy/h41_proxy.parquet"); p["h"] = p.text.map(norm)
z = np.load("out/v15/B3k/kernel_out/b3k_proxy.npz", allow_pickle=True)
assert (z["ids"] == p.id.values).all()
D = "data/aug_pairs/matched_v14/"
fs = ["pair_gemini37_38_matched_clean", "pair_fable_glm53_matched_clean", "pair_fable_glm53flash_matched_clean", "pair_glm53_flash_matched_clean", "triples_fable_glm53_flash_v14"]
allh = set()
for f in fs:
    allh |= set(pd.read_parquet(D + f + ".parquet", columns=["text"]).text.map(norm))
inn = p.h.isin(allh).values
y = z["y"]; a = z["pred_b3_noX"]; b = z["pred_b3"]; v = z["pred_v15"]
ch = a != b
print("X로 1순위 바뀐 행", ch.sum(), "| 그중 본문이 교차 인코더 짝 파일에 있는 행", (ch & inn).sum())
for nm, m in [("짝 파일에 있는 행", inn), ("없는 행", ~inn)]:
    c = ch & m
    print(f"  {nm}: 바뀜 {c.sum()}, 고침 {(c & (b == y) & (a != y)).sum()}, 망침 {(c & (a == y) & (b != y)).sum()}")
# X 슬롯 행(순서쌍에 나오는 행) 가운데 겹침
xi = np.unique(np.concatenate([z["pair_i"], z["pair_j"]]))
print("순서쌍에 나오는 행", len(xi), "| 그중 짝 파일에 있는 행", inn[xi].sum())
K = 18
keep = ~inn
for nm, pa, pb in [("B3 − v15", v, b), ("8B만 − v15", v, a), ("X 슬롯 (B3 − 8B만)", a, b)]:
    r = paired_group_boot(y[keep], pa[keep], pb[keep], p.prompt_key.values[keep], K)
    print(f"겹친 212행 뺀 {keep.sum()}행 {nm}: Δ {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_pos']:.3f} 고침 {r['fix']} / 망침 {r['broke']}")
# 라벨별 recall 변화
lab = z["labels"]
for nm, pa, pb in [("8B만 − v15", v, a), ("B3 − v15", v, b)]:
    d = [((pb[y == k] == k).mean() - (pa[y == k] == k).mean()) for k in range(K)]
    print(nm, "라벨별 recall 차이:", ", ".join(f"{lab[k]} {d[k]:+.3f}" for k in np.argsort(d)))
# 8B 단독 대리 BA 대 4B 단독
import json
h = np.load("out/v15/B3k/kernel_out/h41_proxy_logits.npz", allow_pickle=True)
b8 = (z["b8_folds_s42"].mean(0) + z["b8_folds_s1042"].mean(0)) / 2
ba = lambda q: float(np.mean([(q[y == k] == k).mean() for k in range(K)]))
print("대리 단독 BA: 8B 두 시드 평균", round(ba(b8.argmax(1)), 4), "| 8B s42", round(ba(z["b8_folds_s42"].mean(0).argmax(1)), 4), "| 8B s1042", round(ba(z["b8_folds_s1042"].mean(0).argmax(1)), 4),
      "| 4B fold 평균", round(ba(h["lora_folds"].mean(0).argmax(1)), 4), "| DeBERTa", round(ba(h["deb"].argmax(1)), 4), "| n-gram", round(ba(h["ng"].argmax(1)), 4))
