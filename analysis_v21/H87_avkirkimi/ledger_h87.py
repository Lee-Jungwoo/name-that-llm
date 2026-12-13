"""v21-H87 1단계: Avkir에서 미리 계산 가능한 단계 시간 합 T_pre (CPU, 기존 실측만 읽음)."""
import ast, json, re
from pathlib import Path

R = Path(__file__).resolve().parents[2]
nb = json.load(open(R / "analysis_v21/H41_kirilltym/kernel_Avkir/ntl-v21-h41-avkir.ipynb"))
cells = ["".join(c["source"]) for c in nb["cells"]]

# 1) Avkir infer.py: gauss 판독기 spec · train featurize 길
infer = cells[30].split("\n", 1)[1]
t = ast.parse(infer)
src = {n.name: ast.get_source_segment(infer, n) for n in ast.walk(t) if isinstance(n, ast.FunctionDef)}
l24 = src["l24_predict"]
assert "if train_texts is not None and ai == len(adapters) - 1:" in l24  # train은 마지막 어댑터 하나로만
assert "featurize(enc_tr, norms, hid)" in l24
assert "train_texts=train.text.values" in src["run_l24"] and "_ga.fit(" in src["run_l24"]
models = cells[33]
gauss_specs = re.findall(r'"name": "(\w+)",[^}]*?"gauss": ([0-9.]+)', models, re.S)
print("Avkir gauss readers:", gauss_specs)
assert [g[0] for g in gauss_specs] == ["q14v5", "q8v5"]
for name, kv in [("q14v5", '"bs": 8'), ("q8v5", '"bs": 16')]:
    blk = models.split(f'"name": "{name}"')[1].split("}")[0]
    assert kv in blk and '"max_len": 384' in blk, name
assert '"dp": True' in models.split('"name": "q8v5"')[1].split("}")[0]
# A(H11 K1)와 같은 spec 줄인지
k1 = open(R / "analysis_v21/H11_s10pre/kernel_trpre/ntl-v21-h11-trpre.ipynb").read()
assert '\\"keep\\": 27, \\"layers\\": LAYERS, \\"w\\": 3.0, \\"bs\\": 8, \\"max_len\\": 384' in k1
assert '\\"bs\\": 16, \\"max_len\\": 384, \\"twin\\": 0.35, \\"gauss\\": 0.44, \\"dp\\": True' in k1
print("spec q14v5 keep 27 bs 8 / q8v5 bs 16 dp: Avkir == A(H11 K1)")

# 2) 실측
v = json.load(open(R / "analysis_v21/H11_s10pre/results/h11_verdict.json"))
tr = {k: v["check"][k]["train_featurize_s"] + v["check"][k]["fit_s"] for k in ("q14v5", "q8v5")}
saved_wall = v["runs"]["live"]["wall_s"] - v["runs"]["pre"]["wall_s"]
rep = json.load(open(R / "analysis_v21/H84_avkirrehearsal/logs/rehearsal/report.json"))
st = rep["stages"]
v1_fit = st["v1"]["fit_s"]
sib = st["sibling_s"]
setup = st["setup_s"]
log = json.load(open(R / "analysis_v21/H84_avkirrehearsal/logs/rehearsal/kernel.log"))
t13 = next(e["time"] for e in log if "shared inputs found" in e["data"])
t15 = next(e["time"] for e in log if e["data"].startswith("setup "))
cell15 = t15 - t13

rows = [
    ("S10 gauss train 패스 q14v5 (featurize + fit, H11 K2)", tr["q14v5"], True),
    ("S10 gauss train 패스 q8v5 (featurize + fit, H11 K2)", tr["q8v5"], True),
    ("V1 PB-115 맞춤 (train 2,699행, H84)", v1_fit, True),
    ("형제 잔차 · 활자 셀 64 전체 상한 (H84)", sib, True),
    ("셀 15 입력 복사 · prefit 풀기 · deberta 복사 (I/O, 셈 안 함)", cell15, False),
]
T_pre = sum(s for _, s, c in rows if c)
print()
for n, s, c in rows:
    print(f"{'+' if c else ' '} {s:8.1f} s  {n}")
print(f"H11 K2 wall live − pre = {saved_wall:.1f} s (train 패스 실측 절약)")
print(f"T_pre = {T_pre:.1f} s = {T_pre/3600:.3f} h  (관문 0.25 h = 900 s) -> {'통과' if T_pre >= 900 else '닫음'}")
print(f"상한(I/O까지 셈) = {T_pre + cell15:.1f} s = {(T_pre + cell15)/3600:.3f} h")

# 3) Kimi 문 여유 (H84 장부 @S10 6.70h: 남음 2,242 s, 문 3,000 s)
left, need = 2242, 3000
print(f"Kimi @S10 6.70h: 남음 {left} + T_pre {T_pre:.0f} = {left + T_pre:.0f} s vs {need} -> {'열림' if left + T_pre >= need else '닫힘'} (모자람 {need - left - T_pre:.0f} s)")
print(f"Kimi 문이 열리는 S10 상한: 6.48 h(H84) + {T_pre/3600:.3f} h = {6.48 + T_pre/3600:.2f} h (우리 추정 6.70 h)")
json.dump(dict(rows=[dict(name=n, s=round(s, 1), counted=c) for n, s, c in rows], T_pre_s=round(T_pre, 1),
               T_pre_h=round(T_pre / 3600, 3), gate_h=0.25, gate="open" if T_pre >= 900 else "closed",
               upper_with_io_s=round(T_pre + cell15, 1), kimi_left_s=round(left + T_pre), kimi_need_s=need,
               kimi_open_s10_max_h=round(6.48 + T_pre / 3600, 2)),
          open(Path(__file__).with_name("logs") / "ledger_h87.json", "w"), ensure_ascii=False, indent=1)
