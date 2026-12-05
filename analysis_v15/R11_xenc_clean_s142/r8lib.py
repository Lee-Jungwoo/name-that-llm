"""재는 일 v15-R8 공통 (make_px.py, r8_proxy_eval.py가 import). CPU만, 모델 없음.

X 슬롯 구조·재분배·묶음 중심화·Sinkhorn·test 경로는 **커널 노트북 셀의 원문을 잘라 exec**해 씁니다(B3k local_check.py 방식). 여기에 식을 새로 쓰지 않습니다.
  - CFG·LABELS·L2I·K          : 설정 셀("import gc, glob, json")의 대입문 원문 (환경 변수 덮어쓰기 줄은 뺌)
  - partner_struct·need_keys·zvals·redistribute_slots·b3_x_plan·b3_x_cdict·b3_x_apply : X 슬롯 정의 셀 전체 (교차 인코더 클래스는 정의만 통과)
  - GAMMA_FNS·center_by_cluster_gamma : 중심화 셀의 정의
  - sinkhorn_balance           : Sinkhorn 셀의 정의
  - b3_final_path              : 요약 셀의 정의
"""
import ast
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B3K_NB = ROOT / "analysis_v15/B3k_kernel/kernel/ntl-v15-b3k.ipynb"
R7_NB = ROOT / "analysis_v15/R7_proxy_wide/kernel/ntl-v15-r7-proxy.ipynb"
B3K_PROXY = ROOT / "out/v15/B3k/kernel_out/b3k_proxy.npz"
R7_PROXY = ROOT / "out/v15/R7/kernel_out/r7_proxy.npz"
H41 = ROOT / "out/v14/H41/proxy/h41_proxy.parquet"
R7_NEW = ROOT / "out/v15/R7/proxy/r7_proxy.parquet"
R7_OVERLAP = ROOT / "out/v15/R7/proxy/r7_h41_overlap.parquet"
INPUTS = ROOT / "out/v15/R8/inputs"
USED = ("partner_struct", "need_keys", "zvals", "redistribute_slots", "b3_x_plan", "b3_x_cdict", "b3_x_apply", "center_by_cluster_gamma",
        "sinkhorn_balance", "b3_final_path", "top2", "ab")


def _cells(nb):
    return ["".join(c["source"]) for c in json.load(open(nb, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def _nodes(src, funcs=(), assigns=()):
    out = []
    for n in ast.parse(src).body:
        if (isinstance(n, ast.FunctionDef) and n.name in funcs) or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in assigns):
            out.append(ast.get_source_segment(src, n))
    assert len(out) == len(funcs) + len(assigns), (funcs, assigns, len(out))
    return "\n\n".join(out)


def kernel_sources(nb=B3K_NB):
    """노트북에서 쓰는 조각의 원문 {이름: 원문}."""
    cells = _cells(nb)
    pick = lambda head: next(s for s in cells if s.startswith(head))
    return dict(cfg=_nodes(pick("import gc, glob, json"), assigns=("CFG", "LABELS", "L2I", "K")), xdef=pick("# v15-B3k: X 슬롯 재분배 정의"),
                center=_nodes(pick("def topic_clusters"), funcs=("center_by_cluster_gamma",), assigns=("GAMMA_FNS",)),
                sk=_nodes(pick("def sinkhorn_balance"), funcs=("sinkhorn_balance",)), final=_nodes(pick("# v15-B3k: 요약"), funcs=("b3_final_path",)))


def load_kernel(nb=B3K_NB):
    """커널 함수 이름 공간. torch는 쓰지 않으므로(교차 인코더 순전파 없음) 클래스 정의만 통과시키는 자리 표시를 넣습니다."""
    src = kernel_sources(nb)
    g = {"__name__": "__r8_kernel__", "np": np, "pd": pd,
         "torch": types.SimpleNamespace(no_grad=lambda: (lambda f: f)), "nn": types.SimpleNamespace(Module=object)}
    for k in ("cfg", "xdef", "center", "sk", "final"):
        exec(compile(src[k], f"<kernel {k}>", "exec"), g)
    assert all(callable(g[f]) for f in USED)
    g["_src"] = src
    return g


def final_path(g, G, cl):
    """게이트 뒤(또는 X 슬롯 뒤) 값 → G2 중심화 → Sinkhorn → 1순위 (커널 b3_final_path 그대로)."""
    return g["b3_final_path"](np.asarray(G, dtype=np.float64), cl=cl)


def x_path(g, G, cl, score_fn, T, beta=None):
    """v15 구성 게이트 뒤 값 G와 묶음 cl에서 X 슬롯 구조를 만들고(커널 b3_x_plan), score_fn(순서쌍 목록) -> 자기 쌍 머리 점수로 재분배.
    돌려주는 값: dict(G2 = X 슬롯 뒤 값, pairs, st, nA, capped, zx)."""
    G = np.asarray(G, dtype=np.float64)
    st, nA, pairs, capped = g["b3_x_plan"](G, cl)
    s = np.asarray(score_fn(pairs), dtype=np.float64)
    assert len(s) == len(pairs) and np.isfinite(s).all()
    G2, zx = g["b3_x_apply"](G, st, g["b3_x_cdict"](pairs, s), T, g["CFG"]["b3_x_beta"] if beta is None else beta)
    return dict(G2=G2, pairs=pairs, st=st, nA=nA, capped=capped, zx=zx, s=s)


def id_pairs(ids, pairs):
    """[(i, j, 쌍)] -> DataFrame(id_i, id_j) (겹침 없음)."""
    ids = np.asarray(ids).astype(str)
    return pd.DataFrame(dict(id_i=[ids[i] for i, _, _ in pairs], id_j=[ids[j] for _, j, _ in pairs])).drop_duplicates().reset_index(drop=True)


class PxScores:
    """VM이 낸 대리 순서쌍 점수 표(r8_pxs_<이름>.parquet: id_i, id_j, s_gem, s_glm, s_fg53, s_fgfl)."""

    def __init__(self, paths):
        df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True).drop_duplicates(["id_i", "id_j"])
        self.n = len(df)
        self.s = {(a, b): dict(gem=g_, glm=l_, fg53=f3, fgfl=fl) for a, b, g_, l_, f3, fl in zip(df.id_i, df.id_j, df.s_gem, df.s_glm, df.s_fg53, df.s_fgfl)}

    def fn(self, ids):
        ids = np.asarray(ids).astype(str)
        return lambda pairs: [self.s[(ids[i], ids[j])][n] for i, j, n in pairs]

    def missing(self, ids, pairs):
        ids = np.asarray(ids).astype(str)
        return [(i, j, n) for i, j, n in pairs if (ids[i], ids[j]) not in self.s]


def saved_fn(pairs_saved, s_saved):
    """커널이 저장한 순서쌍 점수(pairs와 같은 순서) -> score_fn."""
    d = {p: float(v) for p, v in zip(pairs_saved, s_saved)}
    return lambda pairs: [d[p] for p in pairs]


def sample_h41():
    """H41 2,700행 (B3k 커널 출력: 그 표본만으로 계산한 묶음·게이트 뒤 값·B3 구성 순서쌍과 점수)."""
    z = np.load(B3K_PROXY)
    h = pd.read_parquet(H41)
    ov = pd.read_parquet(R7_OVERLAP)
    assert (z["ids"] == h.id.astype(str).values).all() and list(ov.id) == list(h.id.astype(str))
    pairs_b3 = [(int(i), int(j), str(n)) for i, j, n in zip(z["pair_i"], z["pair_j"], z["pair_name"])]
    return dict(name="H41", ids=z["ids"].astype(str), y=z["y"], cl=z["clusters"], G3=z["G3"], G4=z["G4"], G4x=z["G4x"], key=h.prompt_key.values,
                key_orig=h.prompt_key.values, overlap=ov.in_xenc_pairs.values.astype(bool), part=np.zeros(len(h), dtype=int),
                pairs={"b3": pairs_b3}, s_by_seed={"b3": z["s_by_seed"]},
                pred={k: z[f"pred_{k}"] for k in ("v15", "b3_noX", "b3")}, labels=[str(v) for v in z["labels"]])


def samples_r7(path=R7_PROXY):
    """R7 커널 출력의 표본 A(새 행)·B(H41 + 새 행). 묶음 단위는 R7의 고친 프롬프트 키."""
    z = np.load(path)
    h, new, ov = pd.read_parquet(H41), pd.read_parquet(R7_NEW), pd.read_parquet(R7_OVERLAP)
    meta = pd.concat([pd.DataFrame(dict(id=h.id.astype(str).values, key=ov.prompt_key.values, key_orig=ov.prompt_key_orig.values, overlap=ov.in_xenc_pairs.values.astype(bool))),
                      pd.DataFrame(dict(id=new.id.astype(str).values, key=new.prompt_key.values, key_orig=new.prompt_key_orig.values, overlap=False))],
                     ignore_index=True).set_index("id")
    out = {}
    for nm in ("A", "B"):
        if f"{nm}_ids" not in z.files:
            continue
        ids = z[f"{nm}_ids"].astype(str)
        m = meta.loc[ids]
        pairs = {c: [(int(i), int(j), str(n)) for i, j, n in zip(z[f"{nm}_pair_i_{c}"], z[f"{nm}_pair_j_{c}"], z[f"{nm}_pair_name_{c}"])] for c in ("v15", "b3")}
        out[nm] = dict(name=nm, ids=ids, y=z[f"{nm}_y"], cl=z[f"{nm}_clusters"], G3=z[f"{nm}_G3"], G3x=z[f"{nm}_G3x"], G4=z[f"{nm}_G4"], G4x=z[f"{nm}_G4x"],
                       key=m.key.values, key_orig=m.key_orig.values, overlap=m.overlap.values, part=z[f"{nm}_part"], pairs=pairs,
                       s_by_seed={c: z[f"{nm}_s_by_seed_{c}"] for c in ("v15", "b3")},
                       pred={k: z[f"{nm}_pred_{k}"] for k in ("v15", "v15x", "b3_noX", "b3")}, labels=[str(v) for v in z["labels"]])
    return out
