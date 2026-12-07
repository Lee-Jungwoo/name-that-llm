"""v18-H2 CPU 점검 (design.md 7장): H3 제출 커널(틀)을 작은 가짜 모델로 처음부터 끝까지 돌립니다.

- 8B 자리(H9): (b″)·H7 점검과 같은 작은 무작위 Qwen3 18층(out/v12/H4/cpu_check/tiny_qwen3). 14B 자리: 작은 무작위 Qwen3 40층(hidden 32, seed 0).
  H5 자리: 작은 무작위 Llama 32층(hidden 32, 머리 4 / KV 2, seed 0) + 진짜 Llama-3.1-8B 토크나이저(out/v16/H5/tok_llama, 가중치 없음, md5 대조).
  DeBERTa·교차 인코더: 작은 무작위 DeBERTa. 구조 assert는 NTL_H3K_CPU_CHECK=1로 이 점검에서만 끕니다. CPU라 계산은 fp32입니다.
- 4B 어댑터·H3m 어댑터는 입력에 두지 않습니다(커널이 읽지 않아야 함). H3m OOF 파일만 둡니다(fold 표).
- H5 기대값은 H5 학습 코드(analysis_v16/H5_llama8b_l24/train_h5.py)의 tokenize_all·collate·make_batches로 따로 계산합니다(입력이 학습과 같은지).
경우: W(진짜 파일), A(전체), R(H5 일치 미달), TK(토크나이저 어긋남), T(H5 시간 규칙 k=2, R22 14B 몫), R22(14B fold 3), T0(시간 없음 → H5·14B 없음), E1(H5 어댑터 없음), E2(H5 몸통 없음),
      Z(H5 test 비정상 fold 뺌), F(H5 단위 하나 실패 이어 돌림), S(H5 예산·OOM 쪼갬), H(H9 없음), X(14B 없음), Z0(셋 다 없음 → 실패), B(몸통 찾기), D(채점 재실행 240행, 장치 하나)
사용: <torch가 있는 python> -I smoke_ll.py <작업 폴더(새 폴더)>   (커널은 kernel_ll_standin, NTL_H3_KERNEL=real이면 kernel_ll)
"""
import ast, contextlib, hashlib, io, json, math, os, shutil, sys, threading, time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
WORK = Path(sys.argv[1]).resolve()
KD = "kernel_ll" if os.environ.get("NTL_H3_KERNEL") == "real" else "kernel_ll_standin"
NB = ROOT / f"analysis_v18/H2_probe_w08/{KD}/ntl-v18-h2-ll.ipynb"
TRAIN_LL = ROOT / "analysis_v16/H5_llama8b_l24/train_h5.py"
TOKD = ROOT / "out/v18/H2/tok_llama"   # PC 원본 Meta 공식 rev d04e592b의 토크나이저·config 파일(가중치 없음), md5 = v16-H5 design.md 2장
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
os.environ["MPLBACKEND"] = "Agg"
MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
DEB = ROOT / "out/v11/H4/smoke/tiny_base"
INP = WORK / "input"
DS = INP / "datasets/blkbeansoymilk"
WDS = DS / "ntl-v15-h3k-weights"
XDS = DS / "ntl-v15-h3s-xenc"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


class Tee(io.TextIOBase):
    def __init__(self, buf):
        self.buf = buf

    def write(self, s):
        sys.__stdout__.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        sys.__stdout__.flush()


def rss_gb():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 2**20


nb = json.load(open(NB, encoding="utf-8"))
CODE = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}


def cell(prefix):
    hits = [i for i, s in CODE.items() if s.startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0]


IREAD, IRUN, IH9 = cell("# v15-H3s(H3k 판독기 셀"), cell("# v18-H2: H3m 실행 부분을 뺌"), cell("# v15-H3s(b″): H9 판독기 test 추론")
IMI, IH14, ISUM = cell("# v18-H2: H5(Llama-3.1-8B"), cell("# v16-H7: 14B(H11) 판독기 test 추론"), cell("# v15-H3s: 요약")
IDEB, IXD, I4B = cell("# v11-H4 제출: DeBERTa 가중치만 H4로"), cell("# v15-B3k: X 슬롯 재분배 정의"), cell("# v18-H2: 4B(v9 LoRA) 추론을 뺌")
assert IRUN == IREAD + 1 and IH9 == IRUN + 2 and IMI == IH9 + 2 and IH14 == IMI + 2 and IDEB < IREAD and I4B < IDEB and CODE[18].startswith("import torch")
SPLIT = {IMI: "\nll_use = False\n", IH14: "\nh14_use = False\n"}
assert all(CODE[i].count(m) == 1 for i, m in SPLIT.items())
print(f"노트북 {NB.relative_to(ROOT)}: 셀 {len(nb['cells'])}개, 4B 자리 {I4B}, 판독기 {IREAD}, 준비 {IRUN}, H9 {IH9}, H5 {IMI}, 14B {IH14}, 요약 {ISUM} | md5 {hashlib.md5(NB.read_bytes()).hexdigest()}")
print(f"H5 학습 사본 {TRAIN_LL.relative_to(ROOT)} md5 {hashlib.md5(TRAIN_LL.read_bytes()).hexdigest()} | h2_cell_ll.py md5 {hashlib.md5((ROOT / 'analysis_v18/H2_probe_w08/h2_cell_ll.py').read_bytes()).hexdigest()}")

import torch  # noqa: E402
from transformers import AutoModel, LlamaConfig, Qwen3Config, Qwen3Model  # noqa: E402

cpu = torch.device("cpu")
# 작은 14B 자리: 40층 무작위 Qwen3 (hidden 32, seed 0), 토크나이저는 작은 18층과 같은 파일
TINY14 = WORK / "tiny14"
c0 = json.load(open(MODEL / "config.json"))
c0 = {k: v for k, v in c0.items() if k not in ("dtype", "transformers_version", "architectures")}
c0.update(num_hidden_layers=40, layer_types=["full_attention"] * 40, max_window_layers=40)
torch.manual_seed(0)
Qwen3Model(Qwen3Config(**c0)).save_pretrained(TINY14, safe_serialization=True)
for f in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy(MODEL / f, TINY14 / f)
# 작은 H5 자리: 32층 무작위 Llama (v16-H5 smoke와 같은 설정), 진짜 Llama-3.1-8B 토크나이저
TINYMI = WORK / "tiny_llama"
cfgm = LlamaConfig(vocab_size=128256, hidden_size=32, intermediate_size=64, num_hidden_layers=32, num_attention_heads=4, num_key_value_heads=2,
                    max_position_embeddings=2048, rope_theta=5e5, bos_token_id=128000, eos_token_id=128001, tie_word_embeddings=False)
torch.manual_seed(0)
AutoModel.from_config(cfgm).save_pretrained(TINYMI)
for n_, m_ in {"tokenizer.json": "c78db1e4b2b306efca2b39555ee69106", "tokenizer_config.json": "53cf4cf12df1da52a733f02170292cbd",
               "special_tokens_map.json": "7dce6de50917697885e722a430a72073"}.items():
    assert hashlib.md5((TOKD / n_).read_bytes()).hexdigest() == m_, f"{TOKD / n_} md5가 v16-H5 design.md 2장·서버 사본 기록과 다릅니다."
    shutil.copy(TOKD / n_, TINYMI / n_)

# H5 학습 사본의 입력 함수 (기대값 계산용, 커널 코드와 따로)
TR = dict(np=np, torch=torch, hashlib=hashlib, CFG=dict(echo_input=True, echo_sep="\n\n", bos_id=128000, pad_id=128001, max_len=384), TOK_CACHE={}, TOK_STATS={})
for node in ast.parse(TRAIN_LL.read_text(encoding="utf-8")).body:
    if isinstance(node, ast.FunctionDef) and node.name in {"tokenize_all", "collate", "make_batches"}:
        exec(compile(ast.Module([node], []), str(TRAIN_LL), "exec"), TR)
assert {"tokenize_all", "collate", "make_batches"} <= set(TR)


@torch.no_grad()
def ref_ll(model, tok, texts):
    """H5 학습 사본 tokenize_all(echo, BOS 1)·collate(패딩 2)·make_batches(8행)로 계산한 로짓 (커널 H5 셀과 따로)."""
    model.eval()
    with contextlib.redirect_stdout(io.StringIO()):
        ids_list, starts = TR["tokenize_all"](tok, list(texts))
    lengths = np.array([len(s) for s in ids_list])
    out = np.zeros((len(texts), 18), np.float32)
    for b in TR["make_batches"](lengths, 8, False):
        ids, mask, pool = TR["collate"](ids_list, starts, b, 128001, cpu)
        out[b] = model(ids, mask, pool).float().numpy()
    return out


# ================================================================ 입력 폴더
(INP / "competitions/name-that-llm").mkdir(parents=True)
for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
    os.symlink(ROOT / "data/name-that-llm" / f, INP / "competitions/name-that-llm" / f)
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
test_df = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
test_ids = test_df.id.astype(str).values
test_texts = test_df.text.fillna("").astype(str).values
px_all = pd.read_parquet(ROOT / "out/v14/H41/proxy/h41_proxy.parquet")
size = px_all.groupby("prompt_key").size().sort_values(ascending=False, kind="stable")
keys_d, n = [], 0
for kk, v in size.items():   # 지문이 많은 프롬프트부터 약 240행 = D의 가짜 test
    if n >= 240:
        break
    keys_d.append(kk)
    n += v
dtest = px_all[px_all.prompt_key.isin(keys_d)].reset_index(drop=True)

os.environ.update(NTL_CFG=json.dumps(dict(force_lora=True, h3s_devices=["cpu", "cpu"])), NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), NTL_DEB_MODEL=str(DEB),
                  NTL_H14_BASE=str(TINY14), NTL_LL_BASE=str(TINYMI), NTL_H3K_CPU_CHECK="1", NTL_WORK=str(WORK / "prep"), CUDA_VISIBLE_DEVICES="")
(WORK / "prep").mkdir()
H11DS = DS / "ntl-v15-h11-weights"
H11DS.mkdir(parents=True)
TOK11 = ROOT / "out/v15/H9/smoke/tok8b"
for f_, (g_, m_) in {"ntl_v15h11_tokenizer.json": ("tokenizer.json", "3f99a313c3754208a7f3acfccadc53cd"),
                     "ntl_v15h11_tokenizer_config.json": ("tokenizer_config.json", "5a655ca7878bcd7dd398020de8f7df9b")}.items():
    assert hashlib.md5((TOK11 / g_).read_bytes()).hexdigest() == m_
    shutil.copy(TOK11 / g_, H11DS / f_)
P = {"__name__": "__prep__"}
with contextlib.redirect_stdout(io.StringIO()):
    for i in [8, 18, IDEB, IXD]:
        exec(compile(CODE[i], f"<prep cell {i}>", "exec"), P)
    P8 = dict(P)
    exec(compile(CODE[IREAD], "<prep reader>", "exec"), P8)
    pm, ptok, pinfo = P8["h3k_build"](str(MODEL), cpu, "cpu")
    PX = dict(P8, H3=dict(marks={}, notes=[]), h3k_mark=lambda *a: None, devs=[cpu, cpu], train=train)
    exec(compile(CODE[IH14].split(SPLIT[IH14], 1)[0], "<prep 14B defs>", "exec"), PX)
    m14, tok14, info14, _ = PX["h14_build"](str(TINY14), "cpu", [cpu])
    exec(compile(CODE[IMI].split(SPLIT[IMI], 1)[0], "<prep H5 defs>", "exec"), PX)
    mmi, tokmi, infomi, _ = PX["ll_build"](str(TINYMI), "cpu", cpu)
CFGP, LABELS = P8["CFG"], P8["LABELS"]
C14, CMI = CFGP["h14"], CFGP["ll"]
L2I = {l: i for i, l in enumerate(LABELS)}
y = train.model.map(L2I).values
print(f"작은 H5: {infomi['model_class']} 남긴 층 {infomi['keep']} / LoRA {infomi['n_lora']} / 깊이 {infomi['depths']} / 학습 파라미터 {infomi['trainable']:,} / 남는 키 {infomi['unexpected']} | 설정 llv {CMI}")
check("P1 작은 H5 판독기 = L24A-Llama 구조(LlamaModel 앞 24층, LoRA 96, 깊이 8개, 남는 키 = 층 24~31 x 9), 이름 trunk·norms·head; 작은 14B = L27A",
      infomi["model_class"] == "LlamaModel" and infomi["keep"] == 24 and infomi["n_lora"] == 96 and infomi["depths"] == [2, 4, 6, 8, 12, 16, 20, 24]
      and infomi["unexpected"] == 8 * 9 and {n_.split(".")[0] for n_, p in mmi.named_parameters() if p.requires_grad} == {"trunk", "norms", "head"}
      and info14["keep"] == 27 and info14["n_lora"] == 108)
rec_t = PX["LL_TOKREC"]["rec"]
check("P2 H5 토크나이저 점검: '\\n\\n' = [271], 'Hello world' = [9906, 1917], <|begin_of_text|> / <|end_of_text|>, 어휘 128,256", rec_t["ok"], str(rec_t))
_s = list(train.text.values[:300]) + list(test_texts)
with contextlib.redirect_stdout(io.StringIO()):
    a_ids, a_st = PX["ll_tokenize_all"](tokmi, _s)
    b_ids, b_st = TR["tokenize_all"](tokmi, _s)
check("P3 커널 H5 토큰화 = H5 학습 사본 tokenize_all (train 300행 + test, id·풀링 시작 같음, 첫 토큰 128000)",
      len(a_ids) == len(b_ids) and all((x == z).all() for x, z in zip(a_ids, b_ids)) and (np.asarray(a_st) == np.asarray(b_st)).all() and all(x[0] == 128000 for x in a_ids))

# ================================================================ W. 진짜 파일
print("\n== W 점검 (진짜 가중치 파일) ==")
CFG_KEYS = ("struct", "echo_input", "echo_sep", "keep_layers", "depths", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id", "lora_pool_mode")
WANTMI = {k: CMI[k] for k in CMI["adapter_cfg_keys"]}
tiny_ll_keys = frozenset(n_ for n_, p in mmi.named_parameters() if p.requires_grad)
H5_DIR = Path(os.environ.get("H5_DIR", ROOT / "out/v16/H5"))
_AD = H5_DIR / "run_main" if (H5_DIR / "run_main/ntl_lora_v16h5_fold0_s42.pt").exists() else H5_DIR   # 서버로 받은 자리(run_main 또는 out/v16/H5)
REALMI = [_AD / f"ntl_lora_v16h5_fold{k}_s42.pt" for k in range(5)]
if all(p.exists() for p in REALMI):
    rmi = []
    for k, p in enumerate(REALMI):
        ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        rmi.append(frozenset(ck["state"]) == tiny_ll_keys and sum(v.numel() for v in ck["state"].values()) == CMI["trainable"]
                   and {k_: ck["cfg"].get(k_) for k_ in WANTMI} == WANTMI and list(ck["labels"]) == LABELS and (int(ck["seed"]), int(ck["fold"])) == (42, k))
        del ck
    check("WMI 진짜 H5 어댑터 5개: 키 이름 = 커널 H5 판독기(작은 32층), 학습 파라미터 10,878,994, cfg(L24A-Llama·깊이·echo·BOS 128000·패딩 128001·full)·라벨·seed 42·fold = 커널이 보는 값", all(rmi), str(rmi))
    (ROOT / "analysis_v18/H2_probe_w08/logs/ll_trainable_keys.txt").write_text("\n".join(sorted(tiny_ll_keys)) + "\n")
else:
    print("WMI 진짜 H5 어댑터 아직 없음 (틀 점검): 건너뜀")

# ================================================================ 가짜 가중치
WDS.mkdir(parents=True)   # H3m: OOF 파일만 (fold 표). 어댑터는 두지 않음 (커널이 읽지 않아야 함)
os.symlink(ROOT / "out/v15/H3/oof.npz", WDS / "ntl_lora_v15h3m_s42_oof.npz")
os.symlink(ROOT / "out/v15/H3/s1042/oof_mean2.npz", WDS / "ntl_lora_v15h3m_mean2_oof.npz")
fold_pc = np.load(ROOT / "out/v15/H3/oof.npz")["fold"].astype(int)
# 가짜 H9 (b″·H7 점검과 같음)
H9DS = DS / "ntl-v15-h9-weights"
H9DS.mkdir(parents=True)
C9 = CFGP["h3s_h9"]
zb = np.load(ROOT / "out/v15/H3/s1042/oof.npz")
oof9 = zb["oof"].astype(np.float32).copy()
AD9, FAKE_TEST9 = {}, {}
for k in range(5):
    g = torch.Generator().manual_seed(9000 + k)
    state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in pm.named_parameters() if p.requires_grad}
    AD9[k] = H9DS / C9["file"].format(k=k)
    torch.save({"state": state, "cfg": {k_: CFGP[k_] for k_ in CFG_KEYS}, "labels": LABELS, "seed": 42, "fold": k}, AD9[k])
    with contextlib.redirect_stdout(io.StringIO()):
        P8["h3k_load_adapter"](pm, AD9[k], seed=42, fold=k)
        if k in (0, 1):
            oof9[fold_pc == k] = P8["predict_logits"](pm, ptok, cpu, train.text.values[fold_pc == k], tag="prep")
        FAKE_TEST9[k] = P8["predict_logits"](pm, ptok, cpu, test_texts, tag="prep")
np.savez(H9DS / C9["oof_file"], oof=oof9, y=zb["y"], fold=zb["fold"], ids=zb["ids"], labels=zb["labels"])
# 가짜 H5 (Llama 자리): 어댑터 5개, OOF = 진짜 H9 OOF 바탕에 fold 0·1 행만 그 어댑터로 계산한 값 (H5 학습 사본 입력 함수로)
z9r = np.load(ROOT / "out/v15/H9/ntl_lora_v15h9_oof.npz")
MIDS = DS / "ntl-v16-h5-weights"
MIDS.mkdir(parents=True)
oofmi = z9r["oof"].astype(np.float32).copy()
ADMI, FAKE_TESTMI, FAKE_DMI = {}, {}, {}
for k in range(5):
    g = torch.Generator().manual_seed(6000 + k)
    state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in mmi.named_parameters() if p.requires_grad}
    ADMI[k] = MIDS / CMI["file"].format(k=k)
    torch.save({"state": state, "cfg": dict(WANTMI, main_budget_h=10.0, lora_file_tag="v16h5"), "labels": LABELS, "seed": 42, "fold": k}, ADMI[k])
    with contextlib.redirect_stdout(io.StringIO()):
        PX["ll_load_adapter"](mmi, ADMI[k], fold=k)
    if k in (0, 1):
        oofmi[fold_pc == k] = ref_ll(mmi, tokmi, train.text.values[fold_pc == k])
    FAKE_TESTMI[k] = ref_ll(mmi, tokmi, test_texts)
    FAKE_DMI[k] = ref_ll(mmi, tokmi, dtest.text.astype(str).values)
np.savez(MIDS / CMI["oof_file"], oof=oofmi, test=np.zeros((3, 18), np.float32), y=z9r["y"], fold=z9r["fold"], ids=z9r["ids"], labels=z9r["labels"])
LL_OOF = oofmi.astype(np.float64)
REFMI = np.mean([FAKE_TESTMI[k] for k in range(5)], axis=0)
# 가짜 H11 (14B 자리)
K14 = ("echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id")
WANT14 = dict({k: CFGP[k] for k in K14}, **{k: C14[k] for k in ("struct", "keep_layers", "depths", "lora_pool_mode")})
oof14 = z9r["oof"].astype(np.float32).copy()
AD14, FAKE_TEST14, FAKE_D14 = {}, {}, {}
for k in range(5):
    g = torch.Generator().manual_seed(14000 + k)
    state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in m14.named_parameters() if p.requires_grad}
    AD14[k] = H11DS / C14["file"].format(k=k)
    torch.save({"state": state, "cfg": dict(WANT14, main_budget_h=11.0), "labels": LABELS, "seed": 42, "fold": k}, AD14[k])
    with contextlib.redirect_stdout(io.StringIO()):
        PX["h14_load_adapter"](m14, AD14[k], fold=k)
        if k in (0, 1):
            oof14[fold_pc == k] = P8["predict_logits"](m14, tok14, cpu, train.text.values[fold_pc == k], tag="prep")
        FAKE_TEST14[k] = P8["predict_logits"](m14, tok14, cpu, test_texts, tag="prep")
        FAKE_D14[k] = P8["predict_logits"](m14, tok14, cpu, dtest.text.astype(str).values, tag="prep")
np.savez(H11DS / C14["oof_file"], oof=oof14, test=np.zeros((3, 18), np.float32), y=z9r["y"], fold=z9r["fold"], ids=z9r["ids"], labels=z9r["labels"])
H14_OOF = oof14.astype(np.float64)
REF14 = np.mean([FAKE_TEST14[k] for k in range(5)], axis=0)
D4 = DS / "ntl-deberta-v11h4"
D4.mkdir(parents=True)
torch.manual_seed(0)
with contextlib.redirect_stdout(io.StringIO()):
    dm, dtok = P["build_deberta"](str(DEB), cpu)
with torch.no_grad():
    dm.head.weight.normal_(0, 0.5)
torch.save({"state": P["deb_state"](dm), "cfg": {k: v for k, v in CFGP.items() if k.startswith("deb_")}, "labels": LABELS}, D4 / P["DEB_FULL_FILE"])
os.symlink(ROOT / "out/v11/H4/kaggle_ds/ntl_deb_v11h4_oof.npz", D4 / P["DEB_OOF_FILE"])
XDS.mkdir(parents=True)
os.symlink(ROOT / "out/v15/R12/s_avg3/xenc_scores_clean_avg3.parquet", XDS / CFGP["b3_x_table"])
for seed in CFGP["b3_x_seeds"]:
    torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        xm_, _ = P["build_deberta"](str(DEB), cpu)
    with torch.no_grad():
        for p in xm_.backbone.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    xe = P["H22XEnc"](xm_.backbone, torch.randn(4, xm_.backbone.config.hidden_size) * 0.5, None)
    torch.save({"state": {k: (v.half() if v.is_floating_point() else v) for k, v in xe.state_dict().items()},
                "cfg": dict(h22_max_len=640, h22_infer_batch=32), "pairs": {n_: list(P["PAIRS"][n_]) for n_ in P["NAMES"]}, "seed": seed}, XDS / CFGP["b3_x_file"].format(seed=seed))
del dm, pm, m14, mmi, P, P8, PX
print(f"가짜 입력 폴더: {len([p for p in INP.rglob('*') if p.is_file() or p.is_symlink()])}개 파일 (4B·H3m 어댑터 없음) | {(time.time() - T0) / 60:.1f}분")

PATCH = {}


def run_cells(label, G, idxs, work):
    print(f"\n######## {label}: 셀 {idxs[0]} ~ {idxs[-1]} | 실행 폴더 {work.name} | {(time.time() - T0) / 60:.1f}분", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    buf = io.StringIO()
    err = None
    with contextlib.redirect_stdout(Tee(buf)):
        for i in idxs:
            try:
                if i in SPLIT and PATCH:
                    # H5·14B 셀: 정의 부분을 돌린 뒤 바꿔 끼우고 실행 부분을 돌림 (바꿔 끼울 함수가 셀 안에서 정의되므로)
                    a_, b_ = CODE[i].split(SPLIT[i], 1)
                    exec(compile(a_, f"<{label} cell {i} 정의>", "exec"), G)
                    G.update(PATCH)
                    exec(compile(SPLIT[i].lstrip("\n") + b_, f"<{label} cell {i} 실행>", "exec"), G)
                else:
                    exec(compile(CODE[i], f"<{label} cell {i}>", "exec"), G)
            except Exception as e:  # noqa: BLE001
                err = e
                print(f"[smoke] {label} 셀 {i} 예외: {type(e).__name__}: {str(e)[:200]}")
                break
            print(f"[smoke] {label} 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
    return buf.getvalue(), err


C3 = CFGP["h3s_cfgs"]


def lsm(x, t=1.0):
    x = x / t
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def mix_ok(G, w):
    """LoRA 자리 = lsm(Σ w · lsm(판독기, 각자 OOF 온도)) (H9 → H5 → 14B, 몫 0은 뺌, 몫 1 하나면 그대로). 블렌드·게이트 입력이 이 값."""
    rd = []
    for k_, o_, t_, T_ in (("H9", "h9_oof", "h9_test", "T_H9"), ("LL", "ll_oof", "ll_test", "T_LL"), ("H14", "h14_oof", "h14_test", "T_H14")):
        if w[k_]:
            rd.append((w[k_], lsm(G[o_], G[T_]), lsm(G[t_], G[T_])))
    if len(rd) == 1 and rd[0][0] == 1:
        eo, et = rd[0][1], rd[0][2]
    else:
        eo, et = lsm(sum(a_ * b_ for a_, b_, _ in rd)), lsm(sum(a_ * c_ for a_, _, c_ in rd))
    return (np.abs(G["lora_lp"] - eo).max() < 1e-9 and np.abs(G["lora_test_lp"] - et).max() < 1e-9 and G["oof_lps"]["lora"] is G["lora_lp"]
            and G["gate_oof_lps"][1] is G["lora_lp"] and G["gate_test_lps"][1] is G["lora_test_lp"] and G["weights"] == {"ng": 0.2, "lora": 0.6, "deb": 0.2}
            and (G["T_LL"] is not None) == bool(w["LL"]) and (G["T_H14"] is not None) == bool(w["H14"]) and G["T_H3M"] is None)


def cfg_ok(cfg, R, tag):
    c = C3[tag]
    return (R["pick"]["cfg"] == tag and cfg["h3s_mix"] == c["mix"] and cfg["b3_x_T"] == c["T_full"] and cfg["h3s_expect"] == c["expect"]
            and R["x_test"]["T"] == c["T_full"] and R["oof_check"]["expect"]["sk"] == c["expect"]["sk"])


def state_ok(txt, err, R_, w_, tag, llv=None, h14=(0, 1, 2, 3, 4), refmi=None, ref14=None):
    """끝까지 감, 구성 tag, H5·14B 씀 여부와 끝낸 fold, test 로짓 = 따로 계산한 fold 평균, 섞기 식, 제출 파일."""
    G_ = G
    r = (err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and cfg_ok(G_["_cfg_end"], R_, tag) and mix_ok(G_, C3[tag]["mix"])
         and R_["ll"]["used"] is (llv is not None) and R_["h14"]["used"] is (h14 is not None) and pd.read_parquet(w_ / "submission.parquet").shape[1] == 2)
    if llv is not None:
        refm = np.mean([(refmi or FAKE_TESTMI)[k] for k in llv], axis=0)
        r = r and R_["ll"]["folds_done"] == list(llv) and np.abs(G_["ll_test"] - refm).max() < 1e-4 and np.abs(G_["ll_oof"] - LL_OOF).max() == 0
    else:
        r = r and G_["ll_oof"] is None and G_["T_LL"] is None
    if h14 is not None:
        ref = np.mean([(ref14 or FAKE_TEST14)[k] for k in h14], axis=0)
        r = r and R_["h14"]["folds_done"] == list(h14) and np.abs(G_["h14_test"] - ref).max() < 1e-5
    else:
        r = r and G_["h14_oof"] is None
    return bool(r)


MARKS = ["ngram", "deberta", "h3s_start", "prep8", "h9_start", "h9_ready", "h9", "ll_start", "ll_ready", "ll", "h14_start", "h14_ready", "h14", "gate", "xslot", "submission", "end"]
wa = WORK / "run_A"
os.environ["NTL_WORK"] = str(wa)
G = {"__name__": "__main__"}
txt, err = run_cells("A 전체", G, sorted(CODE), wa)
G["_cfg_end"] = dict(G["CFG"])
(WORK / "smoke_ll_A_log.txt").write_text(txt, encoding="utf-8")
print("\n== A 점검 ==")
R = json.load(open(wa / "h3s_report.json"))
check("A1 모든 셀이 순서대로 끝남, 끝 표시, 실패 표시 없음", err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt, str(err))
check("A2 구간 표시 순서 (준비 → H9 → H5 → 14B → 게이트)", list(R["marks"]) == MARKS, str(list(R["marks"])))
check("A3 4B·H3m 몸통·어댑터를 읽지 않음 (입력에 어댑터 없음), lora_oof·lora_test = 0 자리 표시, H3m OOF·test 없음, 몸통 올림 = H9 둘·H5 둘·14B 하나",
      "v18-H2: 4B 추론 뺌" in txt and "v18-H2: H3m 추론 뺌" in txt and R["folds"] == []
      and not np.any(G["lora_oof"]) and not np.any(G["lora_test"]) and G["h3m_oof"] is None and txt.count("[H3K] 판독기 올림") == 2 and txt.count("[H3] H5 판독기 올림") == 2
      and txt.count("14B 판독기 올림") == 1 and [sum(1 for k_ in R["build"] if f"_{n_}_" in k_) for n_ in ("h9", "ll", "h14")] == [2, 2, 1] and len(R["build"]) == 5,
      str(sorted(R.get("build", {}))))
llv = R["ll"]
check("A4 H5(단위 = 장치마다 하나): 검증 단위 0 fold 0·단위 1 fold 1 일치 1.0·비정상 0·은닉 NaN 0 → k = 5, 계획 {0: [0, 2, 4], 1: [1, 3]}, fold 5개, 몸통 파일 대조 기록",
      llv["used"] is True and llv["units"] == [["cpu"], ["cpu"]] and llv["plan"] == {"0": [0, 2, 4], "1": [1, 3]} and llv["folds_done"] == [0, 1, 2, 3, 4]
      and llv["skipped"] == [] and llv["dropped"] == [] and llv["k_rule"]["k"] == 5
      and [(llv["check"][u]["fold"], llv["check"][u]["re_top1_agree"], llv["check"][u]["re_zero_rows"], llv["check"][u]["re_h_nonfinite"]) for u in ("0", "1")] == [(0, 1.0, 0, 0), (1, 1.0, 0, 0)]
      and llv["check"]["0"]["re_h_maxabs"] > 0 and "base_files" in llv and llv["base_files"]["ok"] is False, f"k 규칙 {llv.get('k_rule')} | 몸통 파일(작은 모델이라 다름) {llv.get('base_files', {}).get('ok')}")
zm = np.load(wa / "h2_ll_test_logits.npz")
check("A5 H5 fold별 test 로짓 = H5 학습 사본 입력 함수로 따로 계산한 값(1e-4), H5 test = fold 평균, H5 OOF = 가짜 H5 OOF",
      [int(k) for k in zm["fold_k"]] == [0, 1, 2, 3, 4] and all(np.abs(zm["ll_folds"][k] - FAKE_TESTMI[k]).max() < 1e-4 for k in range(5))
      and np.abs(G["ll_test"] - REFMI).max() < 1e-4 and np.abs(G["ll_oof"] - LL_OOF).max() == 0, f"최대 차이 {max(np.abs(zm['ll_folds'][k] - FAKE_TESTMI[k]).max() for k in range(5)):.2e}")
check("A6 구성 r_h9_ll_h14: 가중·X T·OOF 기대값이 CFG에, LoRA 자리 = lsm(w · H9 + w · H5 + w · 14B), 14B fold 5개 = 따로 계산한 값, 제출 파일 (3, 2), 알림 없음, H5·14B 기록 줄",
      state_ok(txt, err, R, wa, "r_h9_ll_h14", llv=(0, 1, 2, 3, 4)) and R["mix"]["w"] == C3["r_h9_ll_h14"]["mix"] and pd.read_parquet(wa / "submission.parquet").shape == (3, 2)
      and R["notes"] == [] and "[H3] H5: 씀 True" in txt and "[H7] 14B: 씀 True" in txt and "[H3] 숨은 test 판독기 추론 합 예상" in txt,
      f"가중 {R['mix']} | OOF 점검 {R['oof_check'].get('ok')} (가짜 H5 OOF라 기대값과 다를 수 있음) | 알림 {R['notes']}")
bm = llv.get("batch") or {}
check("A7 H5 토크나이저 점검 기록 ok, 예측마다 배치 기록(예산 16 x 512, OOM 쪼갬 0)",
      (llv.get("tok") or {}).get("ok") is True and set(bm) == {"ll_re_fold0", "ll_re_fold1"} | {f"ll_test_fold{k}" for k in range(5)}
      and all(v["split_oom"] == 0 and v["budget"] == 16 * 512 and v["max_tokens"] <= 16 * 512 for v in bm.values()) and "[H3] H5 배치:" in txt, str(bm.get("ll_re_fold0")))

TAIL = [i for i in sorted(CODE) if i >= IRUN]
REST = [i for i in TAIL if i >= IMI]


def reset(work):
    G.update(WORK_DIR=work)
    G["H3"].update(folds=[], skipped=[], notes=[], marks={k: v for k, v in G["H3"]["marks"].items() if k in ("ngram", "deberta")})
    for k in ("build", "folds_done", "oof_check", "oof_x", "test", "recheck", "oof", "env", "segments_s", "submission", "rerun_est_h", "x_test", "xenc",
              "peak_alloc_gib", "peak_alloc_gib_h9", "weights", "dtype_check", "pick", "est_h", "mix", "h9", "ll", "h14"):
        G["H3"].pop(k, None)
    for k in ("h9_oof", "h9_test", "T_H9", "ll_oof", "ll_test", "T_LL", "h14_oof", "h14_test", "T_H14"):
        G.pop(k, None)
    G["BAD_LOGITS"].clear()


def run_split(label, work, before_ll=None, patch=None, before_h9=None):
    """준비·H9 실행 셀 → (설정 바꾸기) → H5 셀부터 끝(바꿔 끼우기). 설정·바꿔 끼운 것은 끝나고 되돌림."""
    reset(work)
    save = dict(G["CFG"])
    real_find_ = G["find_optional"]
    if before_h9:
        before_h9()
    t1, e1 = run_cells(label + " (준비·H9)", G, [IRUN, IH9], work)
    G["find_optional"] = real_find_
    if callable(before_ll):
        before_ll()
    elif before_ll:
        G["CFG"].update(before_ll)
    olds = {k: G[k] for k in (patch or {}) if k in G}
    PATCH.update(patch or {})
    t2, e2 = (run_cells(label + " (H5 ~ 끝)", G, REST, work) if e1 is None else ("", None))
    PATCH.clear()
    G.update(olds)
    G["_cfg_end"] = dict(G["CFG"])
    G["CFG"].clear()
    G["CFG"].update(save)
    R_ = json.load(open(work / "h3s_report.json")) if (work / "h3s_report.json").exists() else {}
    return t1 + t2, e1 or e2, R_


real_find = G["find_optional"]
real_ll_timed = G["ll_timed_predict"]
real_h14_timed = G["h14_timed_predict"]
print("\n== H5 경우 점검 ==")


# ---- R: H5 검증 일치 미달 (검증 로짓을 섞어 1순위를 바꿈) → H5 없이 r_h9_h14
def scramble_re(model, tok, device, texts, tag):
    out, s = real_ll_timed(model, tok, device, texts, tag)
    return (np.roll(out, 1, axis=1) if tag.startswith("ll_re") else out), s


wR = WORK / "run_R"
txt, err, RR = run_split("R H5 일치 미달", wR, patch=dict(ll_timed_predict=scramble_re))
check("R H5 검증 일치가 기준 미만이면 H5 test 추론 없이 구성 r_h9_h14(H9 / 14B 다시 정규화), 14B는 그대로 씀, 끝까지 감",
      state_ok(txt, err, RR, wR, "r_h9_h14") and RR["ll"]["folds"] == [] and "H5 안 씀" in txt and RR["ll"]["check"]["0"]["re_top1_agree"] < 0.98, f"{RR.get('pick')}")
# ---- R2: 첫 계산 dtype에서 검증 일치 미달 → 몸통을 내리고 다음 dtype으로 다시 올려 통과 → H5 씀 (GPU의 nf4-fp16 → nf4-bf16 길; CPU는 cpu 두 번)
_r2_calls = [0]
_r2_lock = threading.Lock()


def scramble_first_try(model, tok, device, texts, tag):
    out, s = real_ll_timed(model, tok, device, texts, tag)
    if tag.startswith("ll_re"):
        with _r2_lock:
            _r2_calls[0] += 1
            first = _r2_calls[0] <= 2   # 첫 시도의 단위 둘
        if first:
            out = np.roll(out, 1, axis=1)
    return out, s


wR2 = WORK / "run_R2"
txt, err, RR2 = run_split("R2 첫 dtype 미달 → 둘째 dtype", wR2, before_mi=lambda: G["CFG"].update(ll=dict(G["CFG"]["ll"], cpu_modes=["cpu", "cpu"])),
                          patch=dict(ll_timed_predict=scramble_first_try))
tr2 = RR2.get("ll", {}).get("tries", [])
check("R2 첫 계산 dtype 검증이 미달이면 몸통을 내리고 다음 dtype으로 다시 올려 검증, 통과하면 H5 fold 5개로 r_h9_ll_h14, 시도 기록 2개(미달·통과), 알림 '다시 올림', 몸통 올림 넷",
      state_ok(txt, err, RR2, wR2, "r_h9_ll_h14", llv=(0, 1, 2, 3, 4)) and [(t_["mode"], t_["ok"]) for t_ in tr2] == [("cpu", False), ("cpu", True)]
      and any("다시 올림" in s_ for s_ in RR2["notes"]) and txt.count("[H3] H5 판독기 올림") == 4 and "ll_ready1" in RR2["marks"],
      f"시도 {[(t_['mode'], t_['ok']) for t_ in tr2]} | 알림 {RR2.get('notes')}")
# ---- TK: 토크나이저 어긋남 → H5 없이
wTK = WORK / "run_TK"
txt, err, RTK = run_split("TK H5 토크나이저 어긋남", wTK, before_ll=lambda: G["CFG"].update(ll=dict(G["CFG"]["ll"], tok_check={"\n\n": [781, 781]})))
check("TK H5 토크나이저 점검이 어긋나면 몸통을 올리지 않고 H5 없이 r_h9_h14, 알림 'H3 H5 쓰지 못함'",
      state_ok(txt, err, RTK, wTK, "r_h9_h14") and not any("_ll_" in k_ for k_ in RTK["build"]) and any("H3 H5 쓰지 못함" in s_ for s_ in RTK["notes"]), str(RTK.get("notes")))


# ---- T: H5 시간 규칙 (검증 속도를 100초/행으로 부풀려 fold 하나 약 300초, 남은 시간 450초 → 단위마다 1 → k = 2)
def slow_ll(model, tok, device, texts, tag):
    out, s = real_ll_timed(model, tok, device, texts, tag)
    return out, (s + 100.0 * len(texts)) if tag.startswith("ll_re") else s


def res14_s():
    """R22: H5 시간 규칙이 남겨 두는 14B fold 3개 몫(초), 커널 식과 따로 계산."""
    c = G["CFG"]
    return c["r22_h14_fixed_s"] + c["r22_h14_folds"] * (len(G["test"]) * c["r22_h14_s_per_row"] + c["r22_h14_load_s"])


def set_budget(extra_s, rest_key, reserve=False):
    def f():
        G["CFG"]["h3s_budget_h"] = (time.time() - G["T0"]) / 3600 + G["CFG"][rest_key] + (extra_s + (res14_s() if reserve else 0.0)) / 3600
    return f


wT = WORK / "run_T"
txt, err, RT = run_split("T H5 시간 규칙 k=2 (R22 14B 몫 뺀 뒤)", wT, before_ll=set_budget(450.0, "ll_rest_h", reserve=True), patch=dict(ll_timed_predict=slow_ll))
check("T 남은 시간(14B fold 3개 몫 R22를 뺀 값)이 단위마다 fold 1개분이면 H5 k = 2: fold 0·1만, H5 test = 두 fold 평균, k 규칙에 14B 몫 기록; 14B는 자기 시간 규칙대로",
      RT.get("ll", {}).get("k_rule", {}).get("k") == 2 and RT["ll"]["plan"] == {"0": [0], "1": [1]} and abs(RT["ll"]["k_rule"]["reserve14_h"] * 3600 - res14_s()) < 1e-6
      and state_ok(txt, err, RT, wT, RT["pick"]["cfg"], llv=(0, 1), h14=tuple(RT["h14"]["folds_done"]) if RT["h14"]["used"] else None)
      and RT["pick"]["cfg"].startswith("r_h9_ll"), f"H5 k 규칙 {RT['ll'].get('k_rule')} | 구성 {RT['pick']['cfg']} | 14B k {RT['h14'].get('k_rule', {}).get('k')}")


# ---- R22: 14B 시간 규칙 — fold 5개가 안 들어가면(들어가는 수 4) fold 3 (검증 속도를 1000초/행으로 부풀려 fold 하나 약 3000초, 남은 시간 약 13,500초)
def slow_h14(model, tok, device, texts, tag):
    out, s = real_h14_timed(model, tok, device, texts, tag)
    return out, (s + 1000.0 * len(texts)) if tag.startswith("h14_re") else s


def budget_r22():
    G["CFG"]["h3s_budget_h"] = (time.time() - G["T0"]) / 3600 + G["CFG"]["h14_rest_h"] + 13500.0 / 3600


wR22 = WORK / "run_R22"
txt, err, RR22 = run_split("R22 14B fold 3", wR22, before_ll=budget_r22, patch=dict(h14_timed_predict=slow_h14))
k22 = RR22.get("h14", {}).get("k_rule", {})
check("R22 14B: 들어가는 fold 4개(5개 안 됨) → fold 3개(0·1·2)만, H5는 fold 5개 그대로, 구성 r_h9_ll_h14, 14B test = 세 fold 평균",
      k22.get("k_fit") == 4 and k22.get("k") == 3 and k22.get("r22_cap") == 3 and state_ok(txt, err, RR22, wR22, "r_h9_ll_h14", llv=(0, 1, 2, 3, 4), h14=(0, 1, 2)),
      f"14B k 규칙 {k22} | H5 k {RR22.get('ll', {}).get('k_rule', {}).get('k')}")
wT0 = WORK / "run_T0"
txt, err, RT0 = run_split("T0 시간 없음", wT0, before_ll=set_budget(-60.0, "ll_rest_h"))
check("T0 남은 시간이 없으면 H5 k = 0 → H5 없이, 14B도 k = 0 → 14B 없이 → 구성 r_h9(H9 단독 + X), 끝까지 감",
      state_ok(txt, err, RT0, wT0, "r_h9", llv=None, h14=None) and RT0["ll"]["k_rule"]["k"] == 0 and RT0["h14"]["k_rule"]["k"] == 0, f"{RT0.get('pick')}")
# ---- E1: H5 어댑터 하나 없음
wE1 = WORK / "run_E1"
txt, err, RE1 = run_split("E1 H5 어댑터 없음", wE1, patch=dict(find_optional=lambda n_: None if n_ == ADMI[3].name else real_find(n_)))
check("E1 H5 어댑터 하나(fold 3)가 없으면 몸통을 올리지 않고 구성 r_h9_h14로 끝까지 감, 알림 'H3 H5 쓰지 못함'",
      state_ok(txt, err, RE1, wE1, "r_h9_h14") and not any("_ll_" in k_ for k_ in RE1["build"]) and any("H3 H5 쓰지 못함" in s_ for s_ in RE1["notes"]), str(RE1.get("notes")))
# ---- E2: H5 몸통 없음
wE2 = WORK / "run_E2"
os.environ["NTL_LL_BASE"] = str(WORK / "no_such_base")
txt, err, RE2 = run_split("E2 H5 몸통 없음", wE2)
os.environ["NTL_LL_BASE"] = str(TINYMI)
check("E2 H5 몸통 올리기가 실패하면 H5 없이 r_h9_h14로 끝까지 감, 알림", state_ok(txt, err, RE2, wE2, "r_h9_h14") and any("H3 H5 쓰지 못함" in s_ for s_ in RE2["notes"]), str(RE2.get("notes")))


# ---- Z: H5 test fold 2에 비정상 로짓 행
def bad_ll(model, tok, device, texts, tag):
    out, s = real_ll_timed(model, tok, device, texts, tag)
    if tag == "ll_test_fold2":
        G["BAD_LOGITS"][tag] = G["BAD_LOGITS"].get(tag, 0) + 1
        out = out.copy()
        out[0] = 0
    return out, s


wZ = WORK / "run_Z"
txt, err, RZ = run_split("Z H5 test 비정상 fold", wZ, patch=dict(ll_timed_predict=bad_ll))
check("Z H5 test 로짓에 비정상 행이 있는 fold 2는 평균에서 빼고 fold 0·1·3·4로 H5 test, 알림, 구성 r_h9_ll_h14",
      state_ok(txt, err, RZ, wZ, "r_h9_ll_h14", llv=(0, 1, 3, 4)) and [d["fold"] for d in RZ["ll"]["dropped"]] == [2] and any("H5 fold 2 뺌" in s_ for s_ in RZ["notes"]), str(RZ["ll"].get("dropped")))


# ---- F: H5 단위 1 스레드 실패 → 단위 0에서 이어 돌림
def fail_unit1(model, tok, device, texts, tag):
    if threading.current_thread().name == "ll_unit1":
        raise RuntimeError("점검용 가짜 실패 (H5 단위 1)")
    return real_ll_timed(model, tok, device, texts, tag)


wF = WORK / "run_F"
txt, err, RF = run_split("F H5 단위 1 실패", wF, patch=dict(ll_timed_predict=fail_unit1))
check("F H5 단위 1 스레드가 실패하면 fold 1·3을 단위 0에서 이어 돌림, H5 test = 따로 계산한 값, 구성 r_h9_ll_h14",
      state_ok(txt, err, RF, wF, "r_h9_ll_h14", llv=(0, 1, 2, 3, 4)) and sorted(f["fold"] for f in RF["ll"]["folds"] if f.get("rescued_from") == 1) == [1, 3]
      and any("H3 H5 이어 돌림" in s_ for s_ in RF["notes"]), str(RF.get("notes")))


# ---- S: H5 예산 쪼갬 + OOM 쪼갬
def oom_fwd(model, ids, mask, pool):
    if ids.shape[0] > 3:
        raise torch.OutOfMemoryError("점검용 가짜 OOM (H5, 3행 넘는 배치)")
    return model(ids, mask, pool)


wS = WORK / "run_S"
txt, err, RS = run_split("S H5 예산·OOM 쪼갬", wS, before_ll=lambda: G["CFG"].update(ll=dict(G["CFG"]["ll"], tok_budget=600)), patch=dict(_ll_fwd=oom_fwd))
bS = (RS.get("ll") or {}).get("batch") or {}
check("S H5 배치: 폭 x 행 수 > 예산이면 반으로 쪼개고, OOM 난 배치는 반으로 나눠 다시 → 끝까지, H5 test = 따로 계산한 값(1e-4), 검증 일치 1.0, OOM 알림",
      state_ok(txt, err, RS, wS, "r_h9_ll_h14", llv=(0, 1, 2, 3, 4)) and bS["ll_re_fold0"]["split_budget"] > 0 and bS["ll_re_fold0"]["split_oom"] > 0
      and all(v["max_rows"] <= 3 for v in bS.values()) and RS["ll"]["check"]["0"]["re_top1_agree"] == 1.0 and any("H3 H5 OOM" in s_ for s_ in RS["notes"]), str(bS.get("ll_re_fold0")))
# ---- H: H9 없음 → r_ll_h14 (H9 어댑터 하나 숨김은 H9 셀 전에)
wH = WORK / "run_H"
txt, err, RH = run_split("H H9 없음", wH, before_h9=lambda: G.update(find_optional=lambda n_: None if n_ == AD9[3].name else real_find(n_)))
check("H H9를 못 쓰면 구성 r_ll_h14(H9 몫을 빼고 다시 정규화), H5·14B 씀, 끝까지 감",
      state_ok(txt, err, RH, wH, "r_ll_h14", llv=(0, 1, 2, 3, 4)) and RH["h9"]["used"] is False and C3["r_ll_h14"]["mix"]["H9"] == 0, f"{RH.get('pick')}")
# ---- X: 14B 없음 → r_h9_ll
wX = WORK / "run_X"
os.environ["NTL_H14_BASE"] = str(WORK / "no_such_base")
txt, err, RX = run_split("X 14B 없음", wX)
os.environ["NTL_H14_BASE"] = str(TINY14)
check("X 14B를 못 쓰면 구성 r_h9_ll(H9 / H5 다시 정규화), 끝까지 감", state_ok(txt, err, RX, wX, "r_h9_ll", llv=(0, 1, 2, 3, 4), h14=None), f"{RX.get('pick')}")
# ---- Z0: 셋 다 없음 → 커널 실패
wZ0 = WORK / "run_Z0"
os.environ.update(NTL_H14_BASE=str(WORK / "no_such_base"), NTL_LL_BASE=str(WORK / "no_such_base"))
txt, err, RZ0 = run_split("Z0 셋 다 없음", wZ0, before_h9=lambda: G.update(find_optional=lambda n_: None if n_ == AD9[3].name else real_find(n_)))
os.environ.update(NTL_H14_BASE=str(TINY14), NTL_LL_BASE=str(TINYMI))
check("Z0 H9·H5·14B를 모두 못 쓰면 블렌드 셀에서 '== H3S FAIL == (판독기 없음)'으로 멈춤, 제출 파일 없음",
      err is not None and "판독기가 없습니다" in str(err) and "== H3S FAIL == (판독기 없음)" in txt and not (wZ0 / "submission.parquet").exists(), f"{type(err).__name__}: {str(err)[:120]}")
# ---- B: 몸통 찾기 (llama·14b-base·8b-base·4b-base가 함께 있을 때)
BI = WORK / "input_B"
for sub_, mt in (("qwen-3/transformers/14b-base/1", "qwen3"), ("qwen-3/transformers/4b-base/1", "qwen3"), ("qwen-3/transformers/8b-base/1", "qwen3"),
                 ("../datasets/blkbeansoymilk/ntl-llama31-8b-base", "llama")):
    (BI / "models" / sub_).mkdir(parents=True)
    (BI / "models" / sub_ / "config.json").write_text(json.dumps(dict(model_type=mt)))
save_env = {k: os.environ.pop(k, None) for k in ("NTL_BASE_MODEL", "NTL_H14_BASE", "NTL_LL_BASE")}
save_root = G["INPUT_ROOT"]
G["INPUT_ROOT"] = BI
got8, got14, gotmi = G["h3k_find_base"](), G["h14_find_base"](), G["ll_find_base"]()
G["INPUT_ROOT"] = save_root
os.environ.update({k: v for k, v in save_env.items() if v is not None})
check("B 입력에 Qwen 4b·8b·14b-base와 Llama 데이터셋이 함께 있으면 8B = 8b-base, 14B = 14b-base, H5 = ntl-llama31-8b-base",
      got8.endswith("/8b-base/1") and got14.endswith("/14b-base/1") and gotmi.endswith("/ntl-llama31-8b-base"), f"{got8} | {got14} | {gotmi}")
del G

# ---- D: 채점 재실행 길 (test 240행, 장치 하나)
INP_D = WORK / "input_D"
(INP_D / "competitions/name-that-llm").mkdir(parents=True)
os.symlink(ROOT / "data/name-that-llm/train.csv", INP_D / "competitions/name-that-llm/train.csv")
dtest[["id", "text"]].to_csv(INP_D / "competitions/name-that-llm/test.csv", index=False)
os.symlink(INP / "datasets", INP_D / "datasets")
wd = WORK / "run_D"
os.environ.update(NTL_INPUT=str(INP_D), NTL_WORK=str(wd), KAGGLE_IS_COMPETITION_RERUN="1", NTL_CFG=json.dumps(dict(force_lora=True)))
G = {"__name__": "__main__"}
txt, err = run_cells("D test 240행", G, sorted(CODE), wd)
G["_cfg_end"] = dict(G["CFG"])
(WORK / "smoke_ll_D_log.txt").write_text(txt, encoding="utf-8")
RD = json.load(open(wd / "h3s_report.json")) if (wd / "h3s_report.json").exists() else {}
check("D1 끝까지 감, 장치 하나: H9 5 → H5 단위 하나 fold 5개 → 14B 단위 하나 fold 5개, 구성 r_h9_ll_h14, test 240행, H5·14B test = 따로 계산한 값",
      err is None and "== H3S DONE ==" in txt and "FAIL ==" not in txt and "FAILED" not in txt and RD.get("rerun") is True and RD["pick"]["cfg"] == "r_h9_ll_h14"
      and RD["ll"]["units"] == [["cpu"]] and RD["ll"]["plan"] == {"0": [0, 1, 2, 3, 4]} and all(f["test_rows"] == len(dtest) for f in RD["ll"]["folds"])
      and RD["h14"]["units"] == [["cpu"]] and RD["h9"]["folds_done"] == [0, 1, 2, 3, 4] and RD["h14"]["folds_done"] == [0, 1, 2, 3, 4]
      and np.abs(G["ll_test"] - np.mean([FAKE_DMI[k] for k in range(5)], axis=0)).max() < 1e-4
      and np.abs(G["h14_test"] - np.mean([FAKE_D14[k] for k in range(5)], axis=0)).max() < 1e-4, str(err))
subd = pd.read_parquet(wd / "submission.parquet")
check("D2 LoRA 자리 식(구성 r_h9_ll_h14) · X 슬롯 적용 · 중심화·Sinkhorn이 이어지고 submission.parquet (240행, 2)",
      mix_ok(G, C3["r_h9_ll_h14"]["mix"]) and RD["x_test"]["x_total"] > 0 and subd.shape == (len(dtest), 2) and (subd.model.map(G["L2I"]).values == G["final_lp"].argmax(1)).all(),
      f"X {RD['x_test'].get('x_total')}개, 라벨 {subd.model.nunique()}종")
print(f"D 시간(초): {RD.get('segments_s')}")
print(f"\n최대 메모리(RSS) {rss_gb():.2f}GB")
print(f"== SMOKE LL {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if ok else 1)
