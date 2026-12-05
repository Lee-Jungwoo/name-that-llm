# VM 안에서 도는 "추론만" 실행 (재는 일 v15-R13, MODE=px. R8 것에서 실행 사본 이름만 고침): 실행 사본 clean_ep2.ipynb의 정의 셀 원문을 exec하고, 학습을 마친 가중치
# (xenc_clean_ep2_seed42.pt)로 대리 순서쌍만 순전파합니다. 계산은 실행 사본 안의 r8_px_run 그대로입니다(학습 실행의 끝과 같은 함수).
# 사용: python vm_px.py [<실행 사본>]   환경 변수가 없으면 Colab 준비 셀의 값(NTL_INPUT=/content/data 등)을 넣습니다.
# 산출: WORK_DIR/r8_pxs_<이름>.parquet, times_px.json. 끝 표시 "== R8 PX DONE ==", 실패 "== R8 PX FAIL ==".
import builtins, json, os, re, sys, traceback

nb = sys.argv[1] if len(sys.argv) > 1 else "/content/run/clean_ep2.ipynb"
cells = ["".join(c["source"]) for c in json.load(open(nb, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
prep = next(s for s in cells if s.startswith("# Colab 전용 준비"))
for k, v in (("NTL_INPUT", "/content/data"), ("NTL_DEB_MODEL", "/content/data/ntl_deb_base"), ("NTL_WORK", "/content/out"),
             ("NTL_CFG", re.search(r"NTL_CFG='(\{.*\})'", prep).group(1)), ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")):
    os.environ.setdefault(k, v)
os.makedirs(os.environ["NTL_WORK"], exist_ok=True)
HEADS = ("import gc, glob, json", "import torch\n", "COMP = locate_competition_dir()", "# v11-H4: 파일 이름을 deb_file_tag로", "# v14-H22: 쌍 교차 인코더 정의")
g = {"__name__": "__main__", "__builtins__": builtins}
try:
    for s in cells:
        if s.startswith(HEADS):
            exec(compile(s, "<cell>", "exec"), g)
    exec(compile('''
device = pick_device()
print("device", device, "| torch", torch.__version__, "| transformers", __import__("transformers").__version__,
      "| GPU", torch.cuda.get_device_name(0) if device.type == "cuda" else None, flush=True)
model18, dtok = build_deberta(find_deberta(), device)
xenc = H22XEnc(model18.backbone, torch.zeros(len(H22_NAMES), model18.backbone.config.hidden_size), model18.amp_dtype).to(device)
del model18
wfile = h22_find(H22_FILES["weights"])
print(f"가중치 {wfile} | md5 {h22_md5(wfile)} | seed {H22_SEED}", flush=True)
h22_load_weights(xenc, wfile)  # strict, 쌍·seed 확인
xenc.eval()
info = r8_px_run(xenc, dtok, device)
with open(WORK_DIR / "times_px.json", "w") as f:
    json.dump(dict(weights=str(wfile), weights_md5=h22_md5(wfile), device=str(device), torch=torch.__version__,
                   transformers=__import__("transformers").__version__, r8_px=info, total_min=(time.time() - T0) / 60), f, ensure_ascii=False, indent=1, default=float)
print("== R8 PX DONE ==", sorted(info), elapsed(), flush=True)
''', "<px>", "exec"), g)
except BaseException as e:  # noqa: BLE001
    traceback.print_exc()
    print(f"== R8 PX FAIL == {type(e).__name__}: {e}", flush=True)
    sys.exit(1)
