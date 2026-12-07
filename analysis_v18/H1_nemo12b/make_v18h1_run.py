"""실험 v18-H1 (design.md 3·4·5장): v16-H6 실행 사본(make_v16h6_run.py가 만드는 것) -> v18-H1 실행 사본 train_v18h1_run.py.
v16-H6 사본·원본은 고치지 않고 문자열 치환으로 만듭니다. 치환은 모두 정한 횟수만 맞아야 합니다. 바꾼 줄에는 "V18H1:" 주석.

v16-H6 대비 바꾸는 것 = 백본 키우기(Mistral-7B-v0.3 앞 24층 -> Mistral-Nemo-Base-2407 앞 27층, H11 설정 묶음 27층·깊이):
  1) 구조 L27A: 40층 중 앞 27층, 깊이 [2, 4, 6, 8, 12, 16, 20, 27], LoRA q·k·v·o 108개, 학습 파라미터 14,090,258, 남는 키 (40 - 27) x 9 + 1 = 118
  2) 토크나이저 Tekken: BOS 1, 패딩 2, "\n\n" = [1267], "Hello world" = [22177, 4304], 어휘 131,072 (T5b)
  3) 탐침 후보 P3(8x1 켬)·P2(4x2 켬), 상한 21.0GiB(L4 호환, R21). 둘 다 넘으면 A100 상한(전체 x 0.85)으로 고르고 l4_ok false.
     이어 하는 GPU가 30GiB 아래(L4)인데 probe.json l4_ok false면 "== V18H1 L4 NO ==" 종료 코드 1
  4) 곡선 참고 줄 = H11(14B 27층) 같은 점 (기록만). 멈춤 규칙(발산 + 학습 EMA, R1′)·예산 10시간은 H6 그대로
  5) 이름: V16H6 -> V18H1, v16h6 -> v18h1, out/v16/H6 -> out/v18/H1
사용: make_v18h1_run.py <train_h3.py> <실행 사본 .py>
"""
import ast
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src, dst = sys.argv[1], sys.argv[2]
tmp = Path(dst).with_suffix(".h6tmp.py")
Path(dst).parent.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, str(HERE.parents[1] / "analysis_v16/H6_family2/make_v16h6_run.py"), src, str(tmp)], check=True, stdout=subprocess.DEVNULL)
s = tmp.read_text(encoding="utf-8")
tmp.unlink()
H6_MD5 = hashlib.md5(s.encode()).hexdigest()
assert H6_MD5 == "275e2cc87f4f5efd2afacf8c40274908", f"v16-H6 실행 사본이 design.md 3장 판과 다릅니다: {H6_MD5}"


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


# 0. 이름
assert s.count("V16H6") == 63 and s.count("v16h6") == 16 and s.count("out/v16/H6") == 2, (s.count("V16H6"), s.count("v16h6"), s.count("out/v16/H6"))
s = s.replace("V16H6", "V18H1").replace("v16h6", "v18h1").replace("out/v16/H6", "out/v18/H1")
s = ("# V18H1: 실험 v18-H1 Colab 실행 사본. analysis_v18/H1_nemo12b/make_v18h1_run.py가 v16-H6 실행 사본(md5 " + H6_MD5
     + ")에서 만듦(V16H6 이름은 모두 V18H1로 바꿈). Mistral-Nemo-Base-2407 앞 27층 + lr 1e-4·warmup 10%·1 epoch. 직접 고치지 마세요.\n" + s)

# 1. 구조 L27A (L24A 자리를 바꿈)
rep('ap.add_argument("--struct", choices=["L24M", "L18A", "L24A"], default=None)',
    'ap.add_argument("--struct", choices=["L24M", "L18A", "L27A"], default=None)  # V18H1: L24A -> L27A')
rep('assert ARGS.stage == "main" and ARGS.struct == "L24A", "V18H1는 main L24A만"',
    'assert ARGS.stage == "main" and ARGS.struct == "L27A", "V18H1는 main L27A만"  # V18H1')
rep('''    "L24A": dict(keep_layers=24, depths=[2, 4, 6, 8, 12, 16, 20, 24], echo_input=True,
                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                 # V18H1: Mistral-7B-v0.3 32층 중 앞 24층. 학습 파라미터는 같음(q·o 4,096->4,096, k·v 4,096->1,024), 남는 키 (32 - 24) x 9 + 1 = 73
                 h3_expect=dict(model_type="mistral", hidden_size=4096, num_hidden_layers=32, keep=24, n_linear4bit=0, n_lora=96,
                                n_trainable=10878994, missing=0, unexpected=8 * 9 + 1)),''',
    '''    # V18H1 (design.md 3장): Mistral-Nemo-Base-2407 40층 중 앞 27층, head_dim 128 (q 5,120->4,096, k·v 5,120->1,024, o 4,096->5,120)
    #     층당 LoRA 16 x (9,216 + 6,144 + 6,144 + 9,216) = 491,520 x 27 + LayerNorm 10,240 x 8 + 머리 5,120 x 8 x 18 + 18 = 14,090,258
    #     남는 키 (40 - 27) x 9 + 1(lm_head) = 118 (VM은 safetensors 5개 모두)
    "L27A": dict(keep_layers=27, depths=[2, 4, 6, 8, 12, 16, 20, 27], echo_input=True,
                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                 h3_expect=dict(model_type="mistral", hidden_size=5120, num_hidden_layers=40, keep=27, n_linear4bit=0, n_lora=108,
                                n_trainable=14090258, missing=0, unexpected=13 * 9 + 1)),''')
rep('os.environ.setdefault("NTL_BASE_MODEL", "/content/models/Mistral-7B-v0.3")  # V18H1',
    'os.environ.setdefault("NTL_BASE_MODEL", "/content/models/Mistral-Nemo-Base-2407")  # V18H1')

# 2. 토크나이저 Tekken (T5b)
rep("    bos_id=1,                    # V18H1: 접두 토큰 <s> (Mistral BOS).",
    "    bos_id=1,                    # V18H1: 접두 토큰 <s> (Nemo Tekken BOS).")
rep("    pad_id=2,                    # V18H1: </s> (Mistral base에 pad 없음),",
    "    pad_id=2,                    # V18H1: </s> (Nemo tokenizer pad_token 없음, H6과 같게),")
rep('''                sep=tok("\\n\\n", add_special_tokens=False)["input_ids"] == [29473, 781, 781],
                hello=tok("Hello world", add_special_tokens=False)["input_ids"] == [23325, 2294], vocab=len(tok) == 32768)
    print(f"T5b Mistral 토크나이저''',
    '''                sep=tok("\\n\\n", add_special_tokens=False)["input_ids"] == [1267],  # V18H1: Nemo Tekken (서버 transformers 5.24.1)
                hello=tok("Hello world", add_special_tokens=False)["input_ids"] == [22177, 4304], vocab=len(tok) == 131072)
    print(f"T5b Nemo 토크나이저''')
rep("# V18H1: 서버 실측 9행(0.33%)", "# V18H1: 서버 실측 Nemo 1행(0.04%)")

# 3. 탐침: P3·P2, 상한 21.0GiB(L4 호환), 둘 다 넘으면 A100 상한 + l4_ok false
rep('PROBE_CANDIDATES = [("P3", 8, 1, True), ("P5", 8, 1, False)]  # V18H1: 마이크로 배치 8만(배치 순서 해시 = H9 epoch 1)',
    'PROBE_CANDIDATES = [("P3", 8, 1, True), ("P2", 4, 2, True)]  # V18H1 (design.md 4.1): 둘 다 checkpointing 켬, 실효 배치 8')
rep('PROBE_TIE_ORDER = ["P5", "P3"]  # V18H1', 'PROBE_TIE_ORDER = ["P3", "P2"]  # V18H1')
rep('''PROBE_MAX_GIB, PROBE_TIE = (round(0.85 * torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if torch.cuda.is_available() else 10.0), 0.05  # H9''',
    '''PROBE_MAX_GIB, PROBE_TIE = 21.0, 0.05  # V18H1 (design.md 4.1, R21): L4(22.03GiB)에서도 이어 할 수 있는 상한, GPU 종류와 관계없이
V18H1_PROBE = dict(l4_ok=True, cap=PROBE_MAX_GIB)  # V18H1: 둘 다 21.0을 넘어 A100 상한으로 골랐으면 l4_ok False


def v18h1_total_gib():
    """V18H1: 이 GPU 전체 메모리(GiB). CPU smoke는 v18h1_smoke_total_gib(가짜 값)."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).total_memory / 2**30
    return CFG.get("v18h1_smoke_total_gib")


def v18h1_a100_cap():
    """V18H1: 21.0GiB 안 후보가 없을 때 쓰는 큰 GPU 상한(전체 x 0.85). 30GiB 아래 GPU(L4)면 None."""
    t = v18h1_total_gib()
    return round(0.85 * t, 2) if t is not None and t >= 30 else None''')
rep('''    ok = [r for r in results if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
          and r["s_per_step"] is not None]
    if not ok:''', '''    ok = [r for r in results if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
          and r["s_per_step"] is not None]
    V18H1_PROBE.update(l4_ok=True, cap=PROBE_MAX_GIB)
    _cap2 = v18h1_a100_cap() if not ok else None  # V18H1 (design.md 4.1): 21.0GiB 안 후보가 없으면 A100 상한으로 다시 고르고 L4 불가
    if _cap2 is not None:
        ok = [r for r in results if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= _cap2 and r["s_per_step"] is not None]
        if ok:
            V18H1_PROBE.update(l4_ok=False, cap=_cap2)
            print(f"V18H1 탐침: {PROBE_MAX_GIB}GiB 안 후보 없음 -> 이 GPU 상한 {_cap2}GiB로 고름. l4_ok False (이 카드는 A100 전용, design.md 4.1)", flush=True)
    if not ok:''')
rep("peak_le_10=pick[\"peak_gib\"] <= PROBE_MAX_GIB)", "peak_le_10=pick[\"peak_gib\"] <= V18H1_PROBE[\"cap\"])  # V18H1")
rep('(≤ {PROBE_MAX_GIB}) -> {all(t7.values())}', '(≤ {V18H1_PROBE[\'cap\']}, l4_ok {V18H1_PROBE[\'l4_ok\']}) -> {all(t7.values())}')
rep('''               fake=bool(CFG["h3_fake_probe"] or CFG["h3_fake_oom"] or CFG["h3_fake_s_per_step"]))''',
    '''               fake=bool(CFG["h3_fake_probe"] or CFG["h3_fake_oom"] or CFG["h3_fake_s_per_step"]),
               l4_cap_gib=PROBE_MAX_GIB, l4_ok=V18H1_PROBE["l4_ok"] if pick else None, cap_used_gib=V18H1_PROBE["cap"],
               total_gib=None if v18h1_total_gib() is None else round(v18h1_total_gib(), 2))  # V18H1''')
rep('''    if not d.get("chosen"):
        print(f"{path}: 탐침이 고른 설정이 없습니다({d.get('reason')}).")
        return False
''', '''    if not d.get("chosen"):
        print(f"{path}: 탐침이 고른 설정이 없습니다({d.get('reason')}).")
        return False
    _tot = v18h1_total_gib()  # V18H1 (design.md 4.1): A100 상한으로 고른 설정은 L4(30GiB 아래)에서 잇지 않음
    if d.get("l4_ok") is False and _tot is not None and _tot < 30:
        print(f"== V18H1 L4 NO == probe.json l4_ok False(탐침 GPU {d.get('gpu')}, {d.get('chosen')} 최대 {d.get('peak_gib')}GiB > {d.get('l4_cap_gib')}GiB) "
              f"인데 이 GPU 전체 {_tot:.2f}GiB. 학습하지 않습니다. A100에서 이어 하세요. | {elapsed()}", flush=True)
        save_gpu_json()
        sys.exit(1)
''')
rep("stage1_lr=1e-4, stage1_warmup_frac=0.10, v18h1_smoke_fake_val_loss=None,",
    "stage1_lr=1e-4, stage1_warmup_frac=0.10, v18h1_smoke_total_gib=None, v18h1_smoke_fake_val_loss=None,")

# 4. 곡선 참고 줄 = H11 같은 점 (기록만)
rep('''# V18H1: H3m(8B L18A lr 2e-4 1 epoch) 곡선 out/v15/H3/run_main/ntl_lora_v15h3_stage1_val.jsonl, 점 j -> (검증 손실, BA). 기록·참고만
V18H1_H3M_CURVE = {1: (2.0426, 0.2833), 2: (1.5186, 0.4537), 3: (1.5505, 0.4444), 4: (1.3625, 0.4741), 5: (1.3381, 0.4815), 6: (1.2325, 0.5333),
                   7: (1.1847, 0.5426), 8: (1.1614, 0.5630)}''',
    '''# V18H1: H11(Qwen3-14B 앞 27층, 같은 일정) 곡선 out/v15/H11/run_main/ntl_lora_v15h11_stage1_val.jsonl, 점 j -> (검증 손실, BA). 기록·참고만
V18H1_H3M_CURVE = {1: (1.8613, 0.3593), 2: (1.9877, 0.3352), 3: (1.4338, 0.4833), 4: (1.3436, 0.5019), 5: (1.2424, 0.5407), 6: (1.1690, 0.5593),
                   7: (1.1056, 0.5796), 8: (1.0999, 0.5741)}''')
rep('(f" (참고 H3m 같은 지점 손실', '(f" (참고 H11 같은 지점 손실')

# 5. 설정 확인 줄
rep('''_h9_want = dict(stage1_epochs=1, points=8, quant=False, cap=None, lr1=1e-4, lr2=5e-5, head=5, seeds=[42], folds=[0, 1, 2, 3, 4], pool="full", tag="v18h1",
                keep=24, echo=True, frac=1.0, test="folds", ep2=2, depths=[2, 4, 6, 8, 12, 16, 20, 24], targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                warm1=0.10, probe=["P3", "P5"], budget=10.0, model_type="mistral", bos=1, pad=2)  # V18H1''',
    '''_h9_want = dict(stage1_epochs=1, points=8, quant=False, cap=None, lr1=1e-4, lr2=5e-5, head=5, seeds=[42], folds=[0, 1, 2, 3, 4], pool="full", tag="v18h1",
                keep=27, echo=True, frac=1.0, test="folds", ep2=2, depths=[2, 4, 6, 8, 12, 16, 20, 27], targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                warm1=0.10, probe=["P3", "P2"], budget=10.0, model_type="mistral", bos=1, pad=2)  # V18H1 (design.md 3장)''')

ast.parse(s)
for bad in ("/content/models/Mistral-7B", "29473", "32768", '"L24A"', '"P5"'):
    assert bad not in s, f"남은 H6 값: {bad}"
Path(dst).write_text(s, encoding="utf-8")
print(f"{dst} | md5 {hashlib.md5(s.encode()).hexdigest()} | v16-H6 사본 md5 {H6_MD5} | 'V18H1' 줄 {s.count('V18H1')}개")
