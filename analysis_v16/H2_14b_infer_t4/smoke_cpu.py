"""v16-H2 CPU smoke (design.md 8장). 커널 셀 원문(make_h2_kernel.py --cell)을 CPU 모드로 돌립니다. 숫자는 의미 없음.
작은 모델: 14B처럼 40층인 무작위 Qwen3Model(hidden 64, 이 smoke가 seed 0으로 만듦, 외부 가중치 없음) + 실제 Qwen3 토크나이저(md5 대조).
  S1. 기본: 행 1,540(앞 96행만 추론), F 잼(F2는 2차에서 안 잼), N은 CPU라 안 잼, sha 다름 기록, 층 통계 28개, 결론 = 경우 1(F)
      2차(design.md 10장): 토큰 예산을 4,800으로 작게 해 쪼갬이 일어나는지, 합성 배치 셋, 토크나이저 대조(같은 파일 → 96/96 같음)
  S2. 5층 출력에 inf 하나 → (c) 넘침이 잡히고 결론 = 경로 없음(N·B 없음)
  S3. 시간 규칙 0시간 → F 안 잼, 결론 = 경로 없음
  S4. 결론 규칙 표(design.md 5장)를 가짜 값 7가지로
사용: <python> -I smoke_cpu.py <작업 폴더(새 폴더)> <토크나이저 폴더>
"""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK, TOKD = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
PY = sys.executable
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3Model  # noqa: E402

TOK_MD5 = {"tokenizer.json": "3f99a313c3754208a7f3acfccadc53cd", "tokenizer_config.json": "5a655ca7878bcd7dd398020de8f7df9b"}
for f, m in TOK_MD5.items():
    check(f"토크나이저 {f} md5 = 14B(H6 설계 2.1절)", md5(TOKD / f) == m, md5(TOKD / f))
TINY = WORK / "tiny"
TINY.mkdir()
c0 = json.load(open(ROOT / "out/v12/H4/cpu_check/tiny_qwen3/config.json"))
c0.update(num_hidden_layers=40, layer_types=["full_attention"] * 40, hidden_size=64, intermediate_size=128, num_attention_heads=4,
          num_key_value_heads=2, head_dim=16)
c0.pop("architectures", None)
torch.manual_seed(0)
Qwen3Model(Qwen3Config(**{k: v for k, v in c0.items() if k not in ("dtype", "transformers_version")})).save_pretrained(TINY, safe_serialization=True)
for f in TOK_MD5:
    shutil.copy2(TOKD / f, TINY / f)

CELL = WORK / "cell.py"
r = subprocess.run([PY, "-I", str(HERE / "make_h2_kernel.py"), "--cell", str(CELL)], capture_output=True, text=True)
print(r.stdout.strip(), r.stderr.strip()[-500:])
check("셀 원문 만듦", r.returncode == 0 and CELL.exists())


def run(tag, **env):
    out = WORK / tag
    e = dict(os.environ, H2_CPU="1", H2_BASE=str(TINY), H2_COMP=str(ROOT / "data/name-that-llm"), H2_OUT=str(out), NTL_INPUT=str(WORK),
             H2_SMOKE_ROWS="96", OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", **env)
    t = time.time()
    p = subprocess.run([PY, "-I", "-W", "ignore", str(CELL)], env=e, capture_output=True, text=True)
    print(f"--- {tag} 종료 코드 {p.returncode} ({time.time() - t:.0f}초)\n" + "\n".join(p.stdout.strip().splitlines()[-14:]) + ("\n" + p.stderr[-1500:] if p.returncode else ""), flush=True)
    res = json.load(open(out / "h2_result.json")) if (out / "h2_result.json").exists() else {}
    return p, res


# S1
p, res = run("s1", H2_TOK_BUDGET="4800")
F = res.get("phases", {}).get("F", {})
check("S1 종료 코드 0, DONE·판정 입력 줄", p.returncode == 0 and "== H2 DONE ==" in p.stdout and "판정 입력: v16-H2 결론 =" in p.stdout)
check("S1 행 1,540(fold 0 540) 고름, train md5 같음", res.get("rows", {}).get("n") == 96 and res.get("train_md5_same") is True)
check("S1 sha 다름 기록(작은 모델) 뒤 계속", res.get("sha", {}).get("all_same") is False and len(res["sha"]["files"]) == 14)
ld = F.get("load", {})
check("S1 구조: 앞 27층, LoRA 108, 깊이 8, 남긴 층 남는 키 0", ld.get("keep") == 27 and ld.get("n_lora") == 108 and len(ld.get("depths", [])) == 8
      and ld.get("unexpected_kept") == 0 and ld.get("unexpected") == 13 * 11, ld)
sr = ld.get("split_rule") or {}
check("S1 나누기 규칙: 층 0~12 / 13~26, 임베딩·rotary GPU 0 자리, norm GPU 1 자리", sr.get("gpu0") == list(range(13)) and sr.get("gpu1") == list(range(13, 27))
      and set(sr.get("others", {})) >= {"embed_tokens", "norm"}, sr)
ri = res.get("random_init", {})
check("S1 무작위 LoRA 크기 A 0.0225·B 0.0188 (108개씩)", ri.get("n_A") == 108 and abs(ri.get("A_std_median", 0) - 0.0225) < 0.002
      and abs(ri.get("B_std_median", 0) - 0.0188) < 0.002, ri)
st = F.get("stats", {})
check("S1 층 통계 28개, 넘침 없음", len(st.get("max_abs_by_layer", [])) == 28 and F.get("overflow") is False and st.get("nan_total") == 0, st.get("max_abs"))
check("S1 F2 안 잼(2차)", res.get("phases", {}).get("F2", {}).get("measured") is False, res.get("phases", {}).get("F2"))
bt = F.get("batching", {})
check("S1 토큰 예산 쪼갬: 배치 8이 생기고 행 수 그대로, 배치마다 폭 x 행 ≤ 4,800(한 행 배치 빼고)",
      bt.get("budget") == 4800 and "8" in bt.get("by_size", {}) and sum(int(k) * v for k, v in bt.get("by_size", {}).items()) == 96
      and bt.get("max_tokens_per_batch", 1e9) <= 4800, bt)
pr = F.get("probes", [])
check("S1 합성 배치 셋 8x768·16x640·16x384, (a)에 드는 것 둘, OOM 없음",
      [(x.get("bs"), x.get("tokens")) for x in pr] == [(8, 768), (16, 640), (16, 384)] and [x.get("in_rule") for x in pr] == [True, True, False]
      and not any(x.get("oom") for x in pr) and all(x.get("finite") for x in pr), pr)
tc = res.get("tok_check", {})
check("S1 토크나이저 대조: A(config 바꿔치기)·B(서버 md5) 96/96 같음, config 키 차이 없음",
      tc.get("rows") == 96 and tc.get("A_same_rows") == 96 and tc.get("B_same_rows") == 96 and tc.get("all_same") is True and tc.get("config_diff_keys") == [], tc)
check("S1 F 내린 뒤 기록(CPU는 None)", "free_after_F" in res and res["free_after_F"].get("ok") is None, res.get("free_after_F"))
check("S1 N 안 잼(CPU), B 조건부 안 잼", res["phases"].get("N", {}).get("measured") is False and res["phases"].get("B", {}).get("measured") is False)
check("S1 결론 = 경우 1 F, fold 5", res.get("decision", {}).get("pick") == "F" and res["decision"].get("folds") == 5, res.get("decision"))
z = __import__("numpy").load(WORK / "s1/h2_stats.npz")
check("S1 h2_stats.npz (F 로짓 96 x 18, 층 28)", z["F_logits"].shape == (96, 18) and z["F_maxabs"].shape == (28,))

# S2
p, res = run("s2", H2_SMOKE_INF="1")
F = res.get("phases", {}).get("F", {})
st = F.get("stats", {})
check("S2 inf가 5층 출력(은닉 상태 6)부터 잡힘", p.returncode == 0 and F.get("overflow") is True and st.get("inf_by_layer", [0] * 28)[6] >= 1
      and sum(st.get("inf_by_layer", [1] * 28)[:6]) == 0, st.get("inf_by_layer"))
check("S2 결론 = 경로 없음", res.get("decision", {}).get("pick") is None and "경로 없음" in res["decision"].get("line", ""), res.get("decision"))

# S3
p, res = run("s3", H2_TIME_RULE_H="0")
check("S3 시간 규칙으로 F 안 잼, 결론 경로 없음", p.returncode == 0 and res["phases"].get("F", {}).get("reason") == "time_rule"
      and res["decision"]["pick"] is None, res.get("decision"))


# S4 결론 규칙
def ph(s=None, oom=False, ovf=False, load_s=600):
    return dict(measured=True, oom=oom, overflow=ovf, s_per_row_fold_pure=s, load=dict(total_s=load_s))


CASES = [
    ("c1 F 통과", dict(F=ph(0.4), N=ph(0.2)), "F", 5),
    ("c2 F 느림, N 통과", dict(F=ph(0.8), N=ph(0.2)), "N", 5),
    ("c3 F 넘침, N 통과", dict(F=ph(0.3, ovf=True), N=ph(0.25)), "N", 5),
    ("c4 둘 다 느림 → 빠른 N fold 4", dict(F=ph(0.9), N=ph(0.7)), "N", 4),
    ("c5 둘 다 넘침 → B", dict(F=ph(0.3, ovf=True), N=ph(0.2, ovf=True), B=ph(0.5)), "B", 5),
    ("c6 둘 다 OOM", dict(F=ph(None, oom=True), N=ph(None, oom=True)), None, 0),
    ("c7 F 아주 느림, N 안 잼", dict(F=ph(4.0), N=dict(measured=False)), None, 0),
    ("c8 F 오류(OOM 아님), N 통과", dict(F=ph(None), N=ph(0.3)), "N", 5),
    ("c9 F 오류, N 오류", dict(F=ph(None), N=ph(None)), None, 0),
]
for name, phases, want_pick, want_k in CASES:
    p, res = run("s4_" + name.split()[0], H2_DECIDE_ONLY="1", H2_FAKE_PHASES=json.dumps(phases))
    d = res.get("decision", {})
    check(f"S4 {name}", p.returncode == 0 and d.get("pick") == want_pick and d.get("folds") == want_k, d.get("line"))
d1 = json.load(open(WORK / "s4_c1/h2_result.json"))["decision"]
check("S4 c1 커널 시간 = 2.8 + 6000x5x0.4/3600 + 읽기 600초", d1["kernel_h"] == {"6000": round(2.8 + 6000 * 5 * 0.4 / 3600 + 600 / 3600, 2),
                                                                                "4000": round(2.1 + 4000 * 5 * 0.4 / 3600 + 600 / 3600, 2)}, d1["kernel_h"])

print(f"### H2 SMOKE {'통과' if ok else '실패'} ({time.time() - T0:.0f}초)", flush=True)
sys.exit(0 if ok else 1)
