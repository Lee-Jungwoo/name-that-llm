"""실험 12-H8 단위 점검 R3 (design.md 5.3) + GPU 스크립트 CPU 끝까지 실행 점검. CPU, out/v11/H4/smoke/venv(torch CPU)로 돌립니다.

A. 작은 무작위 Qwen3(Qwen3ForCausalLM, fp32, 층 2, hidden 32, vocab 151,936 = Qwen3-4B-Base와 같음, seed 0)와
   실제 Qwen3 토크나이저(out/v12/H4/cpu_check/tiny_qwen3의 tokenizer, 읽기만)로 train 지문 6개(앞 64 토큰까지, 메모리 1GB 아래):
   (lm_head 가중치 × 4: 무작위 그대로면 분포가 거의 평평(H 약 8 nat)해 float32 합 오차가 2e-4쯤 되므로, 실제 LM처럼 뾰족하게 함)
   A1. lm_tokens.token_values(지문 하나, 패딩 없음) vs naive 토큰별 루프(float64 numpy, 토큰마다 logsumexp·합·순위)
       (기록만: 같은 지문 logits ÷ 4, 거의 평평한 분포에서의 float32 vs float64 차이)
   A2. 위치 맞춤: 앞부분 [eot, x_1..x_{t−1}]만 넣은 순전파의 마지막 logits로 계산한 lp vs A1의 lp_t (지문 하나, 모든 t)
   A3. 지문 하나씩(배치 1개) vs 길이가 다른 지문 4개를 오른쪽 패딩으로 섞은 배치 (lm_tokens.batch_values)
   기준 모두 ≤ 1e-4 (r은 정확히 같음).
B. h8lib.lm_feats의 통계 26개를 손으로 만든 작은 예(앞 8개 버림, 짝수·홀수 길이, ws 섞임)와 비교: 기대값은 이 파일에서
   파이썬 기본 연산(리스트, math)으로 따로 계산. 기준 ≤ 1e-12.
C. lm_tokens.ws_table: ' world' → 참, 'Hello' → 거짓, '\\n' → 참.
D. lm_tokens.py를 A의 작은 모델 폴더로 CPU fp32, train 앞 20개 지문(메모리 때문에 텍스트 토큰 64개까지)에 끝까지 실행(R2 경로 포함, 로그 logs/cpu_lm_tokens.log),
   출력 npz 키·모양·offsets, h8lib.lm_feats 결과 모양·유한값 확인.
로그: logs/unit_tokens.log (이 스크립트 표준 출력). 끝 표시 '### H8 단위 점검 끝' / '### H8 단위 점검 실패'.
사용: out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v12/H8_lm_stats/unit_tokens.py > analysis_v12/H8_lm_stats/logs/unit_tokens.log 2>&1
"""
import math
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import h8lib  # noqa: E402
import lm_tokens as LT  # noqa: E402

DONE, FAIL = "### H8 단위 점검 끝", "### H8 단위 점검 실패"
WORK = ROOT / "out/v12/H8/unit"
TOK_SRC = ROOT / "out/v12/H4/cpu_check/tiny_qwen3"
TOL = 1e-4
LM_HEAD_SCALE = 4.0
T0 = time.time()
ok_all = True


def log(*a):
    print(*a, flush=True)


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    log(f"  {'맞음' if cond else '틀림'} {name} {detail}")


def naive(logits_row, targets):
    """토큰 하나씩 float64로: lp, H, V, r, m."""
    L = logits_row.double().numpy()
    out = {k: [] for k in ("lp", "H", "V", "r", "m")}
    for j, x in enumerate(targets.tolist()):
        z = L[j]
        mx = z.max()
        lse = mx + math.log(np.exp(z - mx).sum())
        ls = z - lse
        p = np.exp(ls)
        H = -(p * ls).sum()
        out["lp"].append(ls[x])
        out["H"].append(H)
        out["V"].append((p * ls * ls).sum() - H * H)
        out["r"].append(1 + int((z > z[x]).sum()))
        out["m"].append(p.max())
    return {k: np.array(v) for k, v in out.items()}


def keydiff(a, b):
    return {k: float(np.abs(np.asarray(a[k], np.float64) - np.asarray(b[k], np.float64)).max()) for k in ("lp", "H", "V", "m")}


def maxdiff(a, b):
    return max(float(np.abs(np.asarray(a[k], np.float64) - np.asarray(b[k], np.float64)).max()) for k in ("lp", "H", "V", "m")), \
        int(np.sum(np.asarray(a["r"]) != np.asarray(b["r"])))


# ---------------------------------------------------------------- B. 손으로 만든 통계 기대값
def q_linear(v, q):
    s = sorted(v)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def mean(v):
    return sum(v) / len(v)


def pstd(v):
    mu = mean(v)
    return math.sqrt(sum((x - mu) ** 2 for x in v) / len(v))


def expect(lp, H, V, r, m, ws):
    L = len(lp)
    h = L // 2
    lw = [lp[i] for i in range(L) if ws[i]]
    rw = [r[i] for i in range(L) if ws[i]]
    lpH = [lp[i] + H[i] for i in range(L)]
    lr = [math.log(x) for x in r]
    return [mean(lp), pstd(lp)] + [q_linear(lp, q) for q in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90)] + [
        mean(H), pstd(H), q_linear(H, 0.5), mean(lpH), mean(lpH) / math.sqrt(mean(V)), mean(V),
        mean([x == 1 for x in r]), mean([x <= 5 for x in r]), mean([x <= 10 for x in r]), mean([x > 100 for x in r]),
        mean(lr), pstd(lr), mean(m), mean([math.exp(x) for x in lp]), mean([x < math.log(0.01) for x in lp]),
        mean(lp[h:]) - mean(lp[:h]), mean(lw), mean([x == 1 for x in rw])]


def part_b():
    log("\n== B. h8lib.lm_feats vs 손으로 계산한 통계 26개")
    rng = np.random.default_rng(1)
    pas = []
    for n in (8 + 7, 8 + 12, 8 + 3):     # 쓰는 토큰 7(홀수), 12(짝수), 3개
        lp = (-rng.exponential(2.0, n)).round(3)
        H = rng.uniform(0.5, 4.0, n).round(3)
        V = rng.uniform(0.5, 6.0, n).round(3)
        r = rng.choice([1, 1, 2, 3, 7, 12, 150, 4000], n)
        m = rng.uniform(0.05, 0.99, n).round(3)
        ws = rng.random(n) < 0.6
        ws[8] = True       # 쓰는 토큰에 ws가 하나는 있게
        pas.append((lp, H, V, r, m, ws))
    off = np.cumsum([0] + [len(p[0]) for p in pas])
    tok = dict(ids=np.array(["a", "b", "c"]), offsets=off,
               **{k: np.concatenate([p[i] for p in pas]) for i, k in enumerate(("lp", "H", "V", "r", "m", "ws"))})
    ids, X, names, n_used, n_tok = h8lib.lm_feats(tok)
    check("이름·순서", names == h8lib.FEAT_NAMES and names[0] == "lp_mean" and names[23] == "lp_drift" and names[25] == "ws_top1",
          f"{names}")
    check("쓴 토큰 수(앞 8개 버림)", n_used.tolist() == [7, 12, 3] and n_tok.tolist() == [15, 20, 11], f"{n_used.tolist()}, {n_tok.tolist()}")
    worst = 0.0
    for i, p in enumerate(pas):
        e = expect(*[list(a[8:].tolist()) for a in p])
        d = np.abs(X[i] - np.array(e))
        worst = max(worst, float(d.max()))
        if d.max() > 1e-12:
            log("   다른 통계: " + ", ".join(f"{names[j]} {X[i, j]} vs {e[j]}" for j in np.where(d > 1e-12)[0]))
    check("통계 26개 × 지문 3개", worst <= 1e-12, f"최대 절대 차이 {worst:.3g} (기준 ≤ 1e-12)")
    # lp_drift 정의 직접 확인: 쓰는 토큰 7개면 앞 3개 / 뒤 4개
    lp7 = pas[0][0][8:]
    check("lp_drift 홀수 길이(가운데 토큰은 뒤 절반)", abs(X[0, 23] - (lp7[3:].mean() - lp7[:3].mean())) < 1e-12)
    # fdg 정의 직접 확인
    lpH, V = pas[1][0][8:] + pas[1][1][8:], pas[1][2][8:]
    check("fdg = mean(lp + H) / sqrt(mean V)", abs(X[1, 12] - lpH.mean() / np.sqrt(V.mean())) < 1e-12)


def main():
    import pandas as pd
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    import transformers
    log(f"== 0. 환경: torch {torch.__version__}, transformers {transformers.__version__}, numpy {np.__version__}")
    if WORK.exists():
        shutil.rmtree(WORK)      # 이 스크립트가 만드는 임시 폴더만 지움
    MD = WORK / "tiny_lm"
    MD.mkdir(parents=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(TOK_SRC / f, MD / f)
    tok = AutoTokenizer.from_pretrained(MD)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=16, max_position_embeddings=1024, tie_word_embeddings=False,
                      initializer_range=0.5, bos_token_id=151643, eos_token_id=151643, pad_token_id=151643)
    model = Qwen3ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(LM_HEAD_SCALE)   # 분포를 실제 LM처럼 뾰족하게 (H 약 2~4 nat)
    model.save_pretrained(MD)
    model = Qwen3ForCausalLM.from_pretrained(MD, dtype=torch.float32, attn_implementation="sdpa").eval()
    log(f"  작은 무작위 Qwen3: 층 {cfg.num_hidden_layers}, hidden {cfg.hidden_size}, vocab {cfg.vocab_size}, "
        f"init 0.5, lm_head × {LM_HEAD_SCALE}(분포를 실제 LM처럼 뾰족하게), 저장 {MD} | 토크나이저 {TOK_SRC} (len {len(tok)})")
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    csv = next(p for p in (ROOT / "data/name-that-llm/train.csv", ROOT / "data/train.csv") if p.exists())
    df = pd.read_csv(csv)
    seqs = [[eot] + tok(s, add_special_tokens=False)["input_ids"][:64] for s in df.text.tolist()[:6]]
    seqs[1] = seqs[1][:30]
    seqs[3] = seqs[3][:55]
    log(f"  지문 6개 입력 길이 {[len(s) for s in seqs]} (지문 1·3은 길이를 줄여 패딩이 생기게)")

    log("\n== A1. token_values vs naive 토큰별 루프 (지문 하나씩, 패딩 없음)")
    single = []
    with torch.no_grad():
        for i, s in enumerate(seqs):
            x = torch.tensor([s])
            lg = model(input_ids=x).logits[0]
            tv = LT.token_values(lg[:-1], x[0, 1:])
            nv = naive(lg[:-1], x[0, 1:])
            d, nr = maxdiff(tv, nv)
            kd = keydiff(tv, nv)
            check(f"지문 {i} (토큰 {len(s) - 1})", d <= TOL and nr == 0,
                  f"최대 절대 차이 " + ", ".join(f"{k} {v:.1e}" for k, v in kd.items()) + f", r 다른 토큰 {nr} | 평균 lp {nv['lp'].mean():.3f}, H {nv['H'].mean():.3f}, "
                  f"r=1 비율 {(nv['r'] == 1).mean():.3f}")
            single.append(tv)
            if i == 0:   # 기록만: 거의 평평한 분포(logits ÷ 4, H 약 8)에서 float32 누적 오차 크기
                kf = keydiff(LT.token_values(lg[:-1] / LM_HEAD_SCALE, x[0, 1:]), naive(lg[:-1] / LM_HEAD_SCALE, x[0, 1:]))
                log("    (기록만) 같은 지문 logits ÷ 4(거의 평평한 분포)에서 float32 vs float64: "
                    + ", ".join(f"{k} {v:.1e}" for k, v in kf.items()) + " — 어휘 151,936개 합의 float32 누적 오차, 판정 아님")

    log("\n== A2. 위치 맞춤: 앞부분만 넣은 순전파의 마지막 logits로 lp_t (지문 1, 모든 t)")
    s = seqs[1]
    with torch.no_grad():
        lps = []
        for t in range(1, len(s)):
            lg = model(input_ids=torch.tensor([s[:t]])).logits[0, -1]
            lps.append(float(torch.log_softmax(lg.double(), -1)[s[t]]))
    d = float(np.abs(np.array(lps) - single[1]["lp"]).max())
    check(f"토큰 {len(lps)}개", d <= TOL, f"최대 절대 차이 {d:.2e}")

    log("\n== A3. 배치 1개 vs 길이가 다른 지문 4개를 섞은 오른쪽 패딩 배치 (lm_tokens.batch_values)")
    for grp in ([0, 1, 2, 3], [1, 3, 4, 5]):
        res = LT.batch_values(model, [seqs[i] for i in grp], eot, torch.device("cpu"))
        for i, v in zip(grp, res):
            d, nr = maxdiff(v, single[i])
            check(f"배치 {grp} 중 지문 {i} (토큰 {len(seqs[i]) - 1})", d <= TOL and nr == 0 and len(v["lp"]) == len(seqs[i]) - 1,
                  f"최대 절대 차이 {d:.2e}, r 다른 토큰 {nr}")
    b = LT.make_batches(np.array([5, 50, 7, 30, 49, 6]), 100)
    check("make_batches (길이 정렬, 예산 100)", [x.tolist() for x in b] == [[0, 5, 2], [3, 4], [1]], f"{[x.tolist() for x in b]}")

    part_b()

    log("\n== C. ws_table (실제 Qwen3 토크나이저)")
    ids = {w: tok(w, add_special_tokens=False)["input_ids"] for w in (" world", "Hello", "\n", " the")}
    wst = LT.ws_table(tok, [v[0] for v in ids.values()])
    got = {w: wst[v[0]] for w, v in ids.items()}
    check("' world' 참, 'Hello' 거짓, '\\n' 참, ' the' 참", got == {" world": True, "Hello": False, "\n": True, " the": True},
          f"{ {repr(k): v for k, v in got.items()} }")

    log("\n== D. lm_tokens.py CPU 끝까지 (작은 모델, fp32, 지문 20개) -> logs/cpu_lm_tokens.log")
    out = WORK / "lm_tokens_tiny.npz"
    lg_path = HERE / "logs/cpu_lm_tokens.log"
    with open(lg_path, "w") as f:
        rc = subprocess.run([sys.executable, "-I", "-W", "ignore", str(HERE / "lm_tokens.py"), "--model", str(MD), "--csv", str(csv),
                             "--out", str(out), "--dtype", "fp32", "--device", "cpu", "--limit", "20", "--batch-tokens", "512",
                             "--max-text-tok", "64"],
                            stdout=f, stderr=subprocess.STDOUT).returncode
    txt = lg_path.read_text()
    check("종료 코드 0, 끝 표시, Traceback 없음", rc == 0 and LT.DONE in txt and "Traceback" not in txt, f"rc {rc}")
    r2line = next((l for l in txt.splitlines() if l.strip().startswith("R2 mean lp")), "")
    log(f"   로그 R2 줄: {r2line.strip()}")
    z = np.load(out, allow_pickle=True)
    keys = {"ids", "offsets", "lp", "H", "V", "r", "m", "ws", "tok", "n_tok", "trunc", "model_sha", "dtype"}
    check("npz 키", keys <= set(z.files), f"{sorted(z.files)}")
    off = z["offsets"]
    check("모양: 지문 20개, offsets 21개, 토큰 배열 길이 = offsets[-1], n_tok = diff(offsets)",
          len(z["ids"]) == 20 and len(off) == 21 and all(len(z[k]) == off[-1] for k in ("lp", "H", "V", "r", "m", "ws", "tok"))
          and (np.diff(off) == z["n_tok"]).all(),
          f"토큰 {off[-1]}, dtype lp {z['lp'].dtype} r {z['r'].dtype} ws {z['ws'].dtype}, ids 앞 {z['ids'][:2].tolist()} = csv "
          f"{df.id.values[:2].tolist()}")
    check("ids = csv 앞 20개 id", (z["ids"] == df.id.values[:20].astype(str)).all())
    # 지문 0을 A1의 지문 0과 비교(A1은 앞 64 토큰만이라 그만큼)
    n0 = min(len(seqs[0]) - 1, int(off[1]))
    d0 = float(np.abs(z["lp"][:n0] - single[0]["lp"][:n0]).max())
    check("npz 지문 0 lp = A1 지문 0 lp (앞부분)", d0 <= TOL, f"최대 절대 차이 {d0:.2e}")
    ids_, X, names, n_used, n_tok = h8lib.lm_feats(str(out))
    check("lm_feats 모양 (20, 26), 유한값", X.shape == (20, 26) and np.isfinite(X).all(),
          f"쓴 토큰 수 최솟값 {n_used.min()}, 통계 평균 앞 5개 {np.round(X.mean(0)[:5], 3).tolist()}")
    log(f"\n종합: {'모두 맞음' if ok_all else '틀림 있음'} ({time.time() - T0:.0f}초)")
    if not ok_all:
        log(f"{FAIL}: 어긋남 있음")
        sys.exit(2)
    log(DONE)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
