"""v18-H8 셈(결과 전, GPU 없음): Qwen3.8-27B 앞 N층 판독기의 A100 40GB bf16 학습 메모리·시간, Kaggle T4 x 2 fp16 추론 메모리·시간.

정확한 값: 키별 모양(hf_meta/meta.json = 공식 safetensors 머리)에서 층별 파라미터·LoRA 파라미터·내려받을 조각을 셉니다.
추정 값: H11(Qwen3-14B-Base 앞 27층 bf16, 같은 레시피) 실측을 층 파라미터 비로 옮깁니다. 실측 출처:
  - A100 탐침 out/v15/H11/run_main/probe.json (P1~P7 최대 메모리·s/스텝), 가중치 18.12GiB(main.log)
  - Stage 1 실속도 0.882 s/스텝(P3, VM 1), 0.881(합), GPU 합 8.3231h(VM 3개), result.md 4장
  - Kaggle T4 x 2 fp16 두 장 나누기: 0.3219 초/행·fold, 최대 할당 12.51 / 10.92 GiB(analysis_v16/H7_ens14b/result.md 2장)
  - 공개 스택 칸 시간: analysis_v18/H7_beyond73/logs/stack_time.log
사용: python3 -I calc_mem_time.py <meta.json> <probe.json>"""
import json, math, re, sys
from collections import defaultdict

meta = json.load(open(sys.argv[1]))
probe = json.load(open(sys.argv[2]))
S = meta["shapes"]
GiB = 2 ** 30
P = "model.language_model."


def numel(k):
    return math.prod(S[k])


cfg = meta and json.load(open(sys.argv[1].replace("meta.json", "config.json")))["text_config"]
LT = cfg["layer_types"]
NL = cfg["num_hidden_layers"]
layer_p = [0] * NL
lin_by_name = defaultdict(dict)
for k in S:
    m = re.match(re.escape(P) + r"layers\.(\d+)\.(.*)", k)
    if m:
        i = int(m.group(1))
        layer_p[i] += numel(k)
        if k.endswith(".weight") and len(S[k]) == 2:
            lin_by_name[i][m.group(2).rsplit(".", 1)[0].split(".")[-1]] = S[k]
emb = numel(P + "embed_tokens.weight")
lm = numel("lm_head.weight")
vis = sum(numel(k) for k in S if k.startswith("model.visual."))
mtp = sum(numel(k) for k in S if k.startswith("mtp."))
tot = sum(numel(k) for k in S)
print("## 1. 공식 가중치 (safetensors 머리에서 셈, 정확)")
print(f"repo {meta['repo']} revision {meta['revision']} | {meta['license']} | gated {meta['gated']} | pipeline {meta['pipeline_tag']} | dtype {meta['dtypes']}")
print(f"합 {tot:,} 파라미터 = {tot * 2 / 1e9:.2f}GB (index total_size {meta['total_size'] / 1e9:.2f}GB)")
print(f"  언어 층 64개 {sum(layer_p):,} | 임베딩 {emb:,} ({emb * 2 / GiB:.2f}GiB) | lm_head {lm:,} | 시각 {vis:,} | MTP {mtp:,}")
lin_i = [i for i in range(NL) if LT[i] == "linear_attention"]
full_i = [i for i in range(NL) if LT[i] == "full_attention"]
print(f"  선형 어텐션(Gated DeltaNet) 층 {len(lin_i)}개, 층당 {layer_p[lin_i[0]]:,} | 전체 어텐션(gated) 층 {len(full_i)}개, 층당 {layer_p[full_i[0]]:,} "
      f"| 전체 어텐션 자리 {full_i[:4]}...")
print(f"  선형층 선형 모양: { {n: s for n, s in lin_by_name[0].items()} }")
print(f"  전체층 선형 모양: { {n: s for n, s in lin_by_name[3].items()} }")

# ---- LoRA (r 16): q·k·v·o(전체 어텐션) + in_proj_qkv·in_proj_z·out_proj(선형 어텐션, q·k·v·o에 해당). MLP·in_proj_a/b(48차) 없음
R = 16
TGT = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
H = cfg["hidden_size"]
NCLS = 18


def lora_n(N):
    n_mod, n_par = 0, 0
    for i in range(N):
        for t in TGT:
            if t in lin_by_name[i]:
                o, inn = lin_by_name[i][t]
                n_mod += 1
                n_par += R * (o + inn)
    return n_mod, n_par


def depths_for(N):  # H11 깊이 풀링 비율(앞 27층 중 [2,4,6,8,12,16,20,27])을 N층에 옮김
    return sorted({max(1, round(d * N / 27)) for d in [2, 4, 6, 8, 12, 16, 20, 27]})


# ---- H11 실측에서 활성 메모리 모형 (A100, checkpointing 켬, 768토큰)
H11_W = 18.12  # GiB (main.log 가중치 줄)
H11_LORA_STATE = 14974994 * 16 / GiB  # fp32 파라미터·기울기·Adam 두 개
H11_N, H11_LAYERP = 27, 330301440  # Qwen3-14B 층당 (design 10.4: attention 62.9M + MLP 267.4M + 정규화)
H11_LAYERS_P = H11_N * H11_LAYERP
cand = {c["name"]: c for c in probe["candidates"]}
act = {n: cand[n]["peak_gib"] - H11_W - H11_LORA_STATE for n in ("P1", "P2", "P3", "P4") if cand[n]["peak_gib"]}
# 표본당 활성 = 층마다 저장되는 입력(768 x 5120 x 2바이트) x 층 수 + 층 하나 다시 계산·풀링 몫(고정)
per_layer_tok = 768 * H * 2 / GiB
slope = (act["P3"] - act["P1"]) / (8 - 2)
fixed_h11 = slope - H11_N * per_layer_tok
print("\n## 2. H11 A100 탐침에서 활성 모형 (checkpointing 켬, 768토큰)")
print("  H11 탐침:", {n: (cand[n]['batch_size'], cand[n]['grad_accum'], cand[n]['grad_ckpt'], cand[n]['peak_gib'] and round(cand[n]['peak_gib'], 2), cand[n]['s_per_step'] and round(cand[n]['s_per_step'], 3)) for n in cand})
print(f"  활성(최대 − 가중치 18.12 − LoRA 상태 {H11_LORA_STATE:.2f}): " + ", ".join(f"{n} {v:.2f}" for n, v in act.items()))
print(f"  표본당 {slope:.3f}GiB = 층 저장 {H11_N} x {per_layer_tok:.4f} + 고정 {fixed_h11:.3f} (층 하나 다시 계산·깊이 풀링 fp32)")
K_FIX = 1.20  # 27B 층 하나 다시 계산 몫: Gated DeltaNet 안 fp32 q·k·v·g·beta와 in_proj_z로 14B 층보다 크다고 봄 (추정)
LIM = 39.49 * 0.90  # 탐침 한도 (H8 규칙)


def a100(N, bs, ckpt=True):
    w = (emb + sum(layer_p[:N]) + H) * 2 / GiB  # 임베딩 + 앞 N층 + 마지막 norm, bf16
    nm, lp = lora_n(N)
    nd = len(depths_for(N))
    trn = lp + 2 * H * nd + H * nd * NCLS + NCLS
    st = trn * 16 / GiB
    a = bs * (N * per_layer_tok + fixed_h11 * K_FIX)
    return w, nm, trn, st, a, w + st + a


print(f"\n## 3. A100 40GB bf16 학습 메모리 (탐침 한도 {LIM:.2f}GiB = 39.49 x 0.90, 추정)")
print("| N층 | 깊이 비율 | 전체 어텐션 층 | 가중치 GiB | LoRA 층 / 학습 파라미터 | P3 8x1 | P2 4x2 | P1 2x4 | P4 1x8 | 고를 후보 |")
rows = {}
for N in (24, 28, 32, 36, 40, 44, 48, 64):
    w, nm, trn, st, _, _ = a100(N, 1)
    pk = {b: a100(N, b)[5] for b in (8, 4, 2, 1)}
    pick = next((nm_ for nm_, b in (("P3", 8), ("P2", 4), ("P1", 2), ("P4", 1)) if pk[b] <= LIM), None)
    rows[N] = dict(w=w, trn=trn, pk=pk, pick=pick, nm=nm)
    print(f"| {N} | {N / NL:.0%} | {sum(1 for i in range(N) if LT[i] == 'full_attention')} | {w:.2f} | {nm} / {trn:,} | "
          + " | ".join(f"{pk[b]:.1f}{'' if pk[b] <= LIM else ' ✗'}" for b in (8, 4, 2, 1)) + f" | {pick} |")

# ---- 시간 (A100). s/스텝 ∝ 층 파라미터 (같은 768토큰·같은 배치·checkpointing 켬). P2·P1은 H11 탐침 비로 느려짐
H11_REAL = 0.882
slow = {"P3": 1.0, "P2": cand["P2"]["s_per_step"] / cand["P3"]["s_per_step"], "P1": cand["P1"]["s_per_step"] / cand["P3"]["s_per_step"],
        "P4": cand["P4"]["s_per_step"] / cand["P3"]["s_per_step"]}
K_LIN = (1.05, 1.15, 1.5)  # 선형 어텐션 몫: fla·causal-conv1d 커널이 깔리면 1.05~1.15, torch 대체 경로면 1.5 이상(추정)
N1, N2 = 28869, 5 * 2 * 270  # Stage 1 스텝(230,950행 / 8), Stage 2 5 fold x 2 epoch x 270스텝
PRED_ROWS = 9735
H11_INFER_RPS = 30.7  # A100 fp16 점검 실측 (H11 result 1장)
PREP_H = 0.40  # VM마다 준비: 설치·조각 약 30GB 받기·sha256·앞 N층 뽑기·탐침 (H11 0.3h + 조각 몫, 추정)
VM_H = 3.7
print(f"\n## 4. A100 시간 (H11 실측 0.882 s/스텝 x 층 파라미터 비 x 후보 느림 x 선형 어텐션 몫 k ∈ {K_LIN}, 추정)")
print("| N | 후보 | 층 파라미터 비 | s/스텝 k 1.05 / 1.15 / 1.5 | Stage 1 h | Stage 2 h | 예측 h | 학습 합 h | VM 수 (3.7h, 준비 0.4h) | GPU 합 h |")
for N in (32, 36, 40):
    pick = rows[N]["pick"]
    ratio = sum(layer_p[:N]) / H11_LAYERS_P
    sps = [H11_REAL * ratio * slow[pick] * k for k in K_LIN]
    s1 = [N1 * s / 3600 for s in sps]
    s2 = [N2 * s / 3600 for s in sps]
    pr = [PRED_ROWS / (H11_INFER_RPS / ratio / k) / 3600 for k in K_LIN]
    tr = [a + b + c for a, b, c in zip(s1, s2, pr)]
    nvm = [math.ceil(t / (VM_H - PREP_H)) for t in tr]
    g = [t + n * PREP_H for t, n in zip(tr, nvm)]
    f = lambda xs: " / ".join(f"{x:.2f}" for x in xs)
    print(f"| {N} | {pick} | {ratio:.3f} | {f(sps)} | {f(s1)} | {f(s2)} | {f(pr)} | {f(tr)} | {' / '.join(map(str, nvm))} | {f(g)} |")
# 탐침 예상(코드 BUDGET 점검과 같은 식: 탐침 s/스텝 x 스텝 + 예측 추정, x r 1.10)
print("\n  코드 예산 점검 미리 셈 (탐침 s/스텝 = H11 P3 탐침 0.751 x 비 x 후보 x k, 합 x r 1.10):")
for N in (32, 36):
    ratio = sum(layer_p[:N]) / H11_LAYERS_P
    for k in K_LIN:
        ps = cand["P3"]["s_per_step"] * ratio * slow[rows[N]["pick"]] * k
        est = (N1 + N2) * ps / 3600 + PRED_ROWS / (3 * 8 / ps) / 3600
        print(f"   N {N} k {k}: 탐침 {ps:.3f} s/스텝 -> 예상 {est:.2f}h x 1.10 = {est * 1.1:.2f}h")

# ---- 내려받을 조각
print("\n## 5. VM이 받을 조각 (앞 N층 + 임베딩만, 정확)")
for N in (32, 36, 40):
    need = {meta["shard_of"][P + "embed_tokens.weight"]}
    for k, sh in meta["shard_of"].items():
        m = re.match(re.escape(P) + r"layers\.(\d+)\.", k)
        if m and int(m.group(1)) < N:
            need.add(sh)
    gb = sum(meta["files"][s]["size"] for s in need) / 1e9
    print(f"  N {N}: 조각 {len(need)}개 {sorted(int(s[6:11]) for s in need)} = {gb:.1f}GB (전체 55.6GB)")

# ---- Kaggle T4 x 2 fp16 두 장 나누기
T4 = 14.56  # 보이는 메모리 (H3k 실측)
H11_T4 = (12.51, 10.92)  # 최대 할당, 층 0~12 + 임베딩 / 층 13~26 (토큰 예산 10,240)
h11_w0 = (0.78e9 + 13 * H11_LAYERP) * 2 / GiB
h11_w1 = 14 * H11_LAYERP * 2 / GiB
a0, a1 = H11_T4[0] - h11_w0, H11_T4[1] - h11_w1
print(f"\n## 6. Kaggle T4 x 2 fp16 (두 장 나누기, 보이는 {T4}GiB/장, 추정)")
print(f"  H11 실측: 최대 {H11_T4} GiB, 가중치 추정 {h11_w0:.2f} / {h11_w1:.2f} -> 활성·은닉 몫 {a0:.2f} / {a1:.2f} GiB (토큰 예산 10,240, output_hidden_states 28개 포함)")
print("| N | 가중치 fp16 GiB | 임베딩 GPU, 예산 10,240 | 임베딩 CPU, 예산 10,240 | 임베딩 CPU, 예산 5,120 | 들어가나 |")
for N in (28, 32, 36, 40):
    w = (emb + sum(layer_p[:N])) * 2 / GiB
    e = emb * 2 / GiB
    sc = (N + 1) / 28 * K_FIX  # 은닉 상태 수 비 x 층 안 몫
    def per(card_w, act_):
        return card_w + act_
    lay = (w - e) / 2
    v1 = (lay + e + a0 * sc, lay + a1 * sc)
    v2 = (lay + a0 * sc, lay + a1 * sc)
    v3 = (lay + a0 * sc / 2, lay + a1 * sc / 2)
    fmt = lambda v: f"{v[0]:.1f} / {v[1]:.1f}{'' if max(v) <= T4 - 0.3 else ' ✗'}"
    ok = [max(v) <= T4 - 0.3 for v in (v1, v2, v3)]
    print(f"| {N} | {w:.2f} | {fmt(v1)} | {fmt(v2)} | {fmt(v3)} | {'예' if any(ok) else '아니오'} |")
H11_SROW = 0.3219
print("\n  초/행·fold = H11 0.3219 x 층 파라미터 비 x T4 선형 어텐션 몫 k_T4 (1.1 fla Triton / 1.5 torch 대체, 추정)")
print("| N | 초/행·fold | fold 3 x 4,000행 h | fold 3 x 6,000행 h | fold 2 x 4,000 h | fold 1 x 4,000 h |")
for N in (32, 36):
    ratio = sum(layer_p[:N]) / H11_LAYERS_P
    s = [H11_SROW * ratio * k for k in (1.1, 1.5)]
    f = lambda nf, nr: " ~ ".join(f"{nf * nr * x / 3600:.2f}" for x in s)
    print(f"| {N} | {s[0]:.3f} ~ {s[1]:.3f} | {f(3, 4000)} | {f(3, 6000)} | {f(2, 4000)} | {f(1, 4000)} |")
print("  공개 스택 A 칸 시간(stack_time.log, 4,000행 a 우리 속도 / b 공개 2배): q14v5 2.42 / 1.25h, n14b_clean 0.78 / 0.43h; 6,000행 3.47 / 1.77h, 1.13 / 0.61h")

# ---- nf4 전체 판 비교, L4
lay64 = sum(layer_p)
w_nf4 = (lay64 * 0.5 + lay64 / 64 * 4 * 1.0 / 8 + emb * 2) / GiB  # nf4 0.5바이트 + 이중 양자화 상수(약 블록 64당 0.5바이트, 추정) + 임베딩 bf16
a64 = 8 * (64 * per_layer_tok + fixed_h11 * K_FIX)
print(f"\n## 7. 비교: nf4 전체 64층 (U3 위반, 비교만)")
print(f"  A100 가중치 약 {w_nf4:.1f}GiB + 활성 P3 {a64:.1f} -> 약 {w_nf4 + a64 + 0.6:.1f}GiB (들어감)")
r64 = lay64 / H11_LAYERS_P
print(f"  s/스텝 약 0.882 x {r64:.2f} x nf4 풀기 1.3~1.5 = {0.882 * r64 * 1.3:.2f} ~ {0.882 * r64 * 1.5:.2f} -> Stage 1 {N1 * 0.882 * r64 * 1.3 / 3600:.1f} ~ {N1 * 0.882 * r64 * 1.5 / 3600:.1f}h (상한 넘음)")
print(f"  Kaggle nf4 64층: 초/행·fold 약 0.3219 x {r64:.2f} x 1.3 = {0.3219 * r64 * 1.3:.2f} -> fold 3 x 4,000행 {3 * 4000 * 0.3219 * r64 * 1.3 / 3600:.1f}h")
L4 = 22.0 * 0.90
print(f"\n## 8. L4 (보이는 약 22GiB, 탐침 한도 {L4:.1f}GiB)")
for N in (16, 20, 24, 32):
    print(f"  N {N}: P1 {a100(N, 2)[5]:.1f}GiB / P4 {a100(N, 1)[5]:.1f}GiB {'들어감' if a100(N, 1)[5] <= L4 else '안 들어감'}")
print("### calc 끝")
