"""실험 14-H6 T2b 동등성 점검 (design.md 5.4절, CPU bf16, RAM 약 16GB).
잘린 몸통(gemma_trunk.load_trunk, 앞 18층 + 잘린 PLE, 임베딩 CPU 조회 -> inputs_embeds + per_layer_inputs)의 은닉 상태(깊이 0~18)가
공식 42층 모델(from_pretrained, bf16)의 같은 깊이와 같은지 train 지문 3개(BOS 포함, echo 없음)로 봅니다. 기준: 깊이 1~18마다 코사인 ≥ 0.9999.
메모리를 아끼려고 잘린 몸통을 먼저 돌려 은닉 상태만 남기고 내린 뒤 공식 모델을 읽습니다.
코사인은 float64로 셉니다(float32로 세면 같은 텐서도 0.99996이 나옴).
--fp32 (진단, 판정 기준 아님): 두 쪽 모두 몸통을 fp32로 돌립니다. 임베딩 두 표는 bf16 그대로 조회한 뒤 fp32로 바꿉니다(학습과 같은 조회).
  공식 쪽은 RAM 때문에 from_pretrained(bf16)한 모델의 language_model에서 18층 뒤 층과 vision·audio 탑을 떼고 나머지를 fp32로 바꿉니다
  (깊이 18 이하 계산은 뒤 층과 무관). bf16 차이가 반올림 때문인지 구조 때문인지 가릅니다.
사용: /home/linux/jw/venv-ntl/bin/python analysis_v14/H6_gemma_lora/t2b_check.py [--fp32] > analysis_v14/H6_gemma_lora/logs/t2b_check[_fp32].log 2>&1
"""
import gc
import os
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gemma_trunk import load_trunk, lookup  # noqa: E402

BASE = os.environ.get("NTL_BASE_MODEL", "/home/linux/jw/models/gemma-4-E4B")
KEEP, BOS, MAXLEN, ROWS = 18, 2, 384, [0, 1, 2]
FP32 = "--fp32" in sys.argv
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return f"{int(line.split()[1]) / 2**20:.1f}GB"


def main():
    from transformers import AutoTokenizer
    torch.set_num_threads(min(16, os.cpu_count()))
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    tok = AutoTokenizer.from_pretrained(BASE)
    seqs = [[BOS] + tok(str(train.text[i]), add_special_tokens=False)["input_ids"][:MAXLEN] for i in ROWS]
    log(f"백본 {BASE} | train 행 {ROWS} (id {train.id[ROWS].tolist()}) | 토큰 수(BOS 포함) {[len(s) for s in seqs]}")

    trunk, emb, emb_ple, info = load_trunk(BASE, KEEP, torch.bfloat16)
    log(f"잘린 몸통: 층 {info['keep']} / 원래 {info['num_hidden_layers']} / 마지막 층 {info['last_layer_type']} / 누락 {len(info['missing'])} "
        f"남는 {len(info['unexpected'])} | 어텐션 {trunk.config._attn_implementation} | RSS {rss()} | {time.time() - T0:.0f}초")
    if FP32:
        trunk = trunk.float()
    trunk.norm = torch.nn.Identity()  # train_h6.py와 같음. 마지막 hidden_states는 norm 뒤 값이므로 Identity로 둬야 깊이 18이 비교됨
    trunk.eval()
    mine = []
    with torch.no_grad():
        for s in seqs:
            ids = torch.tensor([s])
            ie, pl = lookup(emb, emb_ple, ids, KEEP, info["hidden_size_per_layer_input"])
            if FP32:
                ie, pl = ie.float(), pl.float()
            hs = trunk(inputs_embeds=ie, per_layer_inputs=pl, attention_mask=torch.ones_like(ids), output_hidden_states=True,
                       use_cache=False).hidden_states
            assert len(hs) == KEEP + 1, len(hs)
            mine.append([h[0].float().clone() for h in hs])
    del trunk, emb, emb_ple, hs
    gc.collect()
    log(f"잘린 몸통 은닉 상태 {len(mine[0])}개(깊이 0~{KEEP}) 저장, 몸통 내림 | RSS {rss()} | {time.time() - T0:.0f}초")

    from transformers import AutoModelForCausalLM
    try:
        off = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
        how = "AutoModelForCausalLM"
    except Exception as e:  # noqa: BLE001
        log(f"AutoModelForCausalLM 실패: {type(e).__name__}: {str(e)[:200]} -> Gemma4ForConditionalGeneration")
        from transformers import Gemma4ForConditionalGeneration
        off = Gemma4ForConditionalGeneration.from_pretrained(BASE, dtype=torch.bfloat16)
        how = "Gemma4ForConditionalGeneration"
    off.eval()
    model_off = off
    if FP32:
        lm = off.model.language_model
        lm.layers = lm.layers[:KEEP]
        lm.norm = torch.nn.Identity()  # 층을 18개만 남기면 마지막 hidden_states가 norm 뒤 값이 되므로 (42층 원래 모델에서 깊이 18은 norm 전)
        for nm in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            if hasattr(off.model, nm):
                setattr(off.model, nm, None)
        for nm, mod in lm.named_children():
            if nm not in ("embed_tokens", "embed_tokens_per_layer"):
                mod.float()
        for e in (lm.embed_tokens, lm.embed_tokens_per_layer):
            e.register_forward_hook(lambda m, i, o: o.float())
        model_off = lm
        log(f"  fp32 진단: language_model 층 {len(lm.layers)}개만 남김, 임베딩 표 dtype {lm.embed_tokens.weight.dtype}, 층 dtype {lm.layers[0].self_attn.q_proj.weight.dtype}")
    log(f"공식 모델: {how} ({type(off).__name__}) | 어텐션 {off.config._attn_implementation if hasattr(off.config, '_attn_implementation') else '?'} "
        f"| RSS {rss()} | {time.time() - T0:.0f}초")
    worst = {}
    ok = True
    with torch.no_grad():
        for j, s in enumerate(seqs):
            ids = torch.tensor([s])
            out = model_off(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            log(f"  지문 {ROWS[j]}: 공식 은닉 상태 {len(hs)}개")
            for d in range(KEEP + 1):
                a, b = hs[d][0].double(), mine[j][d].double()
                cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
                tok_cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).min().item()
                mx = (a - b).abs().max().item()
                w = worst.setdefault(d, dict(cos=1.0, tok_cos=1.0, maxabs=0.0, scale=0.0))
                w["cos"], w["tok_cos"] = min(w["cos"], cos), min(w["tok_cos"], tok_cos)
                w["maxabs"], w["scale"] = max(w["maxabs"], mx), max(w["scale"], a.abs().max().item())
    log("\n깊이별 (지문 3개 중 최악): 전체 코사인 / 토큰별 코사인 최솟값 / 최대 절대 차이 / 공식 값 최대 절댓값 | 기준 코사인 ≥ 0.9999 (깊이 1~18)")
    for d in range(KEEP + 1):
        w = worst[d]
        good = w["cos"] >= 0.9999
        if d >= 1:
            ok &= good
        log(f"  깊이 {d:2d}: {w['cos']:.8f} / {w['tok_cos']:.8f} / {w['maxabs']:.6g} / {w['scale']:.6g} -> {'통과' if good else '실패'}"
            + (" (깊이 0 = 임베딩, 참고)" if d == 0 else ""))
    log(f"\nT2b -> {'통과' if ok else '실패'} | {time.time() - T0:.0f}초")
    log(f"모드: {'fp32 진단 (판정 기준 아님)' if FP32 else 'bf16 (설계 T2b 기준)'}")
    log("### T2B 통과" if ok else "### T2B 실패")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### T2B 실패", flush=True)
        sys.exit(1)
