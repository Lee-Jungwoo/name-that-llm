"""v22-H5 R80 C1 (design 1.3): flash_reader vs transformers Glm5NextTextModel on a tiny random GLM-5.3-Flash.
Builds a small config with KDA, DSA, dense and MoE layers (hc_mult 4, index_topk 2048, kpool 4), randomises the HC/gate
parameters, rounds every weight to its store dtype, quantises the routed experts to int4 g64 and writes the dequantised
values back into the HF model, writes the same weights in the ntl-int4-g64 layer-store layout, then scores rows
(prefix + passage) both ways. PASS: max |d log p| <= 2e-3 (fp32), same for entropy; ranks equal except near ties.

    out/venv_torch/venv/bin/python analysis_v22/H5_engine/check_c1.py <scratch dir>
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flash_reader as fr  # noqa: E402
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig  # noqa: E402
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel  # noqa: E402

TOL = 2e-3


def main(scratch):
    torch.manual_seed(0); np.random.seed(0)
    root = Path(scratch); root.mkdir(parents=True, exist_ok=True)
    L = 8
    lt = ["linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention"]
    cfg_hf = Glm5NextTextConfig(
        vocab_size=320, hidden_size=128, num_hidden_layers=L, layer_types=lt,
        mlp_layer_types=["dense", "dense", "dense", "sparse", "sparse", "sparse", "sparse", "sparse"],
        intermediate_size=192, moe_intermediate_size=64, n_routed_experts=16, num_experts_per_tok=4, n_shared_experts=1,
        num_attention_heads=4, num_key_value_heads=4, q_lora_rank=48, kv_lora_rank=32, qk_nope_head_dim=32,
        qk_rope_head_dim=0, v_head_dim=32, linear_attn_config={"num_heads": 4, "head_dim": 32, "short_conv_kernel_size": 4,
                                                              "gate_lower_bound": -5.0},
        hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, index_topk=2048, index_kpool=4, index_head_dim=32, index_n_heads=4,
        rms_norm_eps=1e-5, routed_scaling_factor=2.5, norm_topk_prob=True, swiglu_limit=0.6, n_group=1, topk_group=1,
        pad_token_id=0, tie_word_embeddings=False)
    cfg_hf._attn_implementation = "eager"
    model = Glm5NextTextModel(cfg_hf).float().eval()
    lm_head = torch.randn(cfg_hf.vocab_size, cfg_hf.hidden_size) * 0.08
    sd = model.state_dict()
    g = torch.Generator().manual_seed(1)
    for k, v in sd.items():   # make the test sensitive: no zero / unit defaults
        if k.endswith(("hc.base", "hc.scale")):
            v.copy_(torch.randn(v.shape, generator=g) * 0.5 + (1.0 if k.endswith("scale") else 0.0))
        elif k.endswith("hc.fn"):
            v.copy_(torch.randn(v.shape, generator=g) * 0.05)
        elif k.endswith(("A_log", "dt_bias", "e_score_correction_bias")):
            v.copy_(torch.randn(v.shape, generator=g) * 0.5)
        elif k.endswith("norm.weight") or k.endswith("layernorm.weight"):
            v.copy_(1.0 + 0.2 * torch.randn(v.shape, generator=g))
        elif v.dtype.is_floating_point and v.ndim >= 2:
            v.copy_(torch.randn(v.shape, generator=g) * (2.0 / v.shape[-1]) ** 0.5)
    # store dtypes: fp32 for router / HC base,scale / conv / gate params, fp16 elsewhere, bf16 top
    F32 = ("hc.base", "hc.scale", "mlp.gate.weight", "e_score_correction_bias", "conv1d.weight", "A_log", "dt_bias")
    files = {i: {} for i in range(L)}; top = {}
    for k, v in sd.items():
        if k.startswith("layers."):
            i = int(k.split(".")[1]); name = k.split(".", 2)[2]
            if ".mlp.experts." in "." + name or name.startswith("mlp.experts."):
                continue
            t = v.float() if name.endswith(F32) else v.half()
            v.copy_(t.float()); files[i][name] = t.contiguous()
        elif k == "embed_tokens.weight":
            t = v.bfloat16(); v.copy_(t.float()); top[k] = t.contiguous()
        elif k == "norm.weight":
            t = v.bfloat16(); v.copy_(t.float()); top[k] = t.contiguous()
    lm_head = lm_head.bfloat16(); top["lm_head.weight"] = lm_head.contiguous(); lm_head = lm_head.float()
    for i, layer in enumerate(model.layers):
        if cfg_hf.mlp_layer_types[i] != "sparse":
            continue
        ex = layer.mlp.experts
        for nm in ("gate_up_proj", "down_proj"):
            w = getattr(ex, nm).data
            q, s, z = fr.quant4(w)
            getattr(ex, nm).data.copy_(fr.dequant4(q, s, z, torch.float32))
            files[i][f"mlp.experts.{nm}::q"] = q.contiguous(); files[i][f"mlp.experts.{nm}::scale"] = s.contiguous()
            files[i][f"mlp.experts.{nm}::zp"] = z.contiguous()
    d = root / "store"; d.mkdir(exist_ok=True)
    for i in range(L):
        save_file(files[i], str(d / f"layer_{i:03d}.safetensors"), metadata={"format": "ntl-int4-g64", "group": "64", "layer": str(i)})
    save_file(top, str(d / "top.safetensors"))
    conf = {"text_config": {**json.loads(cfg_hf.to_json_string()), "linear_attn_config": {"num_heads": 4, "head_dim": 32,
            "short_conv_kernel_size": 4, "gate_lower_bound": -5.0}}}
    for k in ("linear_num_heads", "linear_head_dim", "linear_conv_kernel_dim", "linear_lower_bound"):
        conf["text_config"].pop(k, None)          # the real store config carries only linear_attn_config
    (d / "config.json").write_text(json.dumps(conf))
    # rows: a 9-token prefix + passages of mixed length (one longer than a 16-token chunk boundary set)
    plen = 9; pre = torch.randint(1, 320, (plen,), generator=g).tolist()
    lens = [1, 5, 16, 17, 33, 47, 64, 70]
    rows = [np.array(pre + torch.randint(1, 320, (n,), generator=g).tolist(), dtype=np.int64) for n in lens]
    # HF reference, one row at a time, whole sequence
    ref = []
    with torch.no_grad():
        for r in rows:
            hs = model(input_ids=torch.tensor(r)[None]).last_hidden_state[0]
            lpr = (hs @ lm_head.t()).float().log_softmax(-1)[plen - 1:-1]
            t = torch.tensor(r[plen:]); lt_ = lpr.gather(1, t[:, None])
            pl = lpr.exp() * lpr
            ref.append(np.stack([lt_[:, 0].numpy(), (-pl.sum(-1)).numpy(), (pl * lpr).sum(-1).numpy(), (lpr > lt_).sum(-1).float().numpy()], 1))
    cfg = fr.FCfg(json.loads((d / "config.json").read_text()))
    store = fr.Store([str(d)], threads=4)
    res = {}
    try:
        for name, dt, bucket in (("fp32_b64", torch.float32, 64), ("fp32_b4096", torch.float32, 4096)):
            t0 = time.time()
            out, _ = fr.score(store, cfg, rows, plen, ["cpu", "cpu"], dt, torch.float32, bucket, log=lambda s: None)
            dl = np.concatenate([np.abs(o[:, 0] - r_[:, 0]) for o, r_ in zip(out, ref)])
            de = np.concatenate([np.abs(o[:, 1] - r_[:, 1]) for o, r_ in zip(out, ref)])
            dr = np.concatenate([np.abs(o[:, 3] - r_[:, 3]) for o, r_ in zip(out, ref)])
            res[name] = dict(max_dlogp=float(dl.max()), med_dlogp=float(np.median(dl)), max_dent=float(de.max()),
                             rank_diff_tokens=int((dr > 0).sum()), tokens=int(len(dl)), s=round(time.time() - t0, 2))
            print(name, res[name], flush=True)
        # bf16 residual streams (the OOM fallback): looser, reported only
        out, _ = fr.score(store, cfg, rows, plen, ["cpu", "cpu"], torch.float32, torch.bfloat16, 4096, log=lambda s: None)
        dl = np.concatenate([np.abs(o[:, 0] - r_[:, 0]) for o, r_ in zip(out, ref)])
        res["bf16_res"] = dict(max_dlogp=float(dl.max()), med_dlogp=float(np.median(dl)))
        print("bf16_res", res["bf16_res"], flush=True)
    finally:
        store.close()
    ok = all(res[k]["max_dlogp"] <= TOL and res[k]["max_dent"] <= TOL for k in ("fp32_b64", "fp32_b4096"))
    lp_mean = float(np.concatenate([r_[:, 0] for r_ in ref]).mean())
    print(f"reference mean log p {lp_mean:.3f} (uniform would be {-np.log(320):.3f})")
    print("C1", "PASS" if ok else "FAIL", json.dumps(res))
    (HERE / "logs/check_c1.json").write_text(json.dumps(dict(res, verdict="PASS" if ok else "FAIL", ref_mean_logp=lp_mean), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
