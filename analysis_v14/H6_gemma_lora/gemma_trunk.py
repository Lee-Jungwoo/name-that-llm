"""실험 14-H6: Gemma-4-E4B 언어 모델 앞 N층만 읽는 도구 (s2_feas.py의 읽기 부분을 함수로 옮김).
train_h6.py, t2b_check.py, smoke_cpu.py가 함께 씁니다.

- text_config로 N층 Gemma4TextModel을 meta에서 만들고(`num_hidden_layers=N`, `layer_types[:N]`, `num_kv_shared_layers=0`),
  model.safetensors의 `model.language_model.*`에서 앞 N층과 잘린 PLE(앞 N x ple 열·행)만 assign으로 읽습니다.
- rotary 버퍼와 embed_scale 버퍼를 다시 만듭니다(meta에 남지 않게).
- 임베딩 두 표(embed_tokens, embed_tokens_per_layer)는 몸통에서 떼어 돌려줍니다(호출한 쪽이 CPU에 둠).
"""
import torch
from safetensors import safe_open

PREFIX = "model.language_model."


def load_trunk(base_dir, keep, dtype=torch.bfloat16, attn="sdpa"):
    """돌려줌: (trunk, emb, emb_ple, info). trunk.norm은 그대로 두므로 호출한 쪽이 바꿉니다."""
    from transformers import AutoConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

    full = AutoConfig.from_pretrained(base_dir)
    tc = full.text_config if hasattr(full, "text_config") else full
    ple = tc.hidden_size_per_layer_input
    d = tc.to_dict()
    d.update(num_hidden_layers=keep, layer_types=list(tc.layer_types[:keep]), num_kv_shared_layers=0, use_cache=False)
    # s2_feas.py는 per_layer_config를 버렸는데, 그러면 전역 층 head_dim이 기본값 512로 다시 정해집니다(E4B는 512라 같음).
    # 작은 점검 모델에서도 맞도록 남긴 층의 항목만 남깁니다(E4B에서는 두 방식의 가중치 모양이 같음을 확인).
    plc = d.pop("per_layer_config", None)
    if plc:
        d["per_layer_config"] = {k: v for k, v in plc.items() if int(k) < keep}
    cfg = type(tc)(**d)
    cfg._attn_implementation = attn
    with torch.device("meta"):
        trunk = Gemma4TextModel(cfg)
    sd, skipped = {}, 0
    with safe_open(f"{base_dir}/model.safetensors", "pt") as f:
        for k in f.keys():
            if not k.startswith(PREFIX):
                skipped += 1
                continue
            name = k[len(PREFIX):]
            if name.startswith("layers.") and int(name.split(".")[1]) >= keep:
                skipped += 1
                continue
            if name == "embed_tokens_per_layer.weight":
                sd[name] = f.get_slice(k)[:, : keep * ple]
            elif name == "per_layer_model_projection.weight":
                sd[name] = f.get_slice(k)[: keep * ple, :]
            else:
                sd[name] = f.get_tensor(k)
    sd = {k: v.to(dtype) if v.is_floating_point() else v for k, v in sd.items()}
    res = trunk.load_state_dict(sd, strict=False, assign=True)
    # 메타 텐서로 남은 버퍼(rotary inv_freq, embed_scale) 다시 만들기
    trunk.rotary_emb = type(trunk.rotary_emb)(cfg)
    for e in (trunk.embed_tokens, trunk.embed_tokens_per_layer):
        e.embed_scale = torch.tensor(e.scalar_embed_scale)
    for n, b in trunk.named_buffers():
        assert not b.is_meta, n
    for n, p in trunk.named_parameters():
        assert not p.is_meta, n
    trunk = trunk.to(dtype)
    emb, emb_ple = trunk.embed_tokens, trunk.embed_tokens_per_layer
    trunk.embed_tokens, trunk.embed_tokens_per_layer = None, None
    info = dict(model_type=tc.model_type, hidden_size=tc.hidden_size, num_hidden_layers=tc.num_hidden_layers,
                hidden_size_per_layer_input=ple, keep=keep, last_layer_type=cfg.layer_types[-1], layer_types=cfg.layer_types,
                missing=list(res.missing_keys), unexpected=list(res.unexpected_keys), n_loaded=len(sd), n_skipped=skipped,
                pad_token_id=tc.pad_token_id, bos_token_id=tc.bos_token_id)
    return trunk, emb, emb_ple, info


@torch.no_grad()
def lookup(emb, emb_ple, ids_cpu, keep, ple):
    """CPU 표에서 조회: inputs_embeds [B, T, H], per_layer_inputs [B, T, keep, ple] (표의 dtype)."""
    ie = emb(ids_cpu)
    pl = emb_ple(ids_cpu).reshape(*ids_cpu.shape, keep, ple)
    return ie, pl
